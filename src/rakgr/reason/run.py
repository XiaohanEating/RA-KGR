"""推理阶段：以检索结果为输入，调用大语言模型作答，并用官方评价脚本计分。

流程与官方 reason/main.py 一致（同一数据准备、同一提示词模板、同一 llm_inf、同一
评价脚本），差别在于：模型经 OpenAI 兼容接口调用而不是本地 vLLM；逐题写入、中断后
续跑；多题并发。提示词模板的选择规则与官方 get_defined_prompts 相同，模型名含
「gpt」或 prompt_mode 含「gpt」时使用面向 GPT 的模板，这里用 --prompt-set 显式指定。

用法（在 SubgraphRAG-main/reason 下运行，密钥与接口地址从环境变量读取）：
    python -m rakgr.reason.run -d webqsp -m qwen-plus --prompt-set icl
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from tqdm import tqdm

from rakgr.reason.api import ApiLLM, _stub_vllm, load_usage

OFFICIAL_SCORED = {
    'webqsp': './scored_triples/webqsp_240912_unidir_test.pth',
    'cwq': './scored_triples/cwq_240907_unidir_test.pth',
}
ROG_PREDICTION = ('./results/KGQA/{dataset}/RoG/test/'
                  'results_gen_rule_path_RoG-{dataset}_RoG_test_predictions_3_False_jsonl/'
                  'predictions.jsonl')
PROMPT_SETS = {
    'icl': ('icl_sys_prompt', 'icl_cot_prompt'),
    'sys': ('sys_prompt', 'cot_prompt'),
}


def run_name(args):
    """与官方命名一致，以「-predictions.jsonl」结尾：官方评价脚本把评价摘要写到
    「把文件名里的 predictions.jsonl 换成 eval_result_corrected.txt」的路径，
    文件名不含该片段时评价摘要会覆盖作答结果本身。"""
    return (f'{args.prompt_mode}-{args.llm_mode}-{args.frequency_penalty}'
            f'-thres_{args.thres}-test-predictions')


def load_prompts(prompt_set):
    import prompts

    sys_name, cot_name = PROMPT_SETS[prompt_set]
    return getattr(prompts, sys_name), getattr(prompts, cot_name)


def build_data(args, score_dict_path):
    # 官方 get_subgraphs 用 os.path.join 拼接 HuggingFace 仓库名，Windows 上拼出反斜杠，
    # 离线模式下找不到已缓存的数据集；rakgr.runtime.configure 把它改成正斜杠（幂等）。
    from rakgr.runtime import configure

    configure()
    from preprocess.prepare_data import get_data
    from preprocess.prepare_prompts import get_prompts_for_data

    sys_prompt, cot_prompt = load_prompts(args.prompt_set)
    data = get_data(args.dataset, ROG_PREDICTION.format(dataset=args.dataset),
                    score_dict_path, 'test', args.prompt_mode)
    return get_prompts_for_data(data, args.prompt_mode, sys_prompt, cot_prompt, args.thres)


def done_ids(path):
    if not os.path.exists(path):
        return set()
    with open(path, encoding='utf-8') as f:
        return {json.loads(line)['id'] for line in f if line.strip()}


def answer_all(data, llm, args, out_path):
    _stub_vllm()
    from llm_utils import llm_inf

    finished = done_ids(out_path)
    todo = [each_qa for each_qa in data if each_qa['id'] not in finished]
    print(f'共 {len(data)} 题，已完成 {len(finished)}，待作答 {len(todo)}', flush=True)

    def answer(each_qa):
        res = llm_inf(llm, each_qa, args.llm_mode, args.model)
        for key in ('graph', 'good_paths_rog', 'good_triplets_rog', 'scored_triplets'):
            del each_qa[key]
        # 与官方一致：只保存第一轮作答的文本。
        each_qa['prediction'] = res[0]
        return each_qa

    with open(out_path, 'a', encoding='utf-8') as out, \
            ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(answer, each_qa) for each_qa in todo]
        done = 0
        for future in tqdm(as_completed(futures), total=len(futures)):
            done += 1
            try:
                out.write(json.dumps(future.result(), ensure_ascii=False) + '\n')
                out.flush()
            except Exception as error:  # 单题失败不中断整批，结束时统一报告
                print(f'一题失败：{type(error).__name__}: {error}', flush=True)
            if done % 100 == 0 or done == len(futures):
                # 带时间戳的进度行，供 scripts/wait_log.sh 与按时采样的查看使用；
                # 先换行，因为 tqdm 的进度条不换行，不换行时这一行不以时间戳开头。
                print(f'\n[{time.strftime("%H:%M:%S")}] 已作答 {done} 题，共 {len(futures)} 题待作答',
                      flush=True)


def evaluate(out_path):
    # 官方评价脚本用「/」切分路径来还原提示词模式，路径必须用正斜杠。
    out_path = out_path.replace(os.sep, '/')
    assert out_path.endswith('predictions.jsonl'), out_path
    from metrics.evaluate_results import eval_results as eval_original
    from metrics.evaluate_results_corrected import eval_results as eval_corrected

    results = {}
    for subset, tag in [(True, '子集（答案在图中）'), (False, '全集')]:
        corrected = list(eval_corrected(out_path, cal_f1=True, subset=subset))
        try:
            original = list(eval_original(out_path, cal_f1=True, subset=subset))
        except Exception as error:  # 第一阶段在一份新旧混杂的预测文件上见过原版脚本抛错
            print(f'官方原版评价脚本失败（{type(error).__name__}: {error}），'
                  f'这一项只有修正版脚本的读数', flush=True)
            original = []
        results[tag] = {'命中率': original[0] if original else None,
                        '原版评价（命中率、宏平均F1、宏平均精确率、宏平均召回率）': original,
                        '宏平均F1': corrected[1],
                        '无答案比例': corrected[11], '证据支撑分': corrected[12]}
        hit_text = f'{original[0]:.2f}' if original else '无'
        print(f'{tag}：命中率 {hit_text}，宏平均F1 {corrected[1]:.2f}，'
              f'无答案比例 {corrected[11]:.3f}，证据支撑分 {corrected[12]}', flush=True)
    return results


def main(args):
    if os.name == 'nt' and not sys.flags.utf8_mode:
        # 官方评价脚本按系统默认编码读预测文件；预测文件是 UTF-8，Windows 上不开 UTF-8 模式会在
        # 全部作答之后才解码失败。启动时就拦住，不等花完接口费再报错。
        raise SystemExit('请在 PYTHONUTF8=1 下运行（官方评价脚本按默认编码读预测文件）')
    api_key = os.environ['DASHSCOPE_API_KEY']
    base_url = os.environ.get('DASHSCOPE_BASE_URL')
    score_dict_path = args.score_path or OFFICIAL_SCORED[args.dataset]

    out_dir = os.path.join(args.out, args.dataset, args.model)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, run_name(args) + '.jsonl')

    data = build_data(args, score_dict_path)
    if args.limit:
        data = data[:args.limit]
        out_path = out_path.replace('.jsonl', f'-smoke{args.limit}.jsonl')
    usage_path = out_path.replace('.jsonl', '-usage.jsonl')
    llm = ApiLLM(args.model, base_url, api_key, temperature=args.temperature,
                 max_tokens=args.max_tokens, seed=args.seed,
                 frequency_penalty=args.frequency_penalty, usage_log=usage_path)
    answer_all(data, llm, args, out_path)
    usage = load_usage(usage_path)
    print(f"接口用量（含以往续跑）：{usage['calls']} 次调用，"
          f"输入 {usage['prompt_tokens']} 令牌，输出 {usage['completion_tokens']} 令牌；"
          f"本次进程重试 {llm.usage['retries']} 次", flush=True)

    if not args.limit:
        summary_path = out_path.replace('.jsonl', '-metrics.json')
        results = evaluate(out_path)
        results['model'] = args.model
        results['config'] = vars(args)
        results['usage'] = usage
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f'结果写入 {summary_path}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='推理阶段（OpenAI 兼容接口）')
    parser.add_argument('-d', '--dataset', required=True, choices=list(OFFICIAL_SCORED))
    parser.add_argument('-m', '--model', required=True)
    parser.add_argument('--prompt_mode', default='scored_100')
    parser.add_argument('--prompt-set', default='icl', choices=list(PROMPT_SETS))
    parser.add_argument('--llm_mode', default='sys_icl_dc_repro')
    parser.add_argument('-p', '--score_path', help='默认用官方检索结果')
    parser.add_argument('--frequency-penalty', type=float, default=0.16)
    parser.add_argument('--thres', type=float, default=0.0)
    parser.add_argument('--max_tokens', type=int, default=4000)
    parser.add_argument('--temperature', type=float, default=0.0)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--limit', type=int, default=0, help='只跑前几题做冒烟检查')
    parser.add_argument('-o', '--out', default='results/phase1/reason')
    main(parser.parse_args())
