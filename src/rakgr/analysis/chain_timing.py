"""检索耗时的实测：基础检索器与 RA-KGR 重排序在每道题上的耗时（要占显卡，经 scripts/heavy.sh 运行）。

基础耗时是候选子图的特征与基础得分；重排序耗时是枚举相邻对、给相邻对打相容性分、按形式重排序。
按 selection.json 里主方法的配置测一次（前驱范围取验证集选出的水平），再按前驱范围 100 测一次作对照，
并记下每道题的候选数与相邻对数。只计时，不算指标。
在 SubgraphRAG-main/retrieve 目录下运行：
    python -m rakgr.analysis.chain_timing -d webqsp --checkpoint webqsp_Dec01-16-34-40/cpt.pth \\
        --model results/phase3/webqsp --out results/phase3/webqsp/test/timing.csv --every 16
"""
import argparse
import json
import os
import pickle
import time

import pandas as pd
import torch

from rakgr.analysis.results import hop_group
from rakgr.chain.data import QuestionProvider
from rakgr.chain.evaluate import method_specs
from rakgr.chain.model import ChainLengthGate, ChainScorer
from rakgr.chain.rerank import compat_from_pairs, enumerate_pairs, rerank
from rakgr.resources import enter

COLUMNS = ['问题', '跳数组', '候选数', '相邻对数', '基础耗时毫秒', '相容性耗时毫秒', '重排序耗时毫秒']


def timed(call, device):
    """同步后计时；显卡上的计算要先同步，否则计到的是提交时间。"""
    if device.type == 'cuda':
        torch.cuda.synchronize()
    start = time.perf_counter()
    value = call()
    if device.type == 'cuda':
        torch.cuda.synchronize()
    return value, (time.perf_counter() - start) * 1000


@torch.no_grad()
def time_question(test, scorer, gate, spec, scope, index, anchors, device):
    """一道题的三段耗时：基础检索器、相邻对的相容性、重排序。"""
    question, base_ms = timed(lambda: test.get(index), device)
    g = float(gate(ChainLengthGate.features(
        question['q_emb'], question['scores'], question['num_topic'], 300))[0])
    pairs = enumerate_pairs(question, anchors, scope)
    support, support_ms = timed(lambda: compat_from_pairs(question, scorer, pairs), device)
    _, rerank_ms = timed(lambda: rerank(
        question, support, g, anchors, spec['lam'], spec['use_predecessor_score'], spec['use_indicator'],
        spec['bidirectional'], spec.get('sibling'), pairs, spec.get('package')), device)
    return {'问题': question['id'], '跳数组': hop_group(question['max_path_length']), '候选数': len(question['scores']),
            '相邻对数': len(pairs[0]), '基础耗时毫秒': base_ms, '相容性耗时毫秒': support_ms,
            '重排序耗时毫秒': rerank_ms}


def summarize(frame):
    """逐题耗时的均值、中位数与 95 分位（毫秒），以及重排序相对基础的倍数。"""
    total = frame['相容性耗时毫秒'] + frame['重排序耗时毫秒']
    row = {}
    for name, values in (('基础', frame['基础耗时毫秒']), ('重排序', total),
                         ('合计', frame['基础耗时毫秒'] + total)):
        row[f'{name}均值'] = values.mean()
        row[f'{name}中位数'] = values.median()
        row[f'{name}95分位'] = values.quantile(0.95)
    row['重排序与基础之比'] = total.sum() / frame['基础耗时毫秒'].sum()
    return row


def measure(dataset, checkpoint, model_dir, every=16, limit=0, device_name='cuda:0', log=print):
    """按 selection.json 里主方法的配置抽样计时。返回 (逐题耗时的表, 两种前驱范围的汇总)。"""
    from src.config.retriever import load_yaml

    config = load_yaml(f'configs/retriever/{dataset}.yaml')
    device = torch.device(device_name)
    # 与其他入口一致：取得互斥锁；在显卡上计时时同时设显存上限。
    enter(f'chain_timing {dataset}', 3. if device.type == 'cuda' else None, log=log)
    with open(os.path.join(model_dir, 'gate.pkl'), 'rb') as f:
        gate = pickle.load(f)
    ckpt = torch.load(os.path.join(model_dir, 'ckpt.pth'), map_location='cpu', weights_only=False)
    with open(os.path.join(model_dir, 'selection.json'), encoding='utf-8') as f:
        selection = json.load(f)
    scope = ckpt['best'].get('scope', 'all')
    spec = method_specs(selection, scope, ckpt['best']['anchors'], ckpt['best']['lam'])['rakgr']
    log('主方法的配置：' + '，'.join(f'{k}={v}' for k, v in spec.items()))
    # 回合与测试集评价保持一致：有逐回合检查点时用验证集选出的回合。
    state = ckpt['state_dict']
    if selection.get('epoch') is not None:
        state = torch.load(os.path.join(model_dir, 'epochs', f'epoch_{selection["epoch"]}.pth'),
                           map_location='cpu', weights_only=False)['state_dict']
    test = QuestionProvider(config, 'test', checkpoint, device,
                            ckpt.get('args', {}).get('neighborhood', False))
    scorer = ChainScorer(test.get(0)['features'].shape[1]).to(device)
    scorer.load_state_dict(state, strict=False)
    scorer.eval()
    # 先各走一遍，显卡的初始化与算子选择不进计时。
    with torch.no_grad():
        none = torch.zeros(1, dtype=torch.long, device=device)
        scorer(test.get(0)['features'], none, none, none)
    indices = list(range(0, len(test), every))[:limit or None]
    rows = {name: [] for name in ('选出的前驱范围', '前驱范围 100')}
    for index in indices:
        for name, anchors in (('选出的前驱范围', spec['anchors']), ('前驱范围 100', 100)):
            rows[name].append(time_question(test, scorer, gate, spec, scope, index, anchors, device))
    frames = {name: pd.DataFrame(items, columns=COLUMNS) for name, items in rows.items()}
    summary = pd.DataFrame([{'前驱范围': name, '题数': len(frame), **summarize(frame)}
                            for name, frame in frames.items()])
    return frames, summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='基础检索器与 RA-KGR 重排序的逐题耗时（要占显卡）')
    parser.add_argument('-d', '--dataset', default='webqsp')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--model', required=True, help='模型目录（含 ckpt.pth、gate.pkl、selection.json）')
    parser.add_argument('--out', help='逐题耗时写入这个 CSV；不给则只打印汇总')
    parser.add_argument('--every', type=int, default=16, help='每隔多少道测试题抽一道')
    parser.add_argument('--limit', type=int, default=0, help='最多抽多少道，0 表示不限')
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    frames, summary = measure(args.dataset, args.checkpoint, args.model, args.every, args.limit, args.device)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        frames['选出的前驱范围'].to_csv(args.out, index=False, encoding='utf-8-sig')
        summary.to_csv(os.path.splitext(args.out)[0] + '_summary.csv', index=False, encoding='utf-8-sig')
    pd.set_option('display.unicode.east_asian_width', True)
    print(summary.round(2).to_string(index=False))
