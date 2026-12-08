"""问答对照的逐题配对分析：读者模型固定，只换检索结果（基础排序对 RA-KGR）。

输入是两次作答的结果目录，各含官方原版与修正版评价脚本写出的逐题文件。按题号配对后
计算命中率与 F1 的差，95% 区间用对题目重采样的自助法（种子 0）。分组：全部题；有路径的题
（主题实体到答案之间至少有一条边，与原论文的 WebQSP-sub、CWQ-sub 同口径，论文的主口径）；
再按最短路径跳数（检索结果文件里的 max_path_length）分成一跳、两跳、三跳及以上；没有边的题单列一组。
纯 CPU，不占显卡与互斥锁。

用法（在 SubgraphRAG-main/reason 目录下）：
    python -m rakgr.analysis.qa_report -d cwq --base <基础排序的结果目录> --rakgr <RA-KGR 的结果目录> \
        --retrieval <基础排序的检索结果 .pth（取每题的跳数）> --out <输出前缀>
输出 <前缀>_paired.csv：各评价脚本、两种口径、各跳数组下两个指标的读数、差与区间。

个别题会被接口的内容安全过滤拒答，那一侧就没有这道题的作答。两种口径是：
「两边都有作答」只在两侧都有结果的题上配对；「缺答按零计」把缺答的题按未命中（0 分）计入。
两种口径的差写在一起，缺答对结论的影响一眼可见。
"""
import argparse
import csv
import glob
import json
import os

import numpy as np

# (评价脚本, 逐题文件名, 指标列名)
SCRIPTS = [('官方原版', 'detailed_eval_result.jsonl'),
           ('修正版', 'full_hop-1_detailed_eval_result_corrected.jsonl')]
METRICS = [('命中率', 'hit'), ('F1', 'f1')]
# 证据支撑分（原论文的 Score_h）：修正版脚本的 hal_score，取值 [-1.5, 1]，
# 官方按 (x + 1.5) / 2.5 × 100 归一化到 0 至 100。它只在「答案在图中」与「答案不在图中」
# 两类题上都有定义，官方脚本在 subset=True 时把它置 0，所以子集读数要从全集的逐题文件里取。
HAL_METRIC = ('证据支撑分', 'hal_score')
HAL_SCALE = 100 / 2.5
N_BOOT = 2000
# 两种口径：(口径, 是否把只有一侧有作答的题也算进来并按 0 分计)
SCOPES = [('两边都有作答', False), ('缺答按零计', True)]


def read_detailed(path):
    rows = {}
    with open(path, encoding='utf-8') as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                rows[row['id']] = row
    return rows


def result_files(result_dir, dataset, model):
    """结果目录下这一数据集、这一模型的那一组文件：按 *-predictions-metrics.json 定位作答结果的前缀。"""
    pattern = os.path.join(result_dir, dataset, model, '*-predictions-metrics.json')
    found = sorted(glob.glob(pattern))
    if len(found) != 1:
        raise FileNotFoundError(f'{pattern} 应当正好匹配一个文件，实际 {len(found)} 个')
    stem = found[0][:-len('predictions-metrics.json')]
    return {script: stem + name for script, name in SCRIPTS}


def paired(base, rakgr, ids, metric, n_boot=N_BOOT, seed=0):
    """同一批题在两种检索结果下的读数、差与 95% 自助区间（对题重采样）。
    ids 里某一侧没有的题按 0 分计（「缺答按零计」的口径会传入这样的题）。"""
    a = np.array([float(base[i][metric]) if i in base else 0. for i in ids])
    b = np.array([float(rakgr[i][metric]) if i in rakgr else 0. for i in ids])
    rng = np.random.default_rng(seed)
    index = rng.integers(0, len(ids), size=(n_boot, len(ids)))
    boot = b[index].mean(axis=1) - a[index].mean(axis=1)
    return {'n': len(ids), 'base': a.mean(), 'rakgr': b.mean(), 'diff': b.mean() - a.mean(),
            'lo': float(np.quantile(boot, 0.025)), 'hi': float(np.quantile(boot, 0.975))}


def hop_groups(ids, hops):
    """全部题；有路径的题（主题实体到答案之间至少有一条边，即跳数 1 及以上，与原论文的 WebQSP-sub、CWQ-sub 同口径）；
    再按跳数分成一跳、两跳、三跳及以上（与第三阶段评价的分组一致）；没有边的题（跳数为 0 或没有路径）合成一组。"""
    rank = {qid: hops.get(qid) or 0 for qid in ids}
    parts = [('有路径', [i for i in ids if rank[i] >= 1]),
             ('1跳', [i for i in ids if rank[i] == 1]),
             ('2跳', [i for i in ids if rank[i] == 2]),
             ('3跳及以上', [i for i in ids if rank[i] >= 3]),
             ('无路径', [i for i in ids if rank[i] == 0])]
    return [('全部', list(ids))] + [(name, members) for name, members in parts if members]


def report(dataset, base_dir, rakgr_dir, retrieval, model='qwen-plus', n_boot=N_BOOT):
    import torch

    hops = {qid: record.get('max_path_length') for qid, record in torch.load(retrieval, weights_only=False).items()}
    base_files, rakgr_files = result_files(base_dir, dataset, model), result_files(rakgr_dir, dataset, model)
    rows = []
    for script, name in SCRIPTS:
        base, rakgr = read_detailed(base_files[script]), read_detailed(rakgr_files[script])
        for scope, count_missing in SCOPES:
            # 「两边都有作答」只在两侧都有结果的题上配对；「缺答按零计」把任一侧有结果的题都算进来。
            ids = sorted(set(base) | set(rakgr)) if count_missing else \
                [i for i in sorted(base) if i in rakgr]
            for group, members in hop_groups(ids, hops):
                for label, metric in METRICS:
                    r = paired(base, rakgr, members, metric, n_boot)
                    rows.append({'数据集': dataset, '评价脚本': script, '口径': scope, '跳数组': group,
                                 '指标': label, **r})
    return rows


def hal_report(dataset, base_dir, rakgr_dir, model='qwen-plus', n_boot=N_BOOT, log=print):
    """证据支撑分的配对读数：全集与子集（答案在图中）两个题目范围，两种缺答口径。

    子集的题号取官方 scored_triples 里的 a_entity_in_graph 标记，与原论文 Table 4 同口径；
    读数从全集的逐题文件里取（官方脚本在 subset=True 时把 hal_score 置 0，不能用子集文件）。
    归一化与官方一致：(x + 1.5) / 2.5 × 100。
    """
    import torch

    tag = {'webqsp': '240912', 'cwq': '240907'}[dataset]
    path = os.path.join('..', 'reason', 'scored_triples', f'{dataset}_{tag}_unidir_test.pth')
    official = {qid for qid, entry in torch.load(path, weights_only=False).items()
                if entry['a_entity_in_graph']}
    files = {side: result_files(directory, dataset, model)['修正版']
             for side, directory in (('base', base_dir), ('rakgr', rakgr_dir))}
    label, metric = HAL_METRIC
    base = {i: {metric: float(row[metric])} for i, row in read_detailed(files['base']).items()}
    rakgr = {i: {metric: float(row[metric])} for i, row in read_detailed(files['rakgr']).items()}
    rows = []
    for scope_name, ids in (('全集', sorted(set(base) | set(rakgr))),
                            ('子集（答案在图中）', [i for i in sorted(set(base) | set(rakgr))
                                                    if i in official])):
        for scope, count_missing in SCOPES:
            members = ids if count_missing else [i for i in ids if i in base and i in rakgr]
            r = paired(base, rakgr, members, metric, n_boot)
            # 读数与差都按官方的归一化换到 0 至 100：(x + 1.5) / 2.5 × 100。
            # 差与区间只乘缩放系数（平移量在相减时抵消），读数要加平移。
            rows.append({'数据集': dataset, '评价脚本': '修正版', '口径': scope, '跳数组': scope_name,
                         '指标': label, 'n': r['n'],
                         **{k: (r[k] + 1.5) * HAL_SCALE for k in ('base', 'rakgr')},
                         **{k: r[k] * HAL_SCALE for k in ('diff', 'lo', 'hi')}})
    log(f'{dataset}：证据支撑分 {len(rows)} 行（全集与子集各两种口径）')
    return rows


def missing_ids(base_dir, rakgr_dir, dataset, model):
    """每个评价脚本下只在一侧有作答的题号：{评价脚本: {'基础排序': [...], 'RA-KGR': [...]}}。"""
    base_files, rakgr_files = result_files(base_dir, dataset, model), result_files(rakgr_dir, dataset, model)
    found = {}
    for script, _ in SCRIPTS:
        base, rakgr = set(read_detailed(base_files[script])), set(read_detailed(rakgr_files[script]))
        found[script] = {'基础排序': sorted(base - rakgr), 'RA-KGR': sorted(rakgr - base)}
    return found


def write(rows, out_prefix):
    path = out_prefix + '_paired.csv'
    with open(path, 'w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def main():
    parser = argparse.ArgumentParser(description='问答对照的逐题配对分析')
    parser.add_argument('-d', '--dataset', required=True)
    parser.add_argument('--base', required=True, help='基础排序检索结果的作答目录')
    parser.add_argument('--rakgr', required=True, help='RA-KGR 检索结果的作答目录')
    parser.add_argument('--retrieval', required=True, help='基础排序的检索结果 .pth（取每题的跳数）')
    parser.add_argument('--model', default='qwen-plus')
    parser.add_argument('--out', required=True, help='输出前缀，写出 <前缀>_paired.csv')
    parser.add_argument('--n-boot', type=int, default=N_BOOT)
    args = parser.parse_args()
    for script, sides in missing_ids(args.base, args.rakgr, args.dataset, args.model).items():
        for side, ids in sides.items():
            if ids:
                print(f'{script}：{side}这一侧缺 {len(ids)} 题的作答（另一侧有）：{ids}')
    rows = report(args.dataset, args.base, args.rakgr, args.retrieval, args.model, args.n_boot)
    path = write(rows, args.out)
    print(f'写出 {path}（{len(rows)} 行）')
    for row in rows:
        print(f"{row['评价脚本']} [{row['口径']}] {row['跳数组']} {row['指标']}：{row['n']} 题，"
              f"{row['base'] * 100:.2f} → {row['rakgr'] * 100:.2f}，"
              f"差 {row['diff'] * 100:+.2f}（{row['lo'] * 100:+.2f} 到 {row['hi'] * 100:+.2f}）")
    # 证据支撑分单独一张表：它的题目范围是全集与子集，与按跳数分组的表不同。
    hal = hal_report(args.dataset, args.base, args.rakgr, args.model, args.n_boot)
    hal_path = args.out + '_hal.csv'
    with open(hal_path, 'w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(hal[0]))
        writer.writeheader()
        writer.writerows(hal)
    print(f'写出 {hal_path}（{len(hal)} 行）')
    for row in hal:
        print(f"证据支撑分 [{row['口径']}] {row['跳数组']}：{row['n']} 题，"
              f"{row['base']:.2f} → {row['rakgr']:.2f}，差 {row['diff']:+.2f}"
              f"（{row['lo']:+.2f} 到 {row['hi']:+.2f}）")


if __name__ == '__main__':
    main()
