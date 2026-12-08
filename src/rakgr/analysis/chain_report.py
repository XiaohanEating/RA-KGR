"""把一个测试集评价目录汇成长表（纯 CPU）：官方三项召回率、两个统计量按跳数的拆分，
以及 K=100 下相对基础排序的配对差与 95% 自助区间。

目录里要有评价的输出（summary.csv、paired_bootstrap.csv）与官方评价的输出
（official_eval_<方法>.txt）。链打包的方法前 K 名的顺序依赖 K，两个统计量以评价输出为准。
评价代码改动前留下的目录只有严格口径，两个统计量改从重算结果（rescore_summary.csv、
rescore_paired_bootstrap.csv）读。
在 SubgraphRAG-main/retrieve 目录下运行：
    python -m rakgr.analysis.chain_report --retrieval results/phase3/webqsp/test
"""
import argparse
import os
import re

import pandas as pd

# 方法在表里的顺序：主方法在前，消融与对照在后；目录里没有的方法不出现。
NAMES = ('base', 'rakgr', 'successor_only', 'no_sibling', 'no_package', 'no_gate', 'no_partner_score',
         'with_indicator', 'sibling_only', 'untrained', 'cosine', 'table')
OFFICIAL_COLUMNS = ['答案实体召回率', '最短路径三元组召回率', 'GPT 三元组召回率']
STATS = ('证据链完整问题占比', '答案证据齐备问题占比')
HOPS = {'全部': '', '1': '一跳题', '2': '两跳题'}
# 配对差的三个列：(差的列名, 区间下限, 区间上限)。
DIFF = {'证据链完整问题占比': ('证据链完整问题占比的差', '区间下限', '区间上限'),
        '答案证据齐备问题占比': ('答案证据齐备问题占比的差', '齐备区间下限', '齐备区间上限')}
SUFFIX = {column: suffix for stat in STATS
          for column, suffix in zip(DIFF[stat], ('的差', '区间下限', '区间上限'))}
STAT_OF = {column: stat for stat in STATS for column in DIFF[stat]}
# 重算结果（chain_rescore）里按跳数铺开的列名：统计量在各个跳数组下的列，以及差值三个列的名字。
RESCORED = {
    '证据链完整问题占比': {'全部': ('证据链完整问题占比', '证据链完整问题占比的差', '区间下限', '区间上限'),
                     '1': ('一跳题证据链完整', '一跳题证据链完整的差', '一跳题完整区间下限', '一跳题完整区间上限'),
                     '2': ('两跳题证据链完整', '两跳题证据链完整的差', '两跳题完整区间下限', '两跳题完整区间上限')},
    '答案证据齐备问题占比': {'全部': ('答案证据齐备问题占比', '答案证据齐备问题占比的差', '齐备区间下限', '齐备区间上限'),
                       '1': ('一跳题答案证据齐备', '一跳题答案证据齐备的差', '一跳题齐备区间下限', '一跳题齐备区间上限'),
                       '2': ('两跳题答案证据齐备', '两跳题答案证据齐备的差', '两跳题齐备区间下限', '两跳题齐备区间上限')}}
ORDER = {name: i for i, name in enumerate(NAMES)}


def label(stat, hop, suffix=''):
    """统计量加跳数的列名：全部题不加前缀，一跳题、两跳题加前缀。"""
    return HOPS[hop] + stat + suffix


def read_csv(folder, name):
    return pd.read_csv(os.path.join(folder, name), encoding='utf-8-sig')


def official_recall(path):
    """官方 eval.py 的输出：各 K 下的三项召回率，以 K 为索引。"""
    with open(path, encoding='utf-8', errors='replace') as f:
        text = f.read()
    rows = re.findall(r'^\s*(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$', text, flags=re.M)
    return pd.DataFrame(rows, columns=['K'] + OFFICIAL_COLUMNS).astype(float).set_index('K')


def by_method(folder):
    """方法与它的官方评价输出文件，按论文里的顺序排。"""
    found = {f[len('official_eval_'):-len('.txt')]: os.path.join(folder, f)
             for f in os.listdir(folder)
             if f.startswith('official_eval_') and f.endswith('.txt')}
    return {name: found[name] for name in NAMES if name in found}


def sort_methods(frame):
    """按论文里方法的顺序排；有 K 列时先按 K。表里没列的方法排在最后。"""
    keys = ['K', '方法'] if 'K' in frame else ['方法']
    return frame.sort_values(keys, key=lambda s: s if s.name == 'K' else s.map(ORDER)).reset_index(drop=True)


def spread(long, values, name_of):
    """按跳数组把长表铺成宽表；name_of(列名, 跳数组) 给出宽表的列名。"""
    wide = long.pivot_table(index=['方法', 'K'] if 'K' in long else ['方法'], columns='跳数组', values=values)
    wide.columns = [name_of(column, hop) for column, hop in wide.columns]
    return wide


def metrics(folder):
    """两个统计量的长表：每行一个（方法, K, 跳数组）。评价输出里没有答案证据齐备时读重算结果。"""
    summary = read_csv(folder, 'summary.csv')
    if STATS[1] in summary:
        summary['跳数组'] = summary['跳数组'].astype(str)
        return summary.loc[summary['跳数组'].isin(HOPS), ['方法', 'K', '跳数组', '问题数', *STATS]]
    rows = []
    for _, row in read_csv(folder, 'rescore_summary.csv').iterrows():
        for hop in HOPS:
            rows.append({'方法': row['方法'], 'K': row['K'], '跳数组': hop, '问题数': row['问题数'],
                         **{stat: row[RESCORED[stat][hop][0]] for stat in STATS}})
    return pd.DataFrame(rows)


def differences(folder):
    """K=100 下相对基础排序的配对差的长表：每行一个（方法, 跳数组）。
    评价输出的区间表里没有答案证据齐备时读重算结果的区间表。"""
    paired = read_csv(folder, 'paired_bootstrap.csv')
    columns = ['方法', '跳数组', '问题数'] + [column for stat in STATS for column in DIFF[stat]]
    if DIFF[STATS[1]][0] in paired:
        paired['跳数组'] = paired['跳数组'].astype(str)
        return paired.loc[paired['跳数组'].isin(HOPS), columns]
    rows = []
    for _, row in read_csv(folder, 'rescore_paired_bootstrap.csv').query('K == 100').iterrows():
        for hop in HOPS:
            rows.append({'方法': row['方法'], '跳数组': hop, '问题数': row['问题数'],
                         **{target: row[source] for stat in STATS
                            for target, source in zip(DIFF[stat], RESCORED[stat][hop][1:])}})
    return pd.DataFrame(rows)


def ordered(frame, columns):
    """按给定的列顺序重排；表里没有的列不加。"""
    return frame[[column for column in columns if column in frame]]


# 两张宽表的列顺序。
TABLE_COLUMNS = ['方法', 'K', '问题数', *OFFICIAL_COLUMNS, *[label(stat, hop) for stat in STATS for hop in HOPS]]
INTERVAL_COLUMNS = ['方法', '问题数', *[label(stat, hop, SUFFIX[column])
                                        for stat in STATS for hop in HOPS for column in DIFF[stat]]]


def table(folder):
    """长表：每行一个（方法, K），列是三项官方召回率与两个统计量（全部题、一跳题、两跳题）。"""
    long = metrics(folder)
    wide = spread(long, list(STATS), label)
    rows = [{'方法': name, 'K': int(k), **values.to_dict()}
            for name, path in by_method(folder).items() for k, values in official_recall(path).iterrows()]
    frame = pd.DataFrame(rows).set_index(['方法', 'K']).join(wide, how='outer').reset_index()
    count = long[long['跳数组'] == '全部'].drop_duplicates('方法').set_index('方法')['问题数']
    frame['问题数'] = frame['方法'].map(count)
    return ordered(sort_methods(frame), TABLE_COLUMNS)


def intervals(folder):
    """K=100 下相对基础排序的配对差与区间：两个统计量各自给出全部题、一跳题、两跳题的差与上下限。"""
    long = differences(folder)
    wide = spread(long, [column for stat in STATS for column in DIFF[stat]],
                  lambda column, hop: label(STAT_OF[column], hop, SUFFIX[column]))
    wide['问题数'] = long.drop_duplicates('方法').set_index('方法')['问题数']
    return ordered(sort_methods(wide.reset_index()), INTERVAL_COLUMNS)


def at_k(frame, k=100):
    """只看某个 K 的那一块，去掉 K 列。"""
    return frame[frame['K'] == k].drop(columns=['K']).reset_index(drop=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='把测试集评价目录汇成长表（纯 CPU）')
    parser.add_argument('--retrieval', required=True, help='含 summary.csv、paired_bootstrap.csv 与 official_eval_<方法>.txt 的目录')
    parser.add_argument('--out', help='两张表写成 <out>_long.csv 与 <out>_intervals.csv；不给则只打印')
    parser.add_argument('-k', '--k', type=int, default=100, help='打印哪个 K 的结果，0 表示全部')
    args = parser.parse_args()
    pd.set_option('display.unicode.east_asian_width', True)
    pd.set_option('display.width', 400)
    frame, ci = table(args.retrieval), intervals(args.retrieval)
    if args.out:
        folder = os.path.dirname(os.path.abspath(args.out))
        os.makedirs(folder, exist_ok=True)
        frame.to_csv(args.out + '_long.csv', index=False, encoding='utf-8-sig')
        ci.to_csv(args.out + '_intervals.csv', index=False, encoding='utf-8-sig')
    print(at_k(frame, args.k).round(4).to_string(index=False) if args.k else frame.round(4).to_string(index=False))
    print()
    print(ci.round(4).to_string(index=False))
