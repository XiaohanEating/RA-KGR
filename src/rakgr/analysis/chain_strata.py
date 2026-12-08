"""检索结果的分层对照与两两配对（纯 CPU，不占显卡，不需要重任务锁）。

回答两个问题，都从已保存的检索结果（`retrieval_<方法>.pth`）重算，不依赖任何分析表。

一、条件性的优势在条件层里证明（experiment-design 规则三）。除了按最短路径跳数分层，
   再按主题实体个数分层：指示函数用「候选是否与主题实体相邻」划分第一跳与其余跳，
   多主题实体时这个划分是否仍然成立，要在这一层上核对（`docs/phase3-design.md` 第六节假设三）。
二、两个方法之间的直接配对差（规则四）。区间表里每个方法都是对基础排序的差，
   「学到的分数比查表好多少」需要主方法与查表之间的逐题配对，不能拿两个对基础排序的差相减。

在 SubgraphRAG-main/retrieve 目录下运行：
    python -m rakgr.analysis.chain_strata -d cwq --retrieval results/phase3/cwq/test \\
        --out results/phase3/cwq/test/strata.csv
输出两张表：<前缀>.csv（按跳数与主题实体个数分层的两个统计量）、<前缀>_pairs.csv（指定方法对的配对差）。
"""
import argparse
import os
import pickle

import numpy as np
import pandas as pd
import torch

from rakgr.analysis.chain_rescore import load_questions
from rakgr.chain.evaluate import paired_bootstrap
from rakgr.chain.rerank import answer_served

K = 100
# 分层：(层名, 取哪些题)。跳数层与第三阶段评价一致；主题实体个数层按物理条件写死，不参考答案。
HOP_STRATA = [('一跳', lambda q, n: q['hops'] == '1'), ('两跳', lambda q, n: q['hops'] == '2'),
              ('三跳及以上', lambda q, n: q['hops'] == '3+')]
TOPIC_STRATA = [('一个主题实体', lambda q, n: n == 1), ('两个及以上主题实体', lambda q, n: n >= 2)]
STAT_COLUMNS = ['层', '题数', '基础排序·答案证据齐备', 'RA-KGR·答案证据齐备', '答案证据齐备的差',
                '齐备区间下限', '齐备区间上限', '救回', '破坏', '基础排序·证据链完整', 'RA-KGR·证据链完整',
                '证据链完整的差', '完整区间下限', '完整区间上限']
PAIR_COLUMNS = ['方法甲', '方法乙', '题数', '甲·答案证据齐备', '乙·答案证据齐备', '答案证据齐备的差',
                '齐备区间下限', '齐备区间上限', '救回', '破坏', '甲·证据链完整', '乙·证据链完整',
                '证据链完整的差', '完整区间下限', '完整区间上限']


def topic_counts(dataset, split='test'):
    """{题号: 主题实体个数}，来自官方预处理文件（与检索训练用的是同一份）。"""
    with open(f'data_files/{dataset}/processed/{split}.pkl', 'rb') as f:
        data = pickle.load(f)
    return {sample['id']: len(sample['q_entity_id_list']) for sample in data}


def marks(retrieval_dir, methods, dataset, k=K, split='test', log=print):
    """({方法: {题号: (证据链完整 0/1, 答案证据齐备 0/1)}}, 题目结构, 题目顺序)。
    按保存的前 k 条重算；没有关键三元组的题不在里面（两个统计量对它们没有定义）。
    题目顺序取基础排序检索结果里的顺序，与评价模块写配对表时的顺序一致——自助抽样抽的是位置，
    同一批题换个顺序会得到不同的区间，所以这里必须沿用同一个顺序。"""
    questions = load_questions(dataset, split)
    found = {}
    order = None
    for method in methods:
        path = os.path.join(retrieval_dir, f'retrieval_{method}.pth')
        result = torch.load(path, weights_only=False)
        rows = {}
        for qid, entry in result.items():
            q = questions[qid]
            if not q['targets']:
                continue
            top = []
            for triple in entry['scored_triples'][:k]:
                top.extend(q['index_of'].get(tuple(triple[:3]), []))
            top = np.asarray(sorted(set(top)), dtype=np.int64)
            served, _, _ = answer_served(q, top)
            rows[qid] = (float(len(q['targets'] - {q['names'][i] for i in top}) == 0),
                         None if np.isnan(served) else float(served))
        found[method] = rows
        if method == 'base':
            order = [qid for qid in result if qid in rows]
        log(f'{method}：{len(rows)} 题有关键三元组')
    if order is None:
        order = sorted(next(iter(found.values())))
    return found, questions, order


def ordered(ids, order):
    """把一批题按评价时的顺序排列（自助抽样对顺序敏感）。"""
    position = {qid: index for index, qid in enumerate(order)}
    return sorted(ids, key=lambda qid: position.get(qid, len(order)))


def _pair(ids, left, right, index, seed=0):
    """一层或一个方法对上，乙相对甲的两个统计量的差、95% 配对自助区间、救回与破坏题数。
    种子固定为 0，与评价模块里逐题配对表（`paired_bootstrap.csv`）的口径一致：同一层、同一批题、
    同一个指标，两处算出的区间相同。"""
    a = np.array([left[i][index] for i in ids], dtype=float)
    b = np.array([right[i][index] for i in ids], dtype=float)
    both = ~np.isnan(a) & ~np.isnan(b)
    diff, low, high = paired_bootstrap(a[both], b[both], seed=seed)
    return {'n': int(both.sum()), 'left': float(np.nanmean(a)), 'right': float(np.nanmean(b)),
            'diff': diff, 'lo': low, 'hi': high,
            'rescued': int(((a == 0) & (b == 1)).sum()), 'broken': int(((a == 1) & (b == 0)).sum())}


def strata(dataset, retrieval_dir, methods=('base', 'rakgr'), k=K, split='test', log=print):
    """按跳数与主题实体个数分层，每层给出主方法相对基础排序的两个统计量的差与区间。"""
    found, questions, order = marks(retrieval_dir, methods, dataset, k, split, log)
    counts = topic_counts(dataset, split)
    base, ours = found[methods[0]], found[methods[1]]
    ids = ordered(set(base) & set(ours), order)
    rows = []
    for title, layers in (('跳数', HOP_STRATA), ('主题实体个数', TOPIC_STRATA)):
        for name, keep in layers:
            members = [i for i in ids if keep(questions[i], counts.get(i, 0))]
            if not members:
                continue
            row = {'数据集': dataset, '分层依据': title, '层': name, '题数': len(members)}
            for index, label in ((1, '答案证据齐备'), (0, '证据链完整')):
                r = _pair(members, base, ours, index)
                row[f'基础排序·{label}'], row[f'RA-KGR·{label}'] = r['left'], r['right']
                row[f'{label}的差'], row[f'{label}区间下限'], row[f'{label}区间上限'] = r['diff'], r['lo'], r['hi']
                if index == 1:
                    row['救回'], row['破坏'] = r['rescued'], r['broken']
            rows.append(row)
    columns = ['数据集', '分层依据', '层', '题数', '基础排序·答案证据齐备', 'RA-KGR·答案证据齐备',
               '答案证据齐备的差', '答案证据齐备区间下限', '答案证据齐备区间上限', '救回', '破坏',
               '基础排序·证据链完整', 'RA-KGR·证据链完整', '证据链完整的差', '证据链完整区间下限', '证据链完整区间上限']
    return pd.DataFrame(rows, columns=columns)


def pairs(dataset, retrieval_dir, couples, k=K, split='test', log=print):
    """指定的方法对之间的逐题配对差（乙相对甲），全部有路径的题。
    甲是主方法时把顺序反过来写（主方法作为乙），表里的差就是主方法相对对照的增益。"""
    methods = sorted({m for couple in couples for m in couple})
    found, _, order = marks(retrieval_dir, methods, dataset, k, split, log)
    rows = []
    for left_name, right_name in couples:
        if left_name == 'rakgr' and right_name != 'base':
            left_name, right_name = right_name, left_name
        left, right = found[left_name], found[right_name]
        ids = ordered(set(left) & set(right), order)
        row = {'数据集': dataset, '方法甲': left_name, '方法乙': right_name, '题数': len(ids)}
        for index, label in ((1, '答案证据齐备'), (0, '证据链完整')):
            r = _pair(ids, left, right, index)
            row[f'甲·{label}'], row[f'乙·{label}'] = r['left'], r['right']
            row[f'{label}的差'], row[f'{label}区间下限'], row[f'{label}区间上限'] = r['diff'], r['lo'], r['hi']
            if index == 1:
                row['救回'], row['破坏'] = r['rescued'], r['broken']
        rows.append(row)
    columns = ['数据集', '方法甲', '方法乙', '题数', '甲·答案证据齐备', '乙·答案证据齐备', '答案证据齐备的差',
               '答案证据齐备区间下限', '答案证据齐备区间上限', '救回', '破坏', '甲·证据链完整', '乙·证据链完整',
               '证据链完整的差', '证据链完整区间下限', '证据链完整区间上限']
    return pd.DataFrame(rows, columns=columns)


def show(frame, percent_columns):
    shown = frame.copy()
    for column in percent_columns:
        if column in shown:
            shown[column] = (100 * shown[column].astype(float)).round(2)
    pd.set_option('display.unicode.east_asian_width', True)
    pd.set_option('display.width', 300)
    print(shown.to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='检索结果的分层对照与两两配对（纯 CPU）')
    parser.add_argument('-d', '--dataset', required=True)
    parser.add_argument('--retrieval', required=True, help='存有 retrieval_<方法>.pth 的目录')
    parser.add_argument('--out', required=True, help='分层表写成这个 CSV；方法对的表写成 <去掉 .csv>_pairs.csv')
    parser.add_argument('--pairs', default='base:rakgr,rakgr:table,rakgr:cosine,rakgr:untrained',
                        help='方法对，逗号分隔，每对写 甲:乙（乙相对甲的差）')
    parser.add_argument('-k', type=int, default=K)
    args = parser.parse_args()
    layer = strata(args.dataset, args.retrieval, k=args.k)
    couples = [tuple(part.split(':')) for part in args.pairs.split(',') if part]
    available = {f[len('retrieval_'):-len('.pth')] for f in os.listdir(args.retrieval)
                 if f.startswith('retrieval_') and f.endswith('.pth')}
    couples = [c for c in couples if all(m in available for m in c)]
    pair = pairs(args.dataset, args.retrieval, couples, k=args.k)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    layer.to_csv(args.out, index=False, encoding='utf-8-sig')
    pair_path = args.out[:-len('.csv')] + '_pairs.csv'
    pair.to_csv(pair_path, index=False, encoding='utf-8-sig')
    print(f'写出 {args.out}（{len(layer)} 行）与 {pair_path}（{len(pair)} 行）')
    percent = [c for c in layer.columns if '齐备' in c or '完整' in c]
    show(layer.drop(columns=['数据集']), percent)
    print()
    show(pair.drop(columns=['数据集']), [c for c in pair.columns if '齐备' in c or '完整' in c])
