"""三个检索方法在同一份候选、同一套官方指标下的配对比较（纯 CPU）。

方法：SubgraphRAG 基础排序（自训练检查点）、RA-KGR（验证集选出的配置）、QAS-Retriever（复现）。
三份检索结果都是官方格式，指标全部由同一套实现算：
- 三项召回率按官方 eval.py 的口径（按三元组名字去重、各自的分母）；
- 两个证据统计量按本项目的定义（AES、ECC），与第三阶段评价同源。

**只在 $K=100$ 上比较两个证据统计量。** 带链打包的方法在每个 $K$ 下各打各的包，保存的检索结果
用的是 $K=100$ 的顺序，从它取前 50 或前 200 条不等于那两个预算下的实际结果（第三阶段评价里
`orders_at_k` 就是为此分别算的）。三项召回率不涉及打包名额，各 $K$ 都能从保存的顺序直接取。

区间按问题做配对自助重抽样（1000 次，种子 0），题目顺序沿用基础排序检索结果里的顺序，
与评价模块写配对表时的顺序一致。

在 SubgraphRAG-main/retrieve 目录下运行：
    python -m rakgr.baseline.report -d webqsp --baseline results/baseline/qasubrag/webqsp/test \\
        --ours results/phase3/webqsp/test --out results/baseline/compare_webqsp.csv
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch

from rakgr.analysis.chain_rescore import load_questions
from rakgr.chain.evaluate import paired_bootstrap
from rakgr.chain.rerank import answer_served

K_LIST = (50, 100, 200)
PRIMARY_K = 100
METHODS = (('base', 'SubgraphRAG'), ('rakgr', 'RA-KGR'), ('qas', 'QAS-Retriever'))


def per_question(retrieval_dir, dataset, method, k_list=K_LIST, log=print):
    """{题号: {K: (关键三元组召回率, 答案实体召回率, 证据链完整, 答案证据齐备)}}。
    分母与官方 eval.py 一致：关键三元组非空、答案在图中；两个证据统计量对没有可达答案的题记 None。"""
    questions = load_questions(dataset, 'test')
    path = os.path.join(retrieval_dir, f'retrieval_{method}.pth')
    result = torch.load(path, weights_only=False)
    rows = {}
    for qid, entry in result.items():
        q = questions[qid]
        triples = [(t[0], t[1], t[2]) for t in entry['scored_triples']]
        targets = set(entry.get('target_relevant_triples') or [])
        answers = set(entry.get('a_entity_in_graph') or [])
        record = {}
        for k in k_list:
            top_names = set(triples[:k])
            entities = {t[0] for t in triples[:k]} | {t[2] for t in triples[:k]}
            tri = len(targets & top_names) / len(targets) if targets else None
            ans = len(answers & entities) / len(answers) if answers else None
            if not q['targets'] or k != PRIMARY_K:
                # 两个证据统计量只在 K=100 上算：带链打包的方法各 K 各打各的包，
                # 保存的顺序是 K=100 的，取别的前 K 条不是那个预算下的实际结果。
                record[k] = (tri, ans, None, None)
                continue
            top = []
            for name in triples[:k]:
                top.extend(q['index_of'].get(name, []))
            top = np.asarray(sorted(set(top)), dtype=np.int64)
            served, _, _ = answer_served(q, top)
            complete = float(len(q['targets'] - {q['names'][i] for i in top}) == 0)
            record[k] = (tri, ans, complete, None if np.isnan(served) else float(served))
        rows[qid] = record
    log(f'{method}：{len(rows)} 题')
    return rows


def compare(dataset, tables, order, k=PRIMARY_K, log=print):
    """三个方法两两之间的配对差（乙相对甲），四个指标各一行。"""
    names = [name for name, _ in METHODS if name in tables]
    ids_all = [qid for qid in order if all(qid in tables[name] for name in names)]
    metric_names = ['最短路径三元组召回率', '答案实体召回率', '证据链完整问题占比', '答案证据齐备问题占比']
    rows = []
    for index, left in enumerate(names):
        for right in names[index + 1:]:
            for position, metric in enumerate(metric_names):
                pairs = [(tables[left][qid][k][position], tables[right][qid][k][position])
                         for qid in ids_all]
                pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
                if not pairs:
                    continue
                a = np.array([p[0] for p in pairs], dtype=float)
                b = np.array([p[1] for p in pairs], dtype=float)
                diff, low, high = paired_bootstrap(a, b)
                rows.append({'数据集': dataset, 'K': k, '方法甲': left, '方法乙': right, '指标': metric,
                             '题数': len(pairs), '甲': a.mean(), '乙': b.mean(),
                             '差': diff, '区间下限': low, '区间上限': high})
    return pd.DataFrame(rows)


def levels(dataset, tables, order, k_list=K_LIST, log=print):
    """每个方法在各 K 下的四个指标读数（宏平均，分母各自非空的题）。"""
    metric_names = ['最短路径三元组召回率', '答案实体召回率', '证据链完整问题占比', '答案证据齐备问题占比']
    rows = []
    for name, label in METHODS:
        if name not in tables:
            continue
        for k in k_list:
            row = {'数据集': dataset, '方法': name, '名称': label, 'K': k}
            for position, metric in enumerate(metric_names):
                values = [tables[name][qid][k][position] for qid in order if qid in tables[name]]
                values = [v for v in values if v is not None]
                row[metric] = float(np.mean(values)) if values else None
                row[f'{metric}·题数'] = len(values)
            rows.append(row)
    return pd.DataFrame(rows)


def show_levels(frame):
    """打印读数表：两个证据统计量只在 K=100 上有值，别的预算留空。"""
    shown = frame.copy()
    for column in ('最短路径三元组召回率', '答案实体召回率', '证据链完整问题占比', '答案证据齐备问题占比'):
        shown[column] = (100 * shown[column].astype(float)).round(2)
    return shown[['名称', 'K', '最短路径三元组召回率', '答案实体召回率', '证据链完整问题占比',
                  '答案证据齐备问题占比']]


def sibling(path, ending):
    assert path.endswith('.csv'), path
    return path[:-len('.csv')] + ending + '.csv'


def main():
    parser = argparse.ArgumentParser(description='三个检索方法的同条件配对比较（纯 CPU）')
    parser.add_argument('-d', '--dataset', required=True)
    parser.add_argument('--ours', required=True, help='第三阶段评价目录（含 retrieval_base.pth 与 retrieval_rakgr.pth）')
    parser.add_argument('--baseline', required=True, help='基线评价目录（含 retrieval_qas.pth）')
    parser.add_argument('--out', required=True, help='配对差表写成这个 CSV；读数表写成 <去掉 .csv>_levels.csv')
    args = parser.parse_args()

    def log(message):
        print(message, flush=True)

    tables = {}
    for method, directory in (('base', args.ours), ('rakgr', args.ours), ('qas', args.baseline)):
        path = os.path.join(directory, f'retrieval_{method}.pth')
        if os.path.exists(path):
            tables[method] = per_question(directory, args.dataset, method, log=log)
    order = [qid for qid in torch.load(os.path.join(args.ours, 'retrieval_base.pth'),
                                       weights_only=False)]
    pairs = compare(args.dataset, tables, order, log=log)
    level = levels(args.dataset, tables, order, log=log)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    pairs.to_csv(args.out, index=False, encoding='utf-8-sig')
    level_path = sibling(args.out, '_levels')
    level.to_csv(level_path, index=False, encoding='utf-8-sig')
    log(f'写出 {args.out}（{len(pairs)} 行）与 {level_path}（{len(level)} 行）')
    pd.set_option('display.unicode.east_asian_width', True)
    pd.set_option('display.width', 300)
    shown = pairs.copy()
    for column in ('甲', '乙', '差', '区间下限', '区间上限'):
        shown[column] = (100 * shown[column]).round(2)
    print(shown.drop(columns=['数据集']).to_string(index=False))
    print()
    print(show_levels(level).to_string(index=False))


if __name__ == '__main__':
    main()
