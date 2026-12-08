"""从已保存的检索结果重算统计量（纯 CPU，不占显卡，不需要重任务锁）。

评价代码改动后（例如新增统计量）不必重跑评价：retrieval_<方法>.pth 里存着每题前 500 条
三元组（首实体名、关系、尾实体名、得分）。这里把它们映射回候选下标，按指标定义重算
证据链完整问题占比与答案证据齐备问题占比，并给出相对基础排序的配对自助区间。
在 SubgraphRAG-main/retrieve 目录下运行：
    python -m rakgr.analysis.chain_rescore --retrieval results/phase3/webqsp/test -d webqsp
"""
import argparse
import os
import pickle
import time

import numpy as np
import pandas as pd
import torch

from rakgr.analysis.results import hop_group
from rakgr.chain.evaluate import paired_bootstrap
from rakgr.chain.rerank import answer_served

K_LIST = (50, 100, 200)


def load_questions(dataset, split):
    """候选子图的结构（不加载模型与嵌入）：三元组、名字、关键三元组、主题与答案实体。"""
    with open(f'data_files/{dataset}/processed/{split}.pkl', 'rb') as f:
        data = pickle.load(f)
    labels = torch.load(f'data_files/{dataset}/triple_scores/{split}.pth', weights_only=False)
    questions = {}
    for sample in data:
        entities = sample['text_entity_list'] + sample['non_text_entity_list']
        names = [(entities[h], sample['relation_list'][r], entities[t])
                 for h, r, t in zip(sample['h_id_list'], sample['r_id_list'], sample['t_id_list'])]
        index_of = {}
        for i, name in enumerate(names):
            index_of.setdefault(name, []).append(i)
        label = labels[sample['id']]
        questions[sample['id']] = {
            'h_id': np.asarray(sample['h_id_list'], dtype=np.int64),
            't_id': np.asarray(sample['t_id_list'], dtype=np.int64),
            'names': names, 'index_of': index_of,
            'targets': {names[i] for i in np.flatnonzero(np.asarray(label['triple_scores']))},
            'q_entity_id_list': sample['q_entity_id_list'],
            'answer_ids': sorted(set(sample['a_entity_id_list'])),
            'max_path_length': label['max_path_length'], 'hops': hop_group(label['max_path_length'])}
    return questions


def rescore(retrieval_dir, dataset, k_list=K_LIST, split='test', log=print):
    """对目录下每个 retrieval_<方法>.pth，在各个 K 下重算两个统计量。
    返回 (汇总表, 相对基础排序的配对差表)。"""
    started = time.time()
    questions = load_questions(dataset, split)
    log(f'候选子图 {len(questions)} 题，加载 {time.time() - started:.0f} 秒')
    files = sorted(f for f in os.listdir(retrieval_dir)
                   if f.startswith('retrieval_') and f.endswith('.pth'))
    # 逐题标记：{(方法, K): [(题序号, 证据链完整, 答案证据齐备)]}
    marks, hops = {}, {}
    for file in files:
        name = file[len('retrieval_'):-len('.pth')]
        result = torch.load(os.path.join(retrieval_dir, file), weights_only=False)
        for k in k_list:
            rows = []
            for qid, entry in result.items():
                q = questions[qid]
                if not q['targets']:
                    continue
                top = []
                for triple in entry['scored_triples'][:k]:
                    top.extend(q['index_of'].get(tuple(triple[:3]), []))
                top = np.asarray(sorted(set(top)), dtype=np.int64)
                served, _, _ = answer_served(q, top)
                rows.append((qid, float(len(q['targets'] - {q['names'][i] for i in top}) == 0),
                             served, q['hops']))
            marks[(name, k)] = rows
        log(f'{name}：{len(result)} 题')
    if ('base', 100) not in marks:
        raise ValueError('目录里没有 retrieval_base.pth，无法与基础排序比较')

    order = [r[0] for r in marks[('base', 100)]]
    position = {qid: i for i, qid in enumerate(order)}
    hops = np.array([r[3] for r in marks[('base', 100)]])
    summary, paired = [], []
    for (name, k), rows in marks.items():
        complete = np.array([r[1] for r in rows])
        served = np.array([r[2] for r in rows], dtype=float)
        summary.append({'方法': name, 'K': k, '问题数': len(rows),
                        '证据链完整问题占比': complete.mean(), '答案证据齐备问题占比': np.nanmean(served),
                        '一跳题证据链完整': complete[hops == '1'].mean() if (hops == '1').any() else np.nan,
                        '两跳题证据链完整': complete[hops == '2'].mean() if (hops == '2').any() else np.nan,
                        '一跳题答案证据齐备': np.nanmean(served[hops == '1']) if (hops == '1').any() else np.nan,
                        '两跳题答案证据齐备': np.nanmean(served[hops == '2']) if (hops == '2').any() else np.nan})
        base_complete = np.array([r[1] for r in marks[('base', k)]])
        base_served = np.array([r[2] for r in marks[('base', k)]], dtype=float)
        assert [r[0] for r in rows] == [r[0] for r in marks[('base', k)]], '各方法的问题顺序不一致'
        d, lo, hi = paired_bootstrap(base_complete, complete)
        both = ~np.isnan(base_served) & ~np.isnan(served)
        s, slo, shi = paired_bootstrap(base_served[both], served[both])
        row = {'方法': name, 'K': k, '问题数': len(rows),
               '证据链完整问题占比的差': d, '区间下限': lo, '区间上限': hi,
               '答案证据齐备的题数': int(both.sum()),
               '答案证据齐备问题占比的差': s, '齐备区间下限': slo, '齐备区间上限': shi}
        # 按跳数分组的配对差：一跳题与两跳题各自与基础排序比。
        for hop, label in (('1', '一跳题'), ('2', '两跳题')):
            mask = hops == hop
            if not mask.any():
                continue
            d, lo, hi = paired_bootstrap(base_complete[mask], complete[mask])
            row[f'{label}证据链完整的差'] = d
            row[f'{label}完整区间下限'], row[f'{label}完整区间上限'] = lo, hi
            part = mask & both
            s, slo, shi = paired_bootstrap(base_served[part], served[part])
            row[f'{label}答案证据齐备的差'] = s
            row[f'{label}齐备区间下限'], row[f'{label}齐备区间上限'] = slo, shi
        paired.append(row)
    summary = pd.DataFrame(summary).sort_values(['K', '方法']).reset_index(drop=True)
    paired = pd.DataFrame(paired).sort_values(['K', '方法']).reset_index(drop=True)
    return summary, paired


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='从已保存的检索结果重算两个统计量（纯 CPU）')
    parser.add_argument('--retrieval', required=True, help='存有 retrieval_<方法>.pth 的目录')
    parser.add_argument('-d', '--dataset', default='webqsp')
    parser.add_argument('--split', default='test')
    parser.add_argument('-k', '--k_list', default='50,100,200')
    args = parser.parse_args()
    summary, paired = rescore(args.retrieval, args.dataset,
                              tuple(int(k) for k in args.k_list.split(',')), args.split)
    summary.to_csv(os.path.join(args.retrieval, 'rescore_summary.csv'), index=False, encoding='utf-8-sig')
    paired.to_csv(os.path.join(args.retrieval, 'rescore_paired_bootstrap.csv'), index=False, encoding='utf-8-sig')
    pd.set_option('display.unicode.east_asian_width', True)
    print(summary.round(4).to_string(index=False))
    print()
    print(paired[paired.K == 100].round(4).to_string(index=False))
