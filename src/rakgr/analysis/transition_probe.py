"""用官方得分排序验证关系转移规律：覆盖率诊断与训练无关的重排原型。

用法：
    python -m rakgr.analysis.transition_probe -d webqsp
"""
import argparse
import os
import pickle

import numpy as np
import pandas as pd

from rakgr.analysis import omission
from rakgr.analysis.results import load_retrieval_results
from rakgr.analysis.transition import (
    CandidateGraph, TransitionModel, chain_support, load_processed)

DATA_DIR = 'SubgraphRAG-main/retrieve/data_files'
OFFICIAL = {
    'webqsp': 'SubgraphRAG-main/reason/scored_triples/webqsp_240912_unidir_test.pth',
    'cwq': 'SubgraphRAG-main/reason/scored_triples/cwq_240907_unidir_test.pth',
}
CACHE_DIR = 'results/phase3/cache'
LAMBDAS = (0., 0.5, 1., 2., 4.)
ANCHORS = (100, 300)
K = 100


def named_triples(sample):
    entities = sample['text_entity_list'] + sample['non_text_entity_list']
    relations = sample['relation_list']
    return [(entities[h], relations[r], entities[t]) for h, r, t in zip(
        sample['h_id_list'], sample['r_id_list'], sample['t_id_list'])]


def question_inputs(dataset):
    """把官方得分对齐到预处理样本的候选三元组上。"""
    processed = {s['id']: s for s in load_processed(DATA_DIR, dataset, 'test')}
    questions = []
    for q in load_retrieval_results(OFFICIAL[dataset]):
        sample = processed[q['id']]
        score_of = {}
        for (h, r, t), score in zip(q['ranked'], q['scores']):
            score_of.setdefault((h, r, t), score)
        names = named_triples(sample)
        if any(name not in score_of for name in names):
            continue
        questions.append((q, sample, names, np.array([score_of[n] for n in names])))
    return questions


def coverage(questions, transition):
    """被漏掉的关键三元组里，有多少能被一步机制够到：它与一条已检索到的三元组相邻，
    且这个带方向的关系对在训练集最短路径里出现过。"""
    rows = []
    for q, sample, names, scores in questions:
        if q['group'] == '1':
            continue
        graph = CandidateGraph(sample)
        top = set(np.argsort(-scores, kind='stable')[:K])
        is_target = [name in q['targets'] for name in names]
        for j, name in enumerate(names):
            if not is_target[j] or j in top:
                continue
            neighbours = [(i, d1, d2) for i, d1, d2 in graph.predecessors(j)
                          if is_target[i] and i in top]
            seen = any(transition.pair.get(
                (graph.r[i], d1, graph.r[j], d2), 0) > 0 for i, d1, d2 in neighbours)
            rows.append({'跳数组': q['group'], '与已检索的关键三元组相邻': bool(neighbours),
                         '关系对在训练集出现过': seen})
    df = pd.DataFrame(rows)
    return df.groupby('跳数组').mean().assign(三元组数=df.groupby('跳数组').size())


def rerank_tables(questions, transition, topic_aware):
    support_cache = {}
    rows = []
    for anchors in ANCHORS:
        for q, sample, names, scores in questions:
            topic = sample['q_entity_id_list'] if topic_aware else ()
            support_cache[(anchors, q['id'])] = chain_support(
                CandidateGraph(sample), scores, anchors, transition, topic=topic)
    for anchors in ANCHORS:
        for lam in LAMBDAS:
            reranked = []
            for q, sample, names, scores in questions:
                order = np.argsort(-(scores + lam * support_cache[(anchors, q['id'])]),
                                   kind='stable')
                ranked = [names[i] for i in order]
                reranked.append({**q, 'ranked': ranked,
                                 'is_target': [t in q['targets'] for t in ranked]})
            chain = omission.table_chain_completeness(reranked, [K]).set_index('跳数组')
            for group in ['1', '2', '3+']:
                qs = [q for q in reranked if q['group'] == group]
                if not qs:
                    continue
                rows.append({
                    '前驱范围': anchors, '权重': lam, '跳数组': group, '问题数': len(qs),
                    '证据链完整问题占比': chain.loc[group, '证据链完整问题占比'],
                    '三元组召回率': np.mean([omission.triple_recall(q, K) for q in qs]),
                    '答案实体召回率': np.mean([omission.answer_recall(q, K) for q in qs]),
                })
    return pd.DataFrame(rows)


def main(dataset):
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache = f'{CACHE_DIR}/{dataset}_transition.pkl'
    if os.path.exists(cache):
        with open(cache, 'rb') as f:
            transition = pickle.load(f)
    else:
        transition = TransitionModel(load_processed(DATA_DIR, dataset, 'train'))
        with open(cache, 'wb') as f:
            pickle.dump(transition, f)
    print(f'{dataset}：训练集最短路径上的关系对种类 {len(transition.pair)}，'
          f'出现总次数 {sum(transition.pair.values())}', flush=True)

    questions = question_inputs(dataset)
    print(f'对齐到候选三元组的问题数 {len(questions)}', flush=True)
    cov = coverage(questions, transition)
    print()
    print('== 被漏掉的关键三元组的覆盖率（前 100 条之外）')
    print(cov.round(3).to_string())
    cov.to_csv(f'results/phase3/{dataset}_transition_coverage.csv', encoding='utf-8-sig')

    for topic_aware in (False, True):
        table = rerank_tables(questions, transition, topic_aware)
        tag = '只给远离主题实体的候选加支持度' if topic_aware else '全部候选加支持度'
        print()
        print(f'== 关系转移重排（K={K}，{tag}）')
        print(table.round(3).to_string(index=False))
        suffix = 'far' if topic_aware else 'all'
        table.to_csv(f'results/phase3/{dataset}_transition_rerank_{suffix}.csv',
                     index=False, encoding='utf-8-sig')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='关系转移规律的验证')
    parser.add_argument('-d', '--dataset', required=True, choices=list(OFFICIAL))
    main(parser.parse_args().dataset)
