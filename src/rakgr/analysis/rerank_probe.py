"""训练无关的重排探针：在 SubgraphRAG 的得分排序上，只用结构规则重新挑选前 K 条，
看「证据链完整问题占比」能提升多少。用途是在设计算法之前回答「简单做法是否已经
够用」。全部规则只用候选三元组自身的头、关系、尾与得分，不用答案信息。
"""
import numpy as np
import pandas as pd

from rakgr.analysis.omission import answer_recall, table_chain_completeness, triple_recall


def top_k(q, k):
    return q['ranked'][:k]


def sibling_cap(q, k, cap=3):
    """按得分顺序取，同头同关系（或同尾同关系）的兄弟三元组最多取 cap 条。"""
    head, tail = {}, {}
    picked = []
    for h, r, t in q['ranked']:
        if head.get((h, r), 0) >= cap or tail.get((t, r), 0) >= cap:
            continue
        picked.append((h, r, t))
        head[(h, r)] = head.get((h, r), 0) + 1
        tail[(t, r)] = tail.get((t, r), 0) + 1
        if len(picked) == k:
            break
    return picked


def chain_extension(q, k, core_ratio=0.5, window=10):
    """前一半按得分取；后一半只从「与已选三元组共享实体」的候选里按得分取，
    候选范围为原排序的前 window·k 条。"""
    core = q['ranked'][:int(k * core_ratio)]
    picked = list(core)
    entities = set()
    for h, _, t in picked:
        entities.update((h, t))
    for h, r, t in q['ranked'][len(core):window * k]:
        if len(picked) == k:
            break
        if h in entities or t in entities:
            picked.append((h, r, t))
            entities.update((h, t))
    return picked


def with_picked(q, picked):
    """把重排结果包装成与原问题相同的结构，供官方口径的指标函数使用。"""
    targets = q['targets']
    return {**q, 'ranked': list(picked), 'is_target': [t in targets for t in picked]}


STRATEGIES = {
    '原始得分排序': top_k,
    '兄弟三元组上限3': lambda q, k: sibling_cap(q, k, 3),
    '兄弟三元组上限5': lambda q, k: sibling_cap(q, k, 5),
    '证据链延伸(半数,窗口10倍)': lambda q, k: chain_extension(q, k, 0.5, 10),
}


def compare(questions, k_list):
    rows = []
    for name, strategy in STRATEGIES.items():
        reranked = [with_picked(q, strategy(q, max(k_list))) for q in questions]
        chain = table_chain_completeness(reranked, k_list).set_index(['K', '跳数组'])
        for k in k_list:
            for group in ['1', '2', '3+']:
                qs = [q for q in reranked if q['group'] == group]
                if not qs:
                    continue
                rows.append({
                    '策略': name, 'K': k, '跳数组': group, '问题数': len(qs),
                    '证据链完整问题占比': chain.loc[(k, group), '证据链完整问题占比'],
                    '三元组召回率': np.mean([triple_recall(q, k) for q in qs]),
                    '答案实体召回率': np.mean([answer_recall(q, k) for q in qs]),
                })
    return pd.DataFrame(rows)
