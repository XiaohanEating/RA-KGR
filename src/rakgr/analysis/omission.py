"""关键三元组遗漏分析：在最短路径三元组这一监督信号上，刻画 SubgraphRAG 的
逐条排序在固定检索预算下漏掉关键证据的位置、代价与可识别性。

所有统计都以问题为独立单位：先在每个问题内计算比例，再对问题取平均。
"""
from collections import Counter

import numpy as np
import pandas as pd


def triple_recall(q, k):
    # 不同实体可以同名，排序列表里会出现文本相同的多条三元组，按去重后的集合计。
    return len(set(t for t, flag in zip(q['ranked'][:k], q['is_target'][:k]) if flag))         / len(q['targets'])


def answer_recall(q, k):
    entities = set()
    for h, _, t in q['ranked'][:k]:
        entities.update((h, t))
    return len(q['answer'] & entities) / len(q['answer'])


def position_of(triple, q):
    """关键三元组相对主题实体与答案实体的位置。"""
    h, _, t = triple
    topic = h in q['topic'] or t in q['topic']
    answer = h in q['answer'] or t in q['answer']
    if topic and answer:
        return '两端都是'
    return '主题实体一侧' if topic else ('答案实体一侧' if answer else '中间跳')


def table_recall_by_hops(questions, k_list):
    rows = []
    for k in k_list:
        for group in ['1', '2', '3+']:
            qs = [q for q in questions if q['group'] == group]
            if not qs:
                continue
            rows.append({
                'K': k, '跳数组': group, '问题数': len(qs),
                '三元组召回率': np.mean([triple_recall(q, k) for q in qs]),
                '答案实体召回率': np.mean([answer_recall(q, k) for q in qs]),
            })
    return pd.DataFrame(rows)


def table_chain_completeness(questions, k_list):
    """关键三元组全部被检索到的问题占比，以及各位置上的召回率。"""
    rows = []
    for k in k_list:
        for group in ['1', '2', '3+']:
            qs = [q for q in questions if q['group'] == group]
            if not qs:
                continue
            rows.append({
                'K': k, '跳数组': group, '问题数': len(qs),
                '证据链完整问题占比': np.mean([triple_recall(q, k) == 1 for q in qs]),
            })
    return pd.DataFrame(rows)


def table_position_recall(questions, k_list):
    rows = []
    for k in k_list:
        for group in ['2', '3+']:
            per_position = {}
            for q in questions:
                if q['group'] != group:
                    continue
                got, tot = Counter(), Counter()
                # 同名实体会让同一条文本出现多次，按去重后的集合计。
                for triple in set(t for t, flag in zip(q['ranked'][:k], q['is_target'][:k]) if flag):
                    got[position_of(triple, q)] += 1
                for triple in q['targets']:
                    tot[position_of(triple, q)] += 1
                for pos in tot:
                    per_position.setdefault(pos, []).append(got[pos] / tot[pos])
            for pos, vals in sorted(per_position.items()):
                rows.append({
                    'K': k, '跳数组': group, '位置': pos, '问题数': len(vals),
                    '该位置召回率': np.mean(vals),
                })
    return pd.DataFrame(rows)


def table_headroom(questions, k_list):
    """把一个问题的全部关键三元组检索齐所需的最少检索条数。"""
    rows = []
    for group in ['1', '2', '3+']:
        need = np.array([max(q['target_ranks']) + 1 for q in questions
                         if q['group'] == group and q['target_ranks']])
        if len(need) == 0:
            continue
        row = {'跳数组': group, '问题数': len(need)}
        for p in (50, 75, 90):
            row[f'检索齐所需条数的{p}%分位'] = int(np.percentile(need, p))
        for k in k_list:
            row[f'{k}条内检索齐的问题占比'] = np.mean(need <= k)
        rows.append(row)
        # 在 K=100 下证据链不完整的问题，还需要多少条才能补齐。
        rest = need[need > 100]
        if len(rest):
            rows.append({
                '跳数组': f'{group}（100条内未检索齐）', '问题数': len(rest),
                **{f'检索齐所需条数的{p}%分位': int(np.percentile(rest, p))
                   for p in (50, 75, 90)},
                **{f'{k}条内检索齐的问题占比': np.mean(rest <= k) for k in k_list},
            })
    return pd.DataFrame(rows)


def redundancy_share(q, k, min_group=3):
    """前 k 条中，与同头同关系（或同尾同关系）的至少 min_group-1 条三元组挤在
    一起的条数占比。同一关系实例的大量尾实体在语义上互相替代，只用到一条即可。"""
    top = q['ranked'][:k]
    head_groups = Counter((h, r) for h, r, _ in top)
    tail_groups = Counter((t, r) for _, r, t in top)
    crowded = sum(
        1 for h, r, t in top
        if head_groups[(h, r)] >= min_group or tail_groups[(t, r)] >= min_group)
    return crowded / len(top)


def table_redundancy(questions, k_list):
    rows = []
    for k in k_list:
        for group in ['1', '2', '3+']:
            qs = [q for q in questions if q['group'] == group]
            if not qs:
                continue
            shares = [redundancy_share(q, k) for q in qs]
            rows.append({
                'K': k, '跳数组': group, '问题数': len(qs),
                '冗余三元组占比': np.mean(shares),
            })
    df = pd.DataFrame(rows)

    # 证据链不完整的问题，其冗余是否更高：用秩检验给出「不完整问题的冗余高于
    # 完整问题」的概率（0.5 表示两者无差别）。
    compare_rows = []
    for k in k_list:
        for group in ['1', '2', '3+']:
            qs = [q for q in questions if q['group'] == group]
            if not qs:
                continue
            incomplete = [redundancy_share(q, k) for q in qs if triple_recall(q, k) < 1]
            complete = [redundancy_share(q, k) for q in qs if triple_recall(q, k) == 1]
            if len(incomplete) < 5 or len(complete) < 5:
                continue
            all_vals = np.array(incomplete + complete)
            ranks = pd.Series(all_vals).rank().values
            n1, n2 = len(incomplete), len(complete)
            compare_rows.append({
                'K': k, '跳数组': group, '不完整问题数': n1, '完整问题数': n2,
                '不完整问题冗余占比': np.mean(incomplete),
                '完整问题冗余占比': np.mean(complete),
                '不完整问题冗余更高的概率': (ranks[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n2),
            })
    return df, pd.DataFrame(compare_rows)


def structural_features(q):
    """每个候选三元组的结构特征，全部不依赖答案信息。"""
    deg = Counter()
    rel_freq = Counter()
    head_group = Counter()
    tail_group = Counter()
    edges = set()
    for h, r, t in q['ranked']:
        deg.update((h, t))
        rel_freq[r] += 1
        head_group[(h, r)] += 1
        tail_group[(t, r)] += 1
        edges.add((h, t))

    def features(triple):
        h, r, t = triple
        return {
            '连接主题实体': float(h in q['topic'] or t in q['topic']),
            '头实体度': np.log1p(deg[h]),
            '尾实体度': np.log1p(deg[t]),
            '关系在子图中的频次': np.log1p(rel_freq[r]),
            '同头同关系三元组数': np.log1p(head_group[(h, r)]),
            '同尾同关系三元组数': np.log1p(tail_group[(t, r)]),
            '存在反向边': float((t, h) in edges),
        }

    return features


def target_rows(questions, k):
    """每个关键三元组一行：结构特征与「前 k 条内未被检索到」的标记。"""
    rows = []
    for index, q in enumerate(questions):
        if q['group'] == 'no_path':
            continue
        features = structural_features(q)
        for triple in q['targets']:
            row = features(triple)
            row.update({
                '问题序号': index, '跳数组': q['group'],
                '位置': position_of(triple, q),
                '被漏掉': float(not any(
                    ranked == triple and flag
                    for ranked, flag in zip(q['ranked'][:k], q['is_target'][:k]))),
            })
            rows.append(row)
    return pd.DataFrame(rows)


def miss_rate_by_position(rows):
    out = rows.groupby(['跳数组', '位置'])['被漏掉'].agg(['mean', 'count']).reset_index()
    return out.rename(columns={'mean': '漏检率', 'count': '三元组数'})


def risk_estimability(rows, feature_names):
    """只用结构特征能否识别将被漏掉的关键三元组。按问题序号奇偶把问题分成
    两半，一半拟合逻辑回归，另一半报告判别能力（AUC，0.5 等于随机）。"""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler

    train = rows[rows['问题序号'] % 2 == 0]
    test = rows[rows['问题序号'] % 2 == 1]
    scaler = StandardScaler().fit(train[feature_names])
    model = LogisticRegression(max_iter=5000).fit(
        scaler.transform(train[feature_names]), train['被漏掉'])
    prob = model.predict_proba(scaler.transform(test[feature_names]))[:, 1]

    result = []
    subsets = [('全部', np.ones(len(test), bool))] + [
        (g, (test['跳数组'] == g).values) for g in sorted(test['跳数组'].unique())]
    for group, index in subsets:
        if index.sum() < 30 or np.unique(test['被漏掉'].values[index]).size < 2:
            continue
        y, p = test['被漏掉'].values[index], prob[index]
        rng = np.random.default_rng(0)
        aucs = []
        for _ in range(500):
            boot = rng.integers(0, len(y), len(y))
            if np.unique(y[boot]).size < 2:
                continue
            aucs.append(roc_auc_score(y[boot], p[boot]))
        result.append({
            '跳数组': group, '三元组数': int(index.sum()),
            '漏检率': y.mean(), 'AUC': roc_auc_score(y, p),
            'AUC的95%区间下限': np.percentile(aucs, 2.5),
            'AUC的95%区间上限': np.percentile(aucs, 97.5),
        })
    coefficients = pd.DataFrame({
        '特征': feature_names, '系数': model.coef_[0]}).set_index('特征')
    return pd.DataFrame(result), coefficients
