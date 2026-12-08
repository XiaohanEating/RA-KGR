"""读取 SubgraphRAG 的三元组检索结果，供遗漏分析使用。"""
import torch

TRIPLE_KEYS = ('question', 'scored_triples', 'q_entity_in_graph',
               'a_entity_in_graph', 'max_path_length', 'target_relevant_triples')


def hop_group(max_path_length):
    """按主题实体到答案实体的最短路径跳数分组；无路径记为 no_path。"""
    if max_path_length in (None, 0):
        return 'no_path'
    return '1' if max_path_length == 1 else ('2' if max_path_length == 2 else '3+')


def load_retrieval_results(path):
    """返回问题列表。每个问题包含按得分降序排列的候选三元组、得分，以及与候选
    列表对齐的「是否最短路径三元组」标记。"""
    raw = torch.load(path, weights_only=False)
    questions = []
    for id_, sample in raw.items():
        ranked = [(h, r, t) for h, r, t, _ in sample['scored_triples']]
        if len(ranked) == 0:
            continue
        targets = set(sample['target_relevant_triples'])
        if len(targets) == 0:
            continue
        first_rank = {}
        for rank, triple in enumerate(ranked):
            first_rank.setdefault(triple, rank)
        questions.append({
            'id': id_,
            'question': sample['question'],
            'hops': sample['max_path_length'],
            'group': hop_group(sample['max_path_length']),
            'ranked': ranked,
            'scores': [s for _, _, _, s in sample['scored_triples']],
            'topic': frozenset(sample['q_entity_in_graph']),
            'answer': frozenset(sample['a_entity_in_graph']),
            'targets': targets,
            'is_target': [triple in targets for triple in ranked],
            # 每个关键三元组在排序列表中的名次（从 0 起）。
            'target_ranks': sorted(first_rank[t] for t in targets if t in first_rank),
            'targets_unranked': sum(1 for t in targets if t not in first_rank),
        })
    return questions
