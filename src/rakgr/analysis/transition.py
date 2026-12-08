"""关系转移规律的验证与训练无关的重排原型。

推理链上相邻两条三元组的关系组合（例如「婚姻配偶」之后接「任职机构」）服从数据集
层面的转移规律。这里从训练集最短路径统计「带方向的关系对」的出现次数，用来回答两个
问题：被漏掉的关键三元组能否由这种规律解释；只用这种规律重排能提升多少证据链完整率。
全部计算只用候选三元组的头、关系、尾与基础得分，不用测试集的答案信息。
"""
import itertools
import pickle
from collections import Counter

import networkx as nx
import numpy as np

FORWARD, BACKWARD = 1, -1


def load_processed(data_dir, dataset, split):
    with open(f'{data_dir}/{dataset}/processed/{split}.pkl', 'rb') as f:
        return pickle.load(f)


def path_sequences(sample, max_paths_per_pair=50):
    """主题实体到答案实体的最短路径，返回每条路径上的（三元组下标，行进方向）序列。
    行进方向从主题实体指向答案实体：沿知识图谱边方向记 +1，逆边方向记 -1。
    与官方取最短路径的规则一致：正向、反向都找，只保留两者中较短的。"""
    g = nx.DiGraph()
    for i, (h, r, t) in enumerate(zip(
            sample['h_id_list'], sample['r_id_list'], sample['t_id_list'])):
        # 关系下标是每个问题子图内部的局部编号，跨问题统计必须用关系名称。
        g.add_edge(h, t, triple_id=i, relation=sample['relation_list'][r])

    sequences = []

    def walk(nodes, direction):
        # nodes 的顺序是推理时从主题实体出发的顺序。正向沿边走，查 g[u][v]；
        # 逆向时节点顺序与边的方向相反，边本身是 v → u。
        seq = []
        for u, v in zip(nodes, nodes[1:]):
            edge = g[u][v] if direction == FORWARD else g[v][u]
            seq.append((edge['triple_id'], edge['relation'], direction))
        return seq

    for q in sample['q_entity_id_list']:
        for a in sample['a_entity_id_list']:
            try:
                forward = list(itertools.islice(
                    nx.all_shortest_paths(g, q, a), max_paths_per_pair))
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                forward = []
            try:
                backward = list(itertools.islice(
                    nx.all_shortest_paths(g, a, q), max_paths_per_pair))
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                backward = []
            if not forward and not backward:
                continue
            if forward and backward:
                length = min(len(forward[0]), len(backward[0]))
                forward = [p for p in forward if len(p) == length]
                backward = [p for p in backward if len(p) == length]
            # 反向找到的路径节点顺序是答案到主题，推理时从主题出发，逆着边走。
            sequences.extend(walk(p, FORWARD) for p in forward)
            sequences.extend(walk(p[::-1], BACKWARD) for p in backward)
    return sequences


def transition_counts(samples):
    """训练集最短路径上相邻两条三元组的（关系，方向）→（关系，方向）计数。"""
    pair, first, second = Counter(), Counter(), Counter()
    for sample in samples:
        for seq in path_sequences(sample):
            for (_, r1, d1), (_, r2, d2) in zip(seq, seq[1:]):
                pair[(r1, d1, r2, d2)] += 1
                first[(r1, d1)] += 1
                second[(r2, d2)] += 1
    return pair, first, second


class TransitionModel:
    """p(后一个关系 | 前一个关系) 的加平滑估计，向单变量分布收缩。"""

    def __init__(self, samples, smoothing=10.):
        self.pair, self.first, self.second = transition_counts(samples)
        self.smoothing = smoothing
        self.total = sum(self.second.values()) or 1

    def prob(self, r1, d1, r2, d2):
        unigram = self.second.get((r2, d2), 0) / self.total
        return ((self.pair.get((r1, d1, r2, d2), 0)
                 + self.smoothing * unigram)
                / (self.first.get((r1, d1), 0) + self.smoothing))

    def table(self):
        """(前关系, 方向) → { (后关系, 方向) : 概率 }，供逐对查表时减少计算。"""
        if not hasattr(self, '_table'):
            self._table = {}
            for (r1, d1, r2, d2) in self.pair:
                self._table.setdefault((r1, d1), {})[(r2, d2)] = self.prob(r1, d1, r2, d2)
        return self._table


class CandidateGraph:
    """一个问题子图内的候选三元组及其邻接关系（共享实体即相邻）。"""

    def __init__(self, sample):
        self.h = list(sample['h_id_list'])
        self.r = [sample['relation_list'][r] for r in sample['r_id_list']]
        self.t = list(sample['t_id_list'])
        self.by_entity = {}
        for i, (h, t) in enumerate(zip(self.h, self.t)):
            self.by_entity.setdefault(h, []).append(i)
            self.by_entity.setdefault(t, []).append(i)

    def predecessors(self, j):
        """所有与第 j 条三元组共享实体的三元组 i，以及 (i, j) 作为链上相邻两跳时
        各自的行进方向。进入 j 的实体决定 j 的方向，离开 i 的实体决定 i 的方向。"""
        for e in {self.h[j], self.t[j]}:
            d2 = FORWARD if e == self.h[j] else BACKWARD
            for i in self.by_entity.get(e, ()):
                if i == j:
                    continue
                d1 = FORWARD if e == self.t[i] else BACKWARD
                yield i, d1, d2


def chain_support(graph, scores, anchors, transition, fallback=1e-3, topic=()):
    """每条候选三元组的「证据链支持度」：支持它的最强前驱的基础得分乘以关系转移
    概率，在全部前驱上取最大。前驱限定在基础得分最高的 anchors 条以内。
    只遍历这些前驱的邻接三元组，不枚举全部相邻对。"""
    support = np.zeros(len(scores))
    order = np.argsort(-np.asarray(scores), kind='stable')[:anchors]
    table = transition.table()
    # 紧邻主题实体的三元组自己就是第一跳，不需要前驱支持；给定 topic 时只对
    # 不碰主题实体的候选（第二跳及以后）计算支持度。
    topic = set(topic)
    if topic:
        order = [i for i in order if graph.h[i] not in topic and graph.t[i] not in topic]
    default = {None: fallback}
    for i in order:
        if graph.h[i] == graph.t[i]:
            continue
        for e, d1 in ((graph.t[i], FORWARD), (graph.h[i], BACKWARD)):
            # 离开第 i 条三元组时经过的实体是 e：从尾实体离开是正向，从首实体离开是逆向。
            for j in graph.by_entity.get(e, ()):
                if j == i:
                    continue
                d2 = FORWARD if e == graph.h[j] else BACKWARD
                # 训练集里没见过的前关系按 fallback 处理（向单变量分布收缩后的量级）。
                value = scores[i] * table.get((graph.r[i], d1), default).get(
                    (graph.r[j], d2), fallback)
                if value > support[j]:
                    support[j] = value
    return support
