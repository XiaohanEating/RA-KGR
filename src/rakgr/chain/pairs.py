"""候选三元组之间的邻接关系（共享实体即相邻）与链上相邻两跳的样本构造。

行进方向从主题实体指向答案实体：沿知识图谱的边方向记 +1，逆着边方向记 -1。
对一对相邻三元组 (i, j)，i 是前驱、j 是后继：i 从某个实体离开（从尾实体离开是 +1，
从首实体离开是 -1），j 从同一个实体进入（从首实体进入是 +1，从尾实体进入是 -1）。
"""
import numpy as np

FORWARD, BACKWARD = 1, -1
# 每批前驱数、每个前驱的后继上限：一批相邻对最多 64 × 40 = 2560 对。
ANCHOR_BATCH = 64
CHILDREN_CAP = 40


class Adjacency:
    def __init__(self, h, t):
        self.h = np.asarray(h)
        self.t = np.asarray(t)
        # 排序后按实体切片，避免逐条循环。
        keys = np.concatenate([self.h, self.t])
        triple_ids = np.concatenate([np.arange(len(self.h)), np.arange(len(self.h))])
        order = np.argsort(keys, kind='stable')
        keys, triple_ids = keys[order], triple_ids[order]
        self.entities, starts = np.unique(keys, return_index=True)
        starts = list(starts) + [len(keys)]
        self.by_entity = {
            e: triple_ids[starts[k]:starts[k + 1]]
            for k, e in enumerate(self.entities)}

    def _children(self, i, entity, direction, scores, must_keep, cap):
        """第 i 条三元组从实体 entity 离开时的全部后继。cap 不为空时每个前驱的后继数
        封顶：must_keep 指定的后继全部保留，其余按基础得分取高的补足。枢纽实体可以
        连着几千条三元组，不封顶时相邻对数量没有上限，会把显存与内存耗尽。"""
        js = self.by_entity[entity]
        js = js[js != i]
        if cap is None or len(js) <= cap:
            return js
        forced = js[must_keep[js]] if must_keep is not None else js[:0]
        rest = js[~must_keep[js]] if must_keep is not None else js
        room = cap - len(forced)
        if room <= 0:
            return forced
        top = rest[np.argsort(-scores[rest], kind='stable')[:room]]
        return np.concatenate([forced, top])

    def pairs_from(self, anchors, scores=None, must_keep=None, cap=None):
        """枚举「anchors 中的前驱 → 其后继」的全部相邻对。
        返回 (前驱下标, 后继下标, 前驱方向, 后继方向) 四个等长数组；前驱下标分段连续。
        scores 与 must_keep（与候选等长的布尔数组）只在给定 cap 时使用。"""
        if len(anchors) == 0:
            empty = np.zeros(0, dtype=np.int64)
            return empty, empty, empty, empty
        i_idx, j_idx, d1, d2 = [], [], [], []
        for i in np.asarray(anchors):
            a, b = self.h[i], self.t[i]
            if a == b:
                continue
            js = self._children(i, b, FORWARD, scores, must_keep, cap)
            if len(js):
                i_idx.append(np.full(len(js), i))
                j_idx.append(js)
                d1.append(np.full(len(js), FORWARD))
                d2.append(np.where(self.h[js] == b, FORWARD, BACKWARD))
            js = self._children(i, a, BACKWARD, scores, must_keep, cap)
            if len(js):
                i_idx.append(np.full(len(js), i))
                j_idx.append(js)
                d1.append(np.full(len(js), BACKWARD))
                d2.append(np.where(self.h[js] == a, FORWARD, BACKWARD))
        if not i_idx:
            empty = np.zeros(0, dtype=np.int64)
            return empty, empty, empty, empty
        return (np.concatenate(i_idx), np.concatenate(j_idx),
                np.concatenate(d1), np.concatenate(d2))


def positive_pairs(path_sequences):
    """最短路径上相邻两跳组成的正例集合 {(前驱下标, 前驱方向, 后继下标, 后继方向)}。"""
    positives = set()
    for seq in path_sequences:
        for (i, _, d1), (j, _, d2) in zip(seq, seq[1:]):
            positives.add((i, d1, j, d2))
    return positives


def direction_index(d1, d2):
    """四种方向组合编码为 0 到 3。"""
    return ((np.asarray(d1) == FORWARD).astype(np.int64) * 2
            + (np.asarray(d2) == FORWARD).astype(np.int64))


def anchor_batches(question, positives, num_anchors):
    """列表损失使用的前驱：紧邻主题实体的基础得分前 num_anchors 条，加上正例的前驱。
    按每批 64 个前驱切分，每批单独做前向、损失、反向，使峰值显存不随问题变化。"""
    ranked = np.argsort(-question['scores'], kind='stable')
    top = ranked[question['touches_topic'][ranked]][:num_anchors]
    anchors = np.unique(np.concatenate([
        top, np.array([p[0] for p in positives], dtype=np.int64)]))
    return [anchors[start:start + ANCHOR_BATCH] for start in range(0, len(anchors), ANCHOR_BATCH)]


def capped_pairs(question, anchors, positives, cap):
    """一批前驱的全部后继（每个前驱封顶 cap 条），附「是否正例」标记。"""
    must_keep = np.zeros(len(question['scores']), dtype=bool)
    for (_, _, j, _) in positives:
        must_keep[j] = True
    pairs = question['adjacency'].pairs_from(
        anchors, scores=question['scores'], must_keep=must_keep, cap=cap)
    if len(pairs[0]) == 0:
        return None
    i_idx, j_idx, d1, d2 = pairs
    is_positive = np.fromiter(
        ((int(a), int(b), int(c), int(e)) in positives
         for a, b, c, e in zip(i_idx, d1, j_idx, d2)),
        dtype=bool, count=len(i_idx))
    return i_idx, j_idx, d1, d2, is_positive


def uncapped_pairs(question, anchors):
    """一批前驱的全部后继，不封顶。只用于统计与内存检查，不进入训练。"""
    return question['adjacency'].pairs_from(anchors)


def subsample_pairs(question, pairs, negatives_per_positive=10, rng=None):
    """逐对损失（对照用）在一个批次内的样本：全部正例，加上「后继基础得分高的
    优先」的负例。负例不超过正例的 negatives_per_positive 倍，其中一半取后继基础
    得分最高的，另一半随机取；没有正例的批次只取 40 条随机负例。"""
    i_idx, j_idx, d1, d2, is_positive = pairs
    pos, neg = np.flatnonzero(is_positive), np.flatnonzero(~is_positive)
    if len(pos):
        budget = min(len(neg), negatives_per_positive * len(pos))
    else:
        budget = min(len(neg), 40)
    if len(neg) > budget:
        order = neg[np.argsort(-question['scores'][j_idx[neg]], kind='stable')]
        half = budget // 2
        rng = rng if rng is not None else np.random.default_rng(len(i_idx))
        chosen = np.concatenate([
            order[:half], rng.choice(order[half:], budget - half, replace=False)])
        neg = chosen
    keep = np.sort(np.concatenate([pos, neg]))
    return i_idx[keep], j_idx[keep], d1[keep], d2[keep], is_positive[keep]
