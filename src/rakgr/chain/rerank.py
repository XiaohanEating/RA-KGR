"""模块二：风险感知重排序。

b(t) = g_ψ(q) · max_{t1 → t, t1 在前驱范围内} s(t1) · c_θ(q, t1, t)
s'(t) = s(t) + λ · b(t) · 1[t 不与主题实体相邻]
"""
import numpy as np
import torch

from rakgr.chain.pairs import direction_index

# 推理时相容性按块计算，每块 8192 对的中间结果约占显存 300MB，与问题大小无关。
PAIR_CHUNK = 8192


def enumerate_pairs(question, max_anchors, scope='topic'):
    """枚举前驱范围内的全部相邻对。前驱限定在基础得分最高的 max_anchors 条以内
    （max_anchors 为 None 时不限，全部候选都可以做前驱）；
    scope='topic' 时前驱还必须紧邻主题实体：证据链从主题实体出发，远离主题实体的
    候选只接受第一跳的支持；scope='all' 时不加这个限制。
    返回 (前驱下标, 后继下标, 前驱方向, 后继方向, 前驱名次)。"""
    scores = question['scores']
    order = np.argsort(-scores, kind='stable')
    if scope == 'topic':
        order = order[question['touches_topic'][order]]
    if max_anchors is not None:
        order = order[:max_anchors]
    i_idx, j_idx, d1, d2 = question['adjacency'].pairs_from(order)
    rank = np.empty(len(scores), dtype=np.int64)
    rank[np.argsort(-scores, kind='stable')] = np.arange(len(scores))
    return i_idx, j_idx, d1, d2, rank[i_idx]


@torch.no_grad()
def pair_logits(question, scorer, pairs, chunk=PAIR_CHUNK):
    """对枚举好的相邻对计算相容性的 logit（显卡上的一维张量）。分块前向，
    显存峰值只与块大小有关。"""
    i_idx, j_idx, d1, d2, anchor_rank = pairs
    # 有 start 的模型整道题只准备一次（相容性模型算好全部候选的隐表示），
    # 各块只做逐对的轻量计算；其余模型每块完整调用一次。
    score = scorer.start(question) if hasattr(scorer, 'start') else None
    if score is None and hasattr(scorer, 'bind'):
        scorer.bind(question)
    device = question['features'].device
    logits = []
    for start in range(0, len(i_idx), chunk):
        part = slice(start, start + chunk)
        index = (torch.from_numpy(i_idx[part]).to(device),
                 torch.from_numpy(j_idx[part]).to(device),
                 torch.from_numpy(direction_index(d1[part], d2[part])).to(device))
        logits.append(score(*index) if score else scorer(question['features'], *index))
    return torch.cat(logits)


@torch.no_grad()
def compat_from_pairs(question, scorer, pairs, chunk=PAIR_CHUNK):
    """对枚举好的相邻对计算相容性，返回 (前驱下标, 后继下标, 相容性, 前驱名次)
    四个数组；没有相邻对时前三个为空数组。"""
    i_idx, j_idx, d1, d2, anchor_rank = pairs
    if len(i_idx) == 0:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty, np.zeros(0), anchor_rank
    return i_idx, j_idx, torch.sigmoid(pair_logits(question, scorer, pairs, chunk)).cpu().numpy(), anchor_rank


@torch.no_grad()
def chain_support(question, scorer, max_anchors, scope='topic'):
    """enumerate_pairs 与 compat_from_pairs 的合并，供训练时的验证使用。"""
    return compat_from_pairs(
        question, scorer, enumerate_pairs(question, max_anchors, scope))


def sibling_support(question, pairs, anchors, use_predecessor_score=True):
    """并列支持：同一个主题实体、同一个关系的一组三元组互为并列（一个一跳问题的多个答案
    常常就是这样的一组三元组：都从主题实体出发，或都指向主题实体）。
    前驱范围内的三元组 i 把自己的基础得分传给与它并列的 j。返回与候选等长的数组：
    每条三元组从并列伙伴那里得到的最大支持（不乘伙伴得分时为 1 或 0）。
    pairs 是 enumerate_pairs 的输出（带方向）。"""
    scores, h, t = question['scores'], question['h_id'], question['t_id']
    relation, topic = question['r_id'], question['topic']
    i_idx, j_idx, d1, d2, anchor_rank = pairs
    support = np.zeros(len(scores))
    if not len(i_idx):
        return support
    mask = np.ones(len(i_idx), bool) if anchors is None else anchor_rank < anchors
    # 共享实体：前驱从尾实体离开（+1）时是前驱的尾实体，否则是首实体。
    shared = np.where(d1 == 1, t[i_idx], h[i_idx])
    # 并列：两条三元组都从共享的主题实体出发，或都以共享的主题实体为尾，并且关系相同。
    outward = (d1 == -1) & (d2 == 1) & topic[shared]
    inward = (d1 == 1) & (d2 == -1) & topic[shared]
    keep = mask & (relation[i_idx] == relation[j_idx]) & (outward | inward)
    if keep.any():
        weight = scores[i_idx[keep]] if use_predecessor_score else np.ones(int(keep.sum()))
        np.maximum.at(support, j_idx[keep], weight)
    return support


def best_partners(pairs, compat, size):
    """每条三元组的最佳伙伴：与它相邻的对里相容性最大的那条（两个方向都算）。
    size 是候选三元组数。返回 (伙伴下标数组，没有伙伴时为 -1；对应的相容性数组)。"""
    i_idx, j_idx = pairs[0], pairs[1]
    compat = np.asarray(compat, dtype=np.float64)
    best = np.full(size, -1, dtype=np.int64)
    best_c = np.zeros(size)
    if not len(i_idx):
        return best, best_c
    # 按相容性从小到大写入，后写方向覆盖前写方向：同一三元组最后留下的是它参与的对里
    # 相容性最大的那一个。
    ascending = np.argsort(compat, kind='stable')
    best[j_idx[ascending]] = i_idx[ascending]
    best[i_idx[ascending]] = j_idx[ascending]
    np.maximum.at(best_c, i_idx, compat)
    np.maximum.at(best_c, j_idx, compat)
    return best, best_c


def package_scores(scores, best, best_c, k, room, tau):
    """链打包：按得分从高到低取三元组，取到一条时，如果它有一个相容性超过 tau 的伙伴原本
    进不了前 k 名，就把伙伴一起带上（占一个名额），最多带 room 条。
    返回 (新的完整顺序：前 k 条是打包后的结果，其余按原顺序跟在后面；带上的 (三元组, 伙伴) 列表)。"""
    order = np.argsort(-scores, kind='stable')
    rank = np.empty(len(scores), dtype=np.int64)
    rank[order] = np.arange(len(scores))
    chosen, brought = [], []
    taken = np.zeros(len(scores), bool)
    for x in order[:k]:
        if len(chosen) >= k:
            break
        chosen.append(x)
        taken[x] = True
        if room and best_c[x] > tau:
            y = best[x]
            if not taken[y] and rank[y] >= k:
                chosen.append(y)
                taken[y] = True
                brought.append((x, y))
                room -= 1
    return np.concatenate([np.asarray(chosen, dtype=np.int64), order[~taken[order]]]), brought


def rerank(question, support, gate_value, anchors, lam,
           use_predecessor_score=True, use_indicator=True, bidirectional=False,
           sibling=None, pairs=None, package=None, sibling_lam=None):
    """返回 (新顺序的下标数组, 新得分)。不做链打包且 λ 为 0 时与基础排序完全一致。
    anchors 为 None 时不限前驱范围（全部候选都可以做前驱）。
    use_predecessor_score=False：支持度不乘伙伴的基础得分（候选自己的得分已经以加项出现）；
    use_indicator=False：紧邻主题实体的候选也加支持度；
    bidirectional=True：双向支持。除了「候选因为有前驱而获得支持」，还有相反的方向：
      前驱因为它有后继而获得支持（第一跳漏掉时，第二跳把第一跳带上来），两个方向取大。
      此时 use_indicator=True 只限制后继方向，前驱方向对所有候选生效。
    sibling 与 pairs 给出并列支持的形式（要与双向支持一起用，指示函数只作用于链支持），
    pairs 为 enumerate_pairs 的输出：
      'F'：得分加上 λ（链长风险 × 双向支持 + 并列支持）；
      'G'：得分加上 λ（链长风险 × 双向支持 + (1 − 链长风险) × 并列支持）；
      'H'：只用并列支持，得分加上 λ × 并列支持；
      'R'：两种支持各用各的权重，得分加上 λ × 链长风险 × 双向支持 + sibling_lam × 并列支持。
    package=(tau, budget, k)：链打包。按新得分取前 k 条时，相容性超过 tau 的伙伴原本进不了
      前 k 名就一起带上，带上的条数不超过 budget × k × 链长风险。带上的伙伴得分改成与带它
      的那条相同，使按得分排序也得到同样的前 k 名。
    一跳题的链长风险小、并列支持主导（多个答案是从主题实体出发、关系相同的并列三元组）；
    两跳题的链长风险大、链支持主导。"""
    scores = question['scores']
    i_idx, j_idx, compat, anchor_rank = support
    successor = np.zeros(len(scores))
    backward = np.zeros(len(scores))
    if len(i_idx):
        mask = np.ones(len(anchor_rank), bool) if anchors is None else anchor_rank < anchors
        weight = scores[i_idx[mask]] if use_predecessor_score else np.ones(int(mask.sum()))
        np.maximum.at(successor, j_idx[mask], weight * compat[mask])
        if bidirectional:
            partner = scores[j_idx[mask]] if use_predecessor_score else np.ones(int(mask.sum()))
            np.maximum.at(backward, i_idx[mask], partner * compat[mask])
    far = ~question['touches_topic']
    if bidirectional:
        boost = np.maximum(successor * far, backward) if use_indicator \
            else np.maximum(successor, backward)
        apply = np.ones(len(scores), bool)
    else:
        boost = successor
        apply = far if use_indicator else np.ones(len(scores), bool)
    chain = gate_value * boost * apply
    if sibling is None:
        new_scores = scores + lam * chain
    else:
        assert bidirectional and pairs is not None, '并列支持只与双向支持一起用'
        parallel = sibling_support(question, pairs, anchors, use_predecessor_score)
        if sibling == 'R':
            assert sibling_lam is not None, '形式 R 要单独给出并列支持的权重'
            new_scores = scores + lam * chain + sibling_lam * parallel
        elif sibling == 'H':
            new_scores = scores + lam * parallel
        elif sibling == 'F':
            new_scores = scores + lam * (chain + parallel)
        else:
            new_scores = scores + lam * (chain + (1 - gate_value) * parallel)
    if package is None:
        return np.argsort(-new_scores, kind='stable'), new_scores
    # 链打包：伙伴名额按链长风险给。带上的伙伴得分改成与带它的那条相同。
    tau, budget, k = package
    best, best_c = best_partners((i_idx, j_idx), compat, len(scores))
    room = int(round(budget * k * gate_value))
    order, brought = package_scores(new_scores, best, best_c, k, room, tau)
    new_scores = new_scores.copy()
    for x, y in brought:
        new_scores[y] = new_scores[x]
    return order, new_scores


def metrics_at(question, order, k):
    """前 k 条的五项：证据链是否完整（0/1，全部关键三元组都在前 k 条里）、关键三元组召回率、
    答案实体召回率、答案证据是否齐备（0/1，每个可达答案都有一条完整路径）、齐备的答案占比。
    关键三元组与答案实体都按官方口径（名字去重）。"""
    top = order[:k]
    names = {question['names'][i] for i in top}
    entities = set(question['h_id'][top]) | set(question['t_id'][top])
    answers = question['answer_ids']
    served, served_fraction, _ = answer_served(question, top)
    return (float(len(question['targets'] - names) == 0),
            len(question['targets'] & names) / len(question['targets']),
            float(np.mean([a in entities for a in answers])) if answers else np.nan,
            served, served_fraction)


# 路径最多走几跳（WebQSP 与 CWQ 的最短路径不超过两跳，这里留出余量）。
MAX_PATH_HOPS = 4


def _walk(h, t, size, allowed, start, hops):
    """只经过 allowed 里的三元组，从实体集合 start 出发沿边方向（从首实体到尾实体）
    最多走 hops 跳，返回按跳数的可达实体集合（下标 0 是起点）。"""
    reached, current = [start], start.copy()
    for _ in range(hops):
        nxt = current.copy()
        nxt[t[allowed & current[h]]] = True
        reached.append(nxt)
        current = nxt
    return reached


def _answer_reach(question):
    """问题里可达的答案实体与走路的设置，按问题缓存。可达：候选子图里从某个主题实体
    出发，只沿边方向或只逆着边方向，在最短路径长度以内走得到。"""
    if '_reach' not in question:
        h, t = question['h_id'], question['t_id']
        size = max(int(h.max()), int(t.max())) + 1
        topics = np.zeros(size, bool)
        topics[question['q_entity_id_list']] = True
        hops = min(int(question['max_path_length'] or 0), MAX_PATH_HOPS)
        allowed = np.ones(len(h), bool)
        forward, backward = (_walk(h, t, size, allowed, topics, hops),
                             _walk(t, h, size, allowed, topics, hops))
        question['_reach'] = (size, topics, hops, [
            a for a in question['answer_ids'] if forward[hops][a] or backward[hops][a]])
    return question['_reach']


def answer_served(question, top):
    """检索结果 top 里，每个可达答案实体是否都有一条从主题实体出发的完整路径。
    路径口径与关键三元组的标注一致：只沿边方向，或只逆着边方向，长度不超过最短路径长度。
    返回 (是否全部齐备, 齐备的答案占比, 可达答案数)；没有可达答案时前两项为 nan。"""
    size, topics, hops, answers = _answer_reach(question)
    if not answers:
        return np.nan, np.nan, 0
    allowed = np.zeros(len(question['h_id']), bool)
    allowed[top] = True
    h, t = question['h_id'], question['t_id']
    forward, backward = (_walk(h, t, size, allowed, topics, hops),
                         _walk(t, h, size, allowed, topics, hops))
    served = sum(forward[hops][a] or backward[hops][a] for a in answers)
    return float(served == len(answers)), served / len(answers), len(answers)
