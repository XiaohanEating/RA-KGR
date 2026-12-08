"""推理路径的针对性检查：整道题准备一次（start）与每块完整调用给出相同的相容性；
余弦相容性与按定义直接计算的一致；没有相邻对时返回四个数组；相邻对的枚举范围与
前驱范围一致；固定随机子集的下标映射。纯 CPU。"""
import os
import sys

import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'src'))

from rakgr.analysis.chain_diagnostics import FORMS, apply_form, supports  # noqa: E402
from rakgr.chain.data import QuestionSubset, subset  # noqa: E402
from rakgr.chain.evaluate import CosineScorer, pairs_range  # noqa: E402
from rakgr.chain.model import ChainScorer  # noqa: E402
from rakgr.chain.pairs import Adjacency  # noqa: E402
from rakgr.chain.rerank import (  # noqa: E402
    answer_served, best_partners, compat_from_pairs, enumerate_pairs, package_scores, rerank,
    sibling_support)


class Plain:
    """不带 start 的包装：每块完整调用一次模型。"""

    def __init__(self, model):
        self.model = model

    def __call__(self, features, i_idx, j_idx, dir_idx):
        return self.model(features, i_idx, j_idx, dir_idx)


def make_question(rng, n=60):
    h, t = rng.integers(0, 25, n), rng.integers(0, 25, n)
    return {'scores': rng.random(n), 'adjacency': Adjacency(h, t),
            'features': torch.randn(n, 32),
            'relation_embs': rng.normal(size=(n, 8)).astype(np.float32),
            'touches_topic': rng.random(n) < 0.2}


def test_prepared_path_matches_plain_path():
    rng = np.random.default_rng(0)
    question = make_question(rng)
    model = ChainScorer(32, hidden=16, joint=8).eval()
    pairs = enumerate_pairs(question, 40, 'all')
    assert len(pairs[0]) > 10
    fast = compat_from_pairs(question, model, pairs, chunk=7)
    slow = compat_from_pairs(question, Plain(model), pairs, chunk=7)
    assert np.array_equal(fast[0], slow[0]) and np.array_equal(fast[1], slow[1])
    assert np.allclose(fast[2], slow[2], atol=1e-6), np.abs(fast[2] - slow[2]).max()
    assert np.array_equal(fast[3], pairs[4])
    print(f'通过：相容性模型两种路径在 {len(pairs[0])} 对上一致')


def test_cosine_matches_definition():
    rng = np.random.default_rng(1)
    question = make_question(rng)
    pairs = enumerate_pairs(question, 40, 'all')
    value = compat_from_pairs(question, CosineScorer(), pairs, chunk=9)[2]
    rel = question['relation_embs']
    rel = rel / (np.linalg.norm(rel, axis=1, keepdims=True) + 1e-9)
    expected = np.clip(((rel[pairs[0]] * rel[pairs[1]]).sum(1) + 1) / 2, 1e-6, 1 - 1e-6)
    assert np.allclose(value, expected, atol=1e-5), np.abs(value - expected).max()
    print('通过：余弦相容性与定义一致')


def test_no_pairs():
    rng = np.random.default_rng(2)
    question = make_question(rng, n=1)
    support = compat_from_pairs(question, ChainScorer(32, hidden=16, joint=8), enumerate_pairs(question, 5, 'all'))
    assert len(support) == 4 and len(support[0]) == len(support[1]) == len(support[2]) == 0
    print('通过：没有相邻对时返回四个数组')


def test_unlimited_range():
    """前驱范围不限（None）：枚举的相邻对与「范围不小于候选数」完全相同，并且不少于
    范围 300 的；重排序结果也与「范围不小于候选数」的一致；范围为 0 时与基础排序一致。"""
    rng = np.random.default_rng(3)
    question = make_question(rng)
    full = enumerate_pairs(question, None, 'all')
    capped = enumerate_pairs(question, 10 ** 6, 'all')
    assert all(np.array_equal(a, b) for a, b in zip(full, capped))
    assert len(full[0]) >= len(enumerate_pairs(question, 300, 'all')[0])
    support = (full[0], full[1], rng.random(len(full[0])), full[4])
    order_none, score_none = rerank(question, support, 0.7, None, 0.5, True, False, True)
    order_big, score_big = rerank(question, support, 0.7, 10 ** 6, 0.5, True, False, True)
    assert np.array_equal(order_none, order_big) and np.array_equal(score_none, score_big)
    order_zero, _ = rerank(question, support, 0.7, 0, 0.5, True, False, True)
    assert np.array_equal(order_zero, np.argsort(-question['scores'], kind='stable'))
    print(f'通过：前驱范围不限与范围不小于候选数在 {len(full[0])} 对上一致')


def reference_reachable(h, t, topics, answers, allowed, hops):
    """按路径枚举的参考实现：每条被允许的三元组给出一条沿边方向的边和一条逆着边方向的边，
    答案在某个方向上从主题实体走不超过 hops 跳能到，就算走得到。返回走得到的答案集合。"""
    import networkx as nx

    found = set()
    for edge_h, edge_t in ((h, t), (t, h)):
        graph = nx.DiGraph()
        graph.add_nodes_from(range(int(max(h.max(), t.max())) + 1))
        for i in allowed:
            graph.add_edge(int(edge_h[i]), int(edge_t[i]))
        for a in answers:
            if any(nx.has_path(graph, s, a) and nx.shortest_path_length(graph, s, a) <= hops
                   for s in topics):
                found.add(a)
    return found


def test_answer_served_matches_paths():
    """答案证据齐备与 networkx 的路径枚举一致：随机图、随机检索结果、不同跳数上限，
    可达答案集合与「每个可达答案都齐备」的判定逐项相同。"""
    rng = np.random.default_rng(5)
    for trial in range(40):
        n_entities, n_triples = 12, 30
        h, t = rng.integers(0, n_entities, n_triples), rng.integers(0, n_entities, n_triples)
        topics = [0, 1]
        answers = [int(a) for a in rng.choice(np.arange(n_entities), 5, replace=False)]
        hops = int(rng.integers(1, 4))
        question = {'h_id': h, 't_id': t, 'q_entity_id_list': topics, 'answer_ids': answers,
                    'max_path_length': hops}
        top = rng.choice(n_triples, int(rng.integers(0, 20)), replace=False)
        complete, fraction, count = answer_served(question, top)
        reachable = reference_reachable(h, t, topics, answers, range(n_triples), hops)
        served = reference_reachable(h, t, topics, answers, set(int(i) for i in top), hops)
        assert count == len(reachable), trial
        if not reachable:
            assert np.isnan(complete) and np.isnan(fraction), trial
            continue
        assert complete == float(reachable <= served), trial
        assert abs(fraction - len(reachable & served) / len(reachable)) < 1e-12, trial
    print('通过：答案证据齐备与路径枚举一致')


def sibling_question():
    """实体 0 是主题实体。三元组 0 至 3 都从 0 出发、关系相同（并列）；三元组 4、8、9 都指向 0、
    关系相同（并列）；三元组 5、6 关系不同；三元组 7 不挨着主题实体。"""
    h = np.array([0, 0, 0, 0, 6, 7, 0, 6, 8, 9])
    t = np.array([1, 2, 3, 4, 0, 0, 5, 8, 0, 0])
    r = np.array([0, 0, 0, 0, 0, 1, 1, 0, 0, 0])
    scores = np.array([.9, .2, .1, .05, .3, .8, .7, .6, .1, .5])
    topic = np.zeros(10, bool)
    topic[0] = True
    return {'scores': scores, 'h_id': h, 't_id': t, 'r_id': r, 'topic': topic,
            'touches_topic': topic[h] | topic[t], 'adjacency': Adjacency(h, t),
            'features': torch.randn(10, 32), 'relation_embs': np.zeros((10, 8), dtype=np.float32),
            'max_path_length': 2}


def test_sibling_support():
    """并列支持：同一个主题实体、同一个关系、方向一致的一组三元组互传基础得分（取最大）；
    关系不同、不挨着主题实体、一进一出的都不算；前驱范围只留下得分最高的一条时，
    只有它的并列伙伴得到支持。"""
    question = sibling_question()
    pairs = enumerate_pairs(question, None, 'all')
    support = sibling_support(question, pairs, None)
    expected = np.array([.2, .9, .9, .9, .5, 0, 0, 0, .5, .3])
    assert np.allclose(support, expected), support
    flat = sibling_support(question, pairs, None, use_predecessor_score=False)
    assert np.array_equal(flat, (expected > 0).astype(float)), flat
    narrow = sibling_support(question, pairs, 1)
    # 只有得分最高的三元组 0 在前驱范围内：它的三个并列伙伴得到 0.9，其余都得不到。
    assert np.allclose(narrow, [0, .9, .9, .9, 0, 0, 0, 0, 0, 0]), narrow
    print('通过：并列支持的定义')


def test_sibling_forms():
    """并列支持的三种形式：只用并列支持等于基础得分加 λ 乘并列支持；相容性为零时形式 F 与之相同，
    形式 G 再乘 (1 − 链长风险)；λ 为 0 时与基础排序一致。"""
    question = sibling_question()
    pairs = enumerate_pairs(question, None, 'all')
    i_idx, j_idx, _, _, rank = pairs
    zero = (i_idx, j_idx, np.zeros(len(i_idx)), rank)
    parallel = sibling_support(question, pairs, None)
    lam, g = 2., 0.25
    order_h, score_h = rerank(question, zero, g, None, lam, True, False, True, 'H', pairs)
    assert np.allclose(score_h, question['scores'] + lam * parallel)
    order_f, score_f = rerank(question, zero, g, None, lam, True, False, True, 'F', pairs)
    assert np.array_equal(order_f, order_h) and np.array_equal(score_f, score_h)
    _, score_g = rerank(question, zero, g, None, lam, True, False, True, 'G', pairs)
    assert np.allclose(score_g, question['scores'] + lam * (1 - g) * parallel)
    order_zero, _ = rerank(question, zero, g, None, 0., True, False, True, 'F', pairs)
    assert np.array_equal(order_zero, np.argsort(-question['scores'], kind='stable'))
    print('通过：并列支持的三种形式')


def test_composed_form():
    """形式 R（两种支持各用各的权重）：等于两项各自加权后相加；并列支持的权重为 0 时等于双向支持取大，
    链支持的权重为 0 时等于只用并列支持（权重取并列支持的权重）。"""
    question = sibling_question()
    pairs = enumerate_pairs(question, None, 'all')
    i_idx, j_idx, _, _, rank = pairs
    support = (i_idx, j_idx, np.random.default_rng(11).random(len(i_idx)), rank)
    parallel = sibling_support(question, pairs, None)
    lam, sibling_lam, g = 2., 0.125, 0.25
    _, score_c = rerank(question, support, g, None, lam, True, False, True)
    _, score_r = rerank(question, support, g, None, lam, True, False, True, 'R', pairs, None, sibling_lam)
    assert np.allclose(score_r, score_c + sibling_lam * parallel)
    _, score_r_chain = rerank(question, support, g, None, lam, True, False, True, 'R', pairs, None, 0.)
    assert np.allclose(score_r_chain, score_c)
    _, score_h = rerank(question, support, g, None, sibling_lam, True, False, True, 'H', pairs)
    _, score_r_sib = rerank(question, support, g, None, 0., True, False, True, 'R', pairs, None, sibling_lam)
    assert np.allclose(score_r_sib, score_h)
    # 验证集比较里的写法（链支持按形式 C 取、并列支持单独取、再打包）与 rerank 的形式 R 逐题一致。
    for anchors in (None, 100):
        scores = question['scores']
        successor, predecessor = supports(scores, pairs, support[2], anchors)
        chain = apply_form(scores, question['touches_topic'], successor, predecessor, FORMS[2], 1., g) - scores
        best, best_c = best_partners(pairs, support[2], len(scores))
        order, _ = package_scores(scores + lam * chain + sibling_lam * sibling_support(question, pairs, anchors),
                                  best, best_c, 30, int(round(0.2 * 30 * g)), 0.5)
        expected, _ = rerank(question, support, g, anchors, lam, True, False, True, 'R', pairs, (0.5, 0.2, 30),
                             sibling_lam)
        assert np.array_equal(order, expected)
    print('通过：链支持与并列支持各用各的权重')


def test_package():
    """链打包：前 k 名里的一条三元组有一个相容性超过阈值的伙伴排在 k 名之外，就把伙伴带上；
    名额用完为止；名额按链长风险给（链长风险为零时不带）；带上的伙伴得分与带它的那条相同；
    没有相容性超过阈值的伙伴时与不打包完全一致。"""
    rng = np.random.default_rng(9)
    question = make_question(rng, n=300)
    pairs = enumerate_pairs(question, None, 'all')
    i_idx, j_idx, _, _, rank = pairs
    compat = rng.random(len(i_idx)) * 0.2          # 都低于阈值
    support = (i_idx, j_idx, compat, rank)
    lam = 0.
    plain_order, plain_scores = rerank(question, support, 0.9, None, lam, True, False, True)
    packed_order, packed_scores = rerank(
        question, support, 0.9, None, lam, True, False, True, None, pairs, (0.5, 0.2, 100))
    assert np.array_equal(plain_order, packed_order) and np.array_equal(plain_scores, packed_scores)
    # 造一对高相容性的伙伴：让排在第 150 名的三元组成为第 0 名三元组的最佳伙伴。
    scores = question['scores']
    base = np.argsort(-scores, kind='stable')
    top, low = int(base[0]), int(base[150])
    where = np.flatnonzero(((i_idx == low) & (j_idx == top)) | ((i_idx == top) & (j_idx == low)))
    assert len(where) > 0, '这两条三元组不相邻，换一对再试'
    compat = compat.copy()
    compat[where[0]] = 0.95
    support = (i_idx, j_idx, compat, rank)
    packed_order, packed_scores = rerank(
        question, support, 1., None, lam, True, False, True, None, pairs, (0.5, 0.2, 100))
    top_set = set(packed_order[:100].tolist())
    assert low in top_set and top in top_set
    assert packed_scores[low] == packed_scores[top]
    assert len(set(packed_order.tolist())) == len(scores)
    zero = rerank(question, support, 0., None, lam, True, False, True, None, pairs, (0.5, 0.2, 100))[0]
    assert np.array_equal(zero, plain_order)
    print('通过：链打包')


def test_pairs_range():
    """相邻对的枚举范围：有方法不限前驱范围时枚举到底；都不限时取各方法里最宽的前驱范围；
    基础排序不用相邻对，不参与；主方法带链打包时枚举到底（与验证集上的计算一致）。"""
    specs = {'base': {'model': None}, 'rakgr': {'model': 'scorer', 'anchors': 100},
             'table': {'model': 'table', 'anchors': 300, 'scope': 'all'}}
    assert pairs_range(specs) == 300
    specs['rakgr']['anchors'] = None
    assert pairs_range(specs) is None
    specs['rakgr']['anchors'] = 100
    specs['table']['anchors'] = 100
    assert pairs_range(specs) == 100
    specs['table']['package'] = (0.5, 0.2, 100)
    assert pairs_range(specs) == 100
    specs['rakgr']['package'] = (0.5, 0.2, 100)
    assert pairs_range(specs) is None
    print('通过：相邻对的枚举范围')


def make_topic_question(rng, n=300):
    """带主题实体与关系编号的随机问题：25 个实体、300 条三元组，实体 0 至 4 是主题实体。"""
    h, t = rng.integers(0, 25, n), rng.integers(0, 25, n)
    topic = np.zeros(25, bool)
    topic[:5] = True
    return {'scores': rng.random(n), 'adjacency': Adjacency(h, t), 'features': torch.randn(n, 32),
            'relation_embs': rng.normal(size=(n, 8)).astype(np.float32),
            'touches_topic': topic[h] | topic[t], 'h_id': h, 't_id': t,
            'r_id': rng.integers(0, 5, n), 'topic': topic}


def test_restricted_enumeration():
    """前驱范围 100 时，只枚举范围内的相邻对与枚举全部相邻对，对不做链打包的形式给出相同的排序：
    每个方法的支持度与并列支持只取前驱范围内的相邻对。两种前驱限定（全部候选、紧邻主题实体）、
    乘与不乘伙伴得分、只用并列支持都核对。"""
    rng = np.random.default_rng(12)
    question = make_topic_question(rng)
    gate_value, lam = 0.3, 2.

    def support_of(pairs):
        i_idx, j_idx, _, _, rank = pairs
        # 相容性是两条三元组下标的固定函数，两种枚举下同一对的取值相同。
        return (i_idx, j_idx, ((i_idx * 31 + j_idx) % 97) / 97, rank)

    for scope in ('all', 'topic'):
        full, part = (enumerate_pairs(question, anchors, scope) for anchors in (None, 100))
        assert len(part[0]) < len(full[0])
        for sibling in (None, 'G', 'H', 'F'):
            for partner in (True, False):
                a = rerank(question, support_of(full), gate_value, 100, lam, partner, True, True, sibling, full)
                b = rerank(question, support_of(part), gate_value, 100, lam, partner, True, True, sibling, part)
                assert np.array_equal(a[0], b[0]) and np.allclose(a[1], b[1]), (scope, sibling, partner)
    print('通过：前驱范围 100 下只枚举范围内的相邻对')


def test_question_subset():
    """固定随机子集：下标有序、不重复、数量不超过上限，取题与正例都映射回原集合，种子固定可复现；
    数量为 0 时原样返回。"""
    class Fake:
        base = 'base'

        def __len__(self):
            return 50

        def positives(self, index):
            return {index}

        def get(self, index):
            return {'index': index}

    provider = Fake()
    part, again = QuestionSubset(provider, 20, seed=0), QuestionSubset(provider, 20, seed=0)
    assert len(part) == 20 and np.array_equal(part.indices, again.indices)
    assert np.array_equal(part.indices, np.unique(part.indices)) and part.indices.max() < 50
    for i in range(len(part)):
        assert part.get(i) == {'index': int(part.indices[i])}
        assert part.positives(i) == {int(part.indices[i])}
    assert part.base == 'base' and len(QuestionSubset(provider, 80)) == 50
    assert subset(provider, 0) is provider
    print('通过：固定随机子集')


if __name__ == '__main__':
    test_prepared_path_matches_plain_path()
    test_cosine_matches_definition()
    test_no_pairs()
    test_unlimited_range()
    test_answer_served_matches_paths()
    test_sibling_support()
    test_sibling_forms()
    test_composed_form()
    test_package()
    test_pairs_range()
    test_restricted_enumeration()
    test_question_subset()
    print('全部通过')
