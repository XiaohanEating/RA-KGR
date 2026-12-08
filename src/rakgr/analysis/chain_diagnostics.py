"""验证集上重排序机制的诊断，回答五个问题：

① 前驱范围 100 与 300 的结果为何相同：排在第 100 到 300 名的前驱有没有改变过任何一条
   候选的支持度，有没有改变过前 100 名的成员。
② 这种重排序形式的理想上限：相容性取理想值（最短路径上相邻的两跳为 1，其余为 0）时，
   权重、前驱范围、链长风险在验证集上最高能到多少。
③ 相容性模型学到了多少：同一个前驱之下，真实后继的相容性排第几；正例对与负例对的判别能力。
④ 基础排序没做完整的题，缺的关键三元组属于哪种情形：前驱在前 100 名之内且需要的权重
   不超过 4；前驱在前 100 名之内但需要的权重超过 4；前驱不在前 100 名之内。
⑤ 同一个模型换推理规则能到多少：稠密（每条后继取 sigmoid）与分段 softmax（每个前驱
   分段内后继与空选项一起做 softmax，分段的概率之和不超过 1；封顶时每段只保留基础得分
   最高的 40 条后继，与训练时的样本构造一致）与稀疏（每段只保留 logit 最高的前几条）。

⑥ 重排序形式的理想上限比较（--forms）：现行形式只给远离主题实体的后继加支持度；去掉指示函数；
   双向支持（前驱因为它有基础得分高的后继而获得支持）取大、相加、以及只对远离主题实体的
   候选加后继方向支持度的变体。每种形式分别用理想相容性与训练好的模型，回答「上限有多高、
   模型拿到了多少」。

只用验证集。在 SubgraphRAG-main/retrieve 目录下运行（经 scripts/heavy.sh）：
    python -m rakgr.analysis.chain_diagnostics -d webqsp --checkpoint webqsp_Dec01-16-34-40/cpt.pth \\
        --model results/phase3/webqsp --out results/phase3/diagnostics
结果写入 <out>/<数据集>/。加 --forms 时只做第六项（重排序形式的比较）。
--forms 另有两个口径：--sample N 在验证集的固定随机子集（N 题，种子 0）上做，大数据集用；
--select-only --anchors A --from <已有结果的目录> 不重新计算，从已有的验证集结果里按同一规则选出
前驱范围等于 A 的配置（预算变体），纯 CPU。
"""
import argparse
import json
import os
import pickle
import time

import numpy as np
import pandas as pd
import torch

from rakgr.analysis.results import hop_group
from rakgr.chain.data import QuestionProvider, subset
from rakgr.chain.evaluate import CosineScorer, TableScorer
from rakgr.chain.model import ChainLengthGate, ChainScorer
from rakgr.chain.pairs import direction_index
from rakgr.chain.rerank import (
    answer_served, best_partners, compat_from_pairs, enumerate_pairs, metrics_at, package_scores,
    pair_logits, rerank, sibling_support)
from rakgr.resources import enter

K = 100
GRID_LAM = (0.125, 0.25, 0.5, 1., 2., 4.)
# 诊断用的权重网格：向两端各延两个二分级。
LAMS = (0.03125, 0.0625) + GRID_LAM + (8., 16.)
# 前驱范围的三个水平：基础得分前 100、前 300 的候选可以做前驱，None 表示全部候选。
ANCHORS = (100, 300, None)
ALL = '全部'
HOPS = ('1', '2', '3+')
TRAIN_CAP = 40
SPARSE_TOPS = (1, 3, 5)
FORMS = ('A 现行：只给远离主题实体的后继加支持度', 'B 去掉指示函数', 'C 双向支持取大',
         'D 双向取大，后继方向仍只加远离主题实体的候选', 'E 双向支持相加',
         'F 链长风险 × 双向支持 + 并列支持', 'G 链长风险 × 双向支持 + (1 − 链长风险) × 并列支持',
         'H 只有并列支持', 'P 双向支持取大 + 链打包',
         'Q 形式 G + 链打包', 'R 链支持与并列支持各用各的权重 + 链打包')
SIBLING_FORMS = (FORMS[5], FORMS[6], FORMS[7], FORMS[9], FORMS[10])
# 链打包：相容性超过 tau 的伙伴可以带上，带上的条数不超过 budget × K × 链长风险。
# 字典的值是打包之前的形式（None 表示双向支持取大）。
PACKAGE_FORMS = {FORMS[8]: None, FORMS[9]: 'G', FORMS[10]: 'R'}
PACKAGE_TAU, PACKAGE_BUDGET = 0.5, 0.2
# 主方法可以取的重排序形式（并列支持的形式只与双向支持一起用）。形式 R 不进这里，
# 它单独比较（--compose）。
MAIN_FORMS = (FORMS[2], FORMS[5], FORMS[6], FORMS[8], FORMS[9])
FORM_CODE = {FORMS[0]: 'A', FORMS[2]: 'C', FORMS[5]: 'F', FORMS[6]: 'G', FORMS[7]: 'H',
             FORMS[8]: 'P', FORMS[9]: 'Q', FORMS[10]: 'R'}
# 形式 R 的比较范围：乘伙伴得分；前驱范围取 100 与不限；链支持的权重用原定网格，
# 并列支持的权重向下延伸两个二分级（只用并列支持时最好的权重在 0.125 附近）。
COMPOSE_ANCHORS = (100, None)
CHAIN_LAMS = GRID_LAM
SIBLING_LAMS = (0.03125, 0.0625, 0.125, 0.25, 0.5, 1.)
EMPTY = (np.zeros(0, dtype=np.int64),) * 4
META = ('问题', '跳数组', '链长风险', '相邻对', '正例对')


def complete(question, support, anchors, lam, gate_value):
    """K=100 下证据链是否完整（0 或 1）。"""
    order, _ = rerank(question, support, gate_value, anchors, lam)
    return int(metrics_at(question, order, K)[0])


def inference_rules(i_idx, j_idx, d1, scores, logit, null):
    """同一组相邻对在各条推理规则下的相容性（与相邻对等长的数组）。"""
    key = i_idx.astype(np.int64) * 4 + direction_index(d1, d1)
    sigmoid = 1 / (1 + np.exp(-logit))
    rules = {'稠密': sigmoid}
    for name, keep in (('分段 softmax', None), (f'分段 softmax·封顶{TRAIN_CAP}', TRAIN_CAP)):
        value = np.zeros_like(sigmoid)
        for segment in np.unique(key):
            index = np.flatnonzero(key == segment)
            if keep is not None and len(index) > keep:
                index = index[np.argsort(-scores[j_idx[index]], kind='stable')[:keep]]
            weight = np.exp(np.concatenate([logit[index], [null]])
                            - max(logit[index].max(), null))
            value[index] = weight[:-1] / weight.sum()
        rules[name] = value
    for top in SPARSE_TOPS:
        value = np.zeros_like(sigmoid)
        for segment in np.unique(key):
            index = np.flatnonzero(key == segment)
            best = index[np.argsort(-logit[index], kind='stable')[:top]]
            value[best] = sigmoid[best]
        rules[f'稀疏·每段前{top}'] = value
    return rules


def segment_ranks(i_idx, d1, compat, is_positive, in_range):
    """每个前驱分段（前驱下标与行进方向）里，真实后继的名次与分段的规模。
    只统计有真实后继的分段。返回 [(分段规模, 最好正例的名次)]。"""
    key = (i_idx.astype(np.int64) * 4 + direction_index(d1, d1))[in_range]
    compat, is_positive = compat[in_range], is_positive[in_range]
    result = []
    for segment in np.unique(key):
        index = np.flatnonzero(key == segment)
        positive = compat[index][is_positive[index]]
        if len(positive):
            result.append((len(index), int(1 + (compat[index] > positive.max()).sum())))
    return result


def missing_cases(question, pairs, positives_missing, threshold, base_order):
    """基础排序没做完整的题里，每个缺失的关键三元组属于哪种情形。"""
    i_idx, j_idx, _, _, rank = pairs
    scores = question['scores']
    rows = []
    for target in positives_missing:
        for j in np.flatnonzero(np.array([name == target for name in question['names']])):
            predecessors = i_idx[(j_idx == j) & (rank < 100)]
            if len(predecessors) == 0:
                kind, needed = '前驱不在前 100 名', np.nan
            else:
                needed = max(threshold - scores[j], 0.) / scores[predecessors].max()
                kind = '需要的权重不超过 4' if needed <= 4. else '需要的权重超过 4'
            rows.append({'问题': question['id'], '跳数组': hop_group(question['max_path_length']),
                         '缺失三元组': target, '候选名次': int(np.flatnonzero(base_order == j)[0]),
                         '需要的权重': needed, '情形': kind})
    return rows


def supports(scores, pairs, compat, anchors, partner_score=True):
    """两个方向的支持度（权重与链长风险都取 1）。后继方向：候选因为有一个前驱而获得
    支持；前驱方向：候选因为有一个后继而获得支持。partner_score=False 时不乘伙伴的
    基础得分（候选自己的得分已经以加项的形式出现）。"""
    i_idx, j_idx, rank = pairs[0], pairs[1], pairs[4]
    successor = np.zeros(len(scores))
    predecessor = np.zeros(len(scores))
    mask = np.ones(len(rank), bool) if anchors is None else rank < anchors
    if mask.any():
        if partner_score:
            np.maximum.at(successor, j_idx[mask], scores[i_idx[mask]] * compat[mask])
            np.maximum.at(predecessor, i_idx[mask], scores[j_idx[mask]] * compat[mask])
        else:
            np.maximum.at(successor, j_idx[mask], compat[mask])
            np.maximum.at(predecessor, i_idx[mask], compat[mask])
    return successor, predecessor


def apply_form(scores, touches, successor, predecessor, form, lam, gate_value, sibling=None,
               sibling_lam=None):
    """给定两个方向的支持度与链长风险，按形式给出新得分。sibling 是并列支持数组，
    形式 F、G、Q、R 要用（形式 R 另给并列支持的权重 sibling_lam）；
    形式 P、Q、R 的新得分与 C、G、R 的不打包得分相同，链打包在之后另行施加。"""
    far = ~touches
    if form == FORMS[10]:
        return scores + lam * gate_value * np.maximum(successor, predecessor) + sibling_lam * sibling
    if form == FORMS[5]:
        return scores + lam * (gate_value * np.maximum(successor, predecessor) + sibling)
    if form in (FORMS[6], FORMS[9]):
        return scores + lam * (gate_value * np.maximum(successor, predecessor)
                               + (1 - gate_value) * sibling)
    if form == FORMS[7]:
        return scores + lam * sibling
    if form == FORMS[0]:
        boost, apply = successor, far
    elif form == FORMS[1]:
        boost, apply = successor, np.ones(len(scores), bool)
    elif form == FORMS[2] or form == FORMS[8]:
        boost, apply = np.maximum(successor, predecessor), np.ones(len(scores), bool)
    elif form == FORMS[3]:
        boost, apply = np.maximum(successor * far, predecessor), np.ones(len(scores), bool)
    else:
        boost, apply = successor + predecessor, np.ones(len(scores), bool)
    return scores + lam * gate_value * boost * apply


def form_scores(scores, touches, pairs, compat, anchors, form, lam, gate_value, partner_score=True):
    successor, predecessor = supports(scores, pairs, compat, anchors, partner_score)
    return apply_form(scores, touches, successor, predecessor, form, lam, gate_value)


def ideal_compat(val, index, pairs):
    """相邻对里哪些是真实相邻对（两条三元组都在关键三元组里）。"""
    positives = val.positives(index)
    i_idx, j_idx, d1, d2, _ = pairs
    return np.fromiter(((int(a), int(b), int(c), int(e)) in positives
                        for a, b, c, e in zip(i_idx, d1, j_idx, d2)),
                       dtype=bool, count=len(i_idx))


WEIGHTS = ((True, '乘伙伴得分'), (False, '不乘伙伴得分'))


def config_flags(val, sources_of, study, lams, gate, scope, limit=0, log=None):
    """在验证集上逐题计算每种（来源, 支持度, 形式, 前驱范围, 权重）配置下的两个统计量：
    证据链是否完整、答案证据是否齐备。
    sources_of(题序号, 问题, 相邻对, 链长风险) 返回 {来源: (相容性数组, 该来源用的链长风险)}。
    study 是各来源比较的重排序形式：元组对所有来源生效；字典 {来源: 元组} 按来源给出，
    没列出的来源只比较双向支持取大。
    相邻对一次枚举到底（全部候选都可以做前驱），各前驱范围由支持度里的名次筛出。
    log 给出时每 50 题报告一次进度（已比较的题数与相邻对累计数）。
    返回 {配置: [(证据链完整标记, 答案证据齐备标记, 基础排序的证据链完整标记, 基础排序的
    答案证据齐备标记)]}、每题的跳数组、基础排序的两个标记。"""
    if isinstance(study, tuple):
        def forms_of(source, forms=study):
            return forms
    else:
        def forms_of(source):
            return study.get(source) or (FORMS[2],)
    flags, hops, base_flags = {}, [], []
    seen, pairs_total, started = 0, 0, time.time()
    with torch.no_grad():
        for i in range(len(val) if not limit else limit):
            q = val.get(i)
            if not q['targets']:
                continue
            scores = q['scores']
            g = float(gate(ChainLengthGate.features(
                q['q_emb'], scores, q['num_topic'], 300))[0])
            pairs = enumerate_pairs(q, None, scope)
            seen += 1
            pairs_total += len(pairs[0])
            if log is not None and seen % 50 == 0:
                log(f'已比较 {seen} 题，相邻对累计 {pairs_total}，用时 {time.time() - started:.0f} 秒')
            base_order = np.argsort(-scores, kind='stable')
            base = (int(len(q['targets'] - {q['names'][t] for t in base_order[:K]}) == 0),
                    answer_served(q, base_order[:K])[0])
            hops.append(hop_group(q['max_path_length']))
            base_flags.append(base)
            for source, (compat, gate_value) in sources_of(i, q, pairs, g).items():
                forms = forms_of(source)
                best = best_c = None
                if any(form in PACKAGE_FORMS for form in forms):
                    best, best_c = best_partners(pairs, compat, len(scores))
                for anchors in ANCHORS:
                    for partner, weight_name in WEIGHTS:
                        successor, predecessor = supports(scores, pairs, compat, anchors, partner)
                        # 并列支持只取决于相邻对、前驱范围与是否乘伙伴得分，与相容性来源无关。
                        sibling = (sibling_support(q, pairs, anchors, partner)
                                   if any(form in SIBLING_FORMS for form in forms) else None)
                        for form in forms:
                            for lam in lams:
                                new_scores = apply_form(scores, q['touches_topic'], successor,
                                                        predecessor, form, lam, gate_value, sibling)
                                if form in PACKAGE_FORMS:
                                    # 链打包：在形式 C（或 G）的新得分上按前 100 名打包。
                                    order, _ = package_scores(
                                        new_scores, best, best_c, K,
                                        int(round(PACKAGE_BUDGET * K * gate_value)), PACKAGE_TAU)
                                else:
                                    order = np.argsort(-new_scores, kind='stable')
                                metric = metrics_at(q, order, K)
                                flags.setdefault((source, weight_name, form, anchors, lam), []).append(
                                    (int(metric[0]), metric[3], base[0], base[1]))
    return flags, np.array(hops), np.array(base_flags, dtype=float)


def mark_summary(items, hops, base_flags):
    """一组逐题标记 [(证据链完整, 答案证据齐备, 基础排序的证据链完整, 基础排序的答案证据齐备)] 的汇总：
    证据链完整问题占比（全部与按跳数）、救回与破坏的题数、答案证据齐备问题占比及其救回与破坏。"""
    marks = np.array([x[0] for x in items])
    served = np.array([x[1] for x in items], dtype=float)
    return {'全部': marks.mean(),
            **{f'跳数{hop}': marks[hops == hop].mean() for hop in HOPS if (hops == hop).any()},
            '救回': int(((marks == 1) & (base_flags[:, 0] == 0)).sum()),
            '破坏': int(((marks == 0) & (base_flags[:, 0] == 1)).sum()),
            # 答案证据齐备：没有可达答案的问题不计（取均值时跳过空值）。
            PRIMARY: np.nanmean(served) if not np.isnan(served).all() else np.nan,
            '答案齐备救回': int(((served == 1) & (base_flags[:, 1] == 0)).sum()),
            '答案齐备破坏': int(((served == 0) & (base_flags[:, 1] == 1)).sum())}


def flags_frame(flags, hops, base_flags):
    """把 config_flags 的结果整理成表：每个配置一行。"""
    return pd.DataFrame([{'相容性来源': source, '支持度': weight_name, '形式': form,
                          '前驱范围': ALL if anchors is None else anchors, '权重': lam,
                          **mark_summary(items, hops, base_flags)}
                         for (source, weight_name, form, anchors, lam), items in flags.items()])


# 验证集上选择配置（与回合）的主统计量：答案证据齐备问题占比。
PRIMARY = '答案证据齐备'


def pick(frame):
    """表里主统计量（答案证据齐备问题占比）最高的一行；并列时取答案证据被破坏的题更少、
    权重更小、前驱范围更小的。"""
    order = {100: 0, 300: 1, ALL: 2}
    ranked = frame.assign(范围次序=frame['前驱范围'].map(order))
    return ranked.sort_values([PRIMARY, '答案齐备破坏', '权重', '范围次序'],
                              ascending=[False, True, True, True]).iloc[0]


def selection_stability(served, tiebreak, resamples=1000, seed=0, broken=None):
    """验证集上配置选择的稳定性。served 是逐题的答案证据齐备标记（配置 × 问题，没有可达答案的
    题为空值）。对验证集做有放回的重采样，每次按主统计量取最高的配置，并列时先取被破坏的题更少
    的（给出 broken：逐题的破坏标记，配置 × 问题），再取 tiebreak 更小的。返回各配置被选中的次数。"""
    rng = np.random.default_rng(seed)
    n = served.shape[1]
    count = np.zeros(len(served), dtype=int)
    for _ in range(resamples):
        index = rng.integers(0, n, n)
        sample = served[:, index]
        valid = ~np.isnan(sample)
        # 没有可达答案的题不进均值；某个配置在这次重采样的所有题上都是空值时占比记为 0。
        value = np.where(valid.any(axis=1), np.nansum(sample, axis=1) / np.maximum(valid.sum(axis=1), 1), 0.)
        best = value >= value.max() - 1e-9
        harmed = broken[:, index].sum(axis=1) if broken is not None else np.zeros(len(served))
        count[min(np.flatnonzero(best), key=lambda c: (harmed[c], tiebreak[c]))] += 1
    return count


def study_forms(val, scorer, gate, scope, limit=0, baselines=None, log=None):
    """重排序形式在验证集上的结果：相容性分别取理想值与训练好的模型，支持度分乘与不乘
    伙伴的基础得分，前驱范围取三个水平，权重取原定网格。
    训练出的模型与理想值比较「只给后继加支持度」与五种主方法形式（双向支持取大、
    加并列支持、加乘 (1 − 链长风险) 的并列支持、以及在双向支持取大与最后一种之上加链打包）；
    去掉链长风险的消融比较五种主方法形式；
    对照（查表、余弦、不训练）与只用并列支持的对照只比较双向支持取大（或只用并列支持）。
    返回 (全部配置的表, 各来源与形式的最好配置, 基础排序的逐题标记, 全部逐题标记)。"""
    def sources_of(index, q, pairs, g):
        sources = {'理想': (ideal_compat(val, index, pairs).astype(np.float64),
                            float(q['max_path_length'] >= 2))}
        if scorer is not None:
            compat = compat_from_pairs(q, scorer, pairs)[2].astype(np.float64)
            sources['模型·稠密'] = (compat, g)
            # 消融：去掉链长风险，所有题都按满权重加支持度，权重在验证集上单独选。
            sources['模型·稠密·无链长风险'] = (compat, 1.)
            # 对照：只用并列支持（不用相容性模型），不受链长风险调制。
            sources['并列支持'] = (np.zeros(len(pairs[0])), 1.)
        # 对照：查表、余弦、不训练，各自也在验证集上选配置。
        for name, model in (baselines or {}).items():
            sources[name] = (compat_from_pairs(q, model, pairs)[2].astype(np.float64), g)
        return sources

    flags, hops, base_flags = config_flags(
        val, sources_of, {'模型·稠密': (FORMS[0],) + MAIN_FORMS, '理想': (FORMS[0],) + MAIN_FORMS,
                          '模型·稠密·无链长风险': MAIN_FORMS, '并列支持': (FORMS[7],)},
        GRID_LAM, gate, scope, limit, log)
    frame = flags_frame(flags, hops, base_flags)
    keys = ['相容性来源', '支持度', '形式']
    best = frame.loc[frame.groupby(keys)[PRIMARY].idxmax()].reset_index(drop=True)
    best = best.sort_values(['形式', PRIMARY], ascending=[True, False]).reset_index(drop=True)
    return frame, best, base_flags, flags


def select_epoch(val, gate, scope, checkpoints, log, limit=0):
    """按主方法的五种重排序形式在验证集上比较各个回合的检查点，选出回合。
    比较范围：两种支持度、三个前驱范围、原定权重网格。
    checkpoints 为 [(回合, 状态字典)]。返回 (逐回合逐配置的表, 选出回合的序号)。"""
    frames = []
    device = val.get(0)['features'].device
    for epoch, state in checkpoints:
        scorer = ChainScorer(val.get(0)['features'].shape[1]).to(device)
        scorer.load_state_dict(state, strict=False)
        scorer.eval()

        def model_source(index, q, pairs, g):
            return {'模型·稠密': (compat_from_pairs(q, scorer, pairs)[2].astype(np.float64), g)}
        flags, hops, base_flags = config_flags(
            val, model_source, MAIN_FORMS, GRID_LAM, gate, scope, limit,
            lambda message: log(f'回合 {epoch}：{message}'))
        frame = flags_frame(flags, hops, base_flags)
        frame.insert(0, '回合', epoch)
        frames.append(frame)
        top = pick(frame)
        log(f'回合 {epoch}：验证集答案证据齐备问题占比最高 {top[PRIMARY]:.4f}（证据链完整 {top["全部"]:.4f}；'
            f'{"乘" if top["支持度"] == "乘伙伴得分" else "不乘"}伙伴得分，前驱范围 {top["前驱范围"]}，'
            f'权重 {top["权重"]:g}，答案齐备救回 {int(top["答案齐备救回"])}、破坏 {int(top["答案齐备破坏"])}）')
    frame = pd.concat(frames, ignore_index=True)
    return frame, int(pick(frame)['回合'])


def trace_top(val, scorer, gate, scope, ids, log, lam=0.25, anchors=300):
    """逐题看双向支持（不乘伙伴得分、给定权重）重排后的前 100 名被谁占了：
    关键三元组、非关键但相容性高的候选、原本来就在前 100 名的候选各有多少。"""
    with torch.no_grad():
        for index, sample in enumerate(val.dataset.processed_dict_list):
            if sample['id'] not in ids:
                continue
            q = val.get(index)
            positives, scores = val.positives(index), q['scores']
            g = float(gate(ChainLengthGate.features(
                q['q_emb'], scores, q['num_topic'], 300))[0])
            pairs = enumerate_pairs(q, anchors, scope)
            is_positive = np.fromiter(
                ((int(a), int(b), int(c), int(e)) in positives
                 for a, b, c, e in zip(pairs[0], pairs[2], pairs[1], pairs[3])),
                dtype=bool, count=len(pairs[0]))
            logit = pair_logits(q, scorer, pairs).cpu().numpy().astype(np.float64)
            compat = 1 / (1 + np.exp(-logit))
            base_order = np.argsort(-scores, kind='stable')
            base_rank = np.empty(len(scores), dtype=np.int64)
            base_rank[base_order] = np.arange(len(scores))
            is_target = np.array([name in q['targets'] for name in q['names']])
            successor, predecessor = supports(scores, pairs, compat, anchors, False)
            new_scores = apply_form(scores, q['touches_topic'], successor, predecessor,
                                    FORMS[2], lam, g)
            order = np.argsort(-new_scores, kind='stable')
            log('')
            log(f'== {q["id"]}：{q["question"]}；最短路径 {q["max_path_length"]} 跳，链长风险 {g:.3f}，'
                f'相邻对 {len(pairs[0])}，理想正例对 {int(is_positive.sum())}，'
                f'相容性超过 0.1 的相邻对 {int((compat > 0.1).sum())}，其中理想正例 {int((is_positive & (compat > 0.1)).sum())}')
            if is_positive.any():
                log('   相邻对的相容性分位数（理想正例）：' + '、'.join(
                    f'{t:g}%: {np.quantile(compat[is_positive], t / 100):.3f}' for t in (0, 10, 25, 50, 75, 100)))
            log('   相邻对的相容性分位数（其余）：' + '、'.join(
                f'{t:g}%: {np.quantile(compat[~is_positive], t / 100):.4f}' for t in (50, 90, 99, 99.9, 100)))
            top = order[:K]
            log(f'   重排后前 100 名：关键三元组 {int(is_target[top].sum())}（共 {int(is_target.sum())}），'
                f'原本就在前 100 名的 {int((base_rank[top] < K).sum())}，'
                f'新进入的 {int((base_rank[top] >= K).sum())}，其中关键三元组 {int(((base_rank[top] >= K) & is_target[top]).sum())}')
            for t in order[K - 12:K + 25]:
                best = np.flatnonzero((pairs[1] == t) | (pairs[0] == t))
                log(f'   名次 {int(np.flatnonzero(order == t)[0]) + 1:4d} [{t}] 得分 {scores[t]:.3f}→{new_scores[t]:.3f}，'
                    f'基础名次 {base_rank[t] + 1:5d}，最大相容性 {max(successor[t], predecessor[t]):.3f}'
                    f'{"，关键三元组" if is_target[t] else ""}：{q["names"][t]}')


def compose_flags(val, scorer, gate, scope, limit=0):
    """形式 R（链支持与并列支持各用各的权重，带链打包）在验证集上的逐题标记。
    相容性取训练好的模型，乘伙伴得分；配置是（前驱范围, 链支持的权重, 并列支持的权重）。
    返回 {配置: [(证据链完整, 答案证据齐备, 基础排序的证据链完整, 基础排序的答案证据齐备)]}、
    每题的跳数组、基础排序的标记。"""
    flags, hops, base_flags = {}, [], []
    with torch.no_grad():
        for i in range(len(val) if not limit else limit):
            q = val.get(i)
            if not q['targets']:
                continue
            scores = q['scores']
            g = float(gate(ChainLengthGate.features(q['q_emb'], scores, q['num_topic'], 300))[0])
            pairs = enumerate_pairs(q, None, scope)
            compat = compat_from_pairs(q, scorer, pairs)[2].astype(np.float64)
            base_order = np.argsort(-scores, kind='stable')
            base = (int(len(q['targets'] - {q['names'][t] for t in base_order[:K]}) == 0),
                    answer_served(q, base_order[:K])[0])
            hops.append(hop_group(q['max_path_length']))
            base_flags.append(base)
            # 最佳伙伴与打包名额只取决于相邻对、相容性与链长风险，与前驱范围、权重无关。
            best, best_c = best_partners(pairs, compat, len(scores))
            room = int(round(PACKAGE_BUDGET * K * g))
            for anchors in COMPOSE_ANCHORS:
                successor, predecessor = supports(scores, pairs, compat, anchors)
                chain = apply_form(scores, q['touches_topic'], successor, predecessor, FORMS[2], 1., g) - scores
                parallel = sibling_support(q, pairs, anchors)
                for lam_chain in CHAIN_LAMS:
                    for lam_sibling in SIBLING_LAMS:
                        order, _ = package_scores(scores + lam_chain * chain + lam_sibling * parallel,
                                                   best, best_c, K, room, PACKAGE_TAU)
                        metric = metrics_at(q, order, K)
                        flags.setdefault((anchors, lam_chain, lam_sibling), []).append(
                            (int(metric[0]), metric[3], base[0], base[1]))
    return flags, np.array(hops), np.array(base_flags, dtype=float)


def compose_frame(flags, hops, base_flags):
    """把 compose_flags 的结果整理成表：每个（前驱范围, 链支持的权重, 并列支持的权重）一行。"""
    return pd.DataFrame([{'前驱范围': ALL if anchors is None else anchors, '链支持权重': lam_chain,
                          '并列支持权重': lam_sibling, **mark_summary(items, hops, base_flags)}
                         for (anchors, lam_chain, lam_sibling), items in flags.items()])


def compose_stability(frame, flags, resamples=1000):
    """形式 R 配置选择的稳定性：并列时取两个权重之和更小、前驱范围更小的。表的行序与 flags 的键序一致。"""
    keys = list(flags)
    served = np.array([[x[1] for x in flags[k]] for k in keys], dtype=float)
    broken = np.array([[(x[1] == 0) & (x[3] == 1) for x in flags[k]] for k in keys], dtype=float)
    tiebreak = [(0 if anchors == 100 else 1, lam_chain + lam_sibling)
                for anchors, lam_chain, lam_sibling in keys]
    count = selection_stability(served, tiebreak, resamples, broken=broken)
    return frame.assign(选中次数=count).sort_values(['选中次数', PRIMARY], ascending=False).reset_index(drop=True)


def rescued_detail(val, scorer, gate, scope, log, limit=0, anchors=300):
    """理想相容性（双向支持、给定前驱范围、权重 4）能救回而基础排序没做完整的题：
    逐题看训练好的模型还差多少（前 100 名里还缺几个关键三元组），分别用学习到的
    与理想的链长风险。anchors 为 None 时不限前驱范围。"""
    rows = []
    seen, started = 0, time.time()
    with torch.no_grad():
        for i in range(len(val) if not limit else limit):
            q = val.get(i)
            if not q['targets']:
                continue
            positives, scores = val.positives(i), q['scores']
            g = float(gate(ChainLengthGate.features(
                q['q_emb'], scores, q['num_topic'], 300))[0])
            ideal_gate = float(q['max_path_length'] >= 2)
            pairs = enumerate_pairs(q, anchors, scope)
            seen += 1
            if seen % 50 == 0:
                log(f'逐题追踪：已看 {seen} 题，用时 {time.time() - started:.0f} 秒')
            i_idx, j_idx, d1, d2, rank = pairs
            is_positive = np.fromiter(
                ((int(a), int(b), int(c), int(e)) in positives
                 for a, b, c, e in zip(i_idx, d1, j_idx, d2)), dtype=bool, count=len(i_idx))
            base_order = np.argsort(-scores, kind='stable')
            missing = len(q['targets'] - {q['names'][t] for t in base_order[:K]})
            oracle = form_scores(scores, q['touches_topic'], pairs, is_positive.astype(np.float64),
                                 anchors, FORMS[2], 4., ideal_gate)
            rescued = len(q['targets'] - {q['names'][t] for t in np.argsort(-oracle, kind='stable')[:K]})
            if missing == 0 or rescued:
                continue
            logit = pair_logits(q, scorer, pairs).cpu().numpy().astype(np.float64)
            compat = 1 / (1 + np.exp(-logit))
            positive = compat[is_positive]
            # 同模式兄弟：前驱关系、两个行进方向、后继关系都相同的相邻对。真实的一对在
            # 同模式兄弟里的名次（相容性比它高的同模式负例数加 1）。
            relations = q['triple_relations']
            pattern = np.array([f'{relations[a]}|{b}|{relations[c]}|{e}'
                                for a, b, c, e in zip(i_idx, d1, j_idx, d2)])
            describe = []
            for k in np.flatnonzero(is_positive):
                sibling = (pattern == pattern[k]) & ~is_positive
                describe.append(f'{compat[k]:.2f}(同模式 {int(sibling.sum())} 对，'
                                f'名次 {1 + int((compat[sibling] > compat[k]).sum())})')
            row = {'问题': q['id'], '跳数组': hop_group(q['max_path_length']), '学习的链长风险': g,
                   '目标三元组数': len(q['targets']), '基础排序缺': missing,
                   '正例对数': int(is_positive.sum()),
                   '正例对相容性中位数': float(np.median(positive)) if len(positive) else np.nan,
                   '正例对相容性最大': float(positive.max()) if len(positive) else np.nan,
                   '相容性超过 0.5 的正例对': int((positive > 0.5).sum()),
                   '相容性超过 0.1 的相邻对': int((compat > 0.1).sum()),
                   '正例对的相容性与同模式名次': '；'.join(describe)}
            for name, gate_value in (('学习链长', g), ('理想链长', ideal_gate)):
                for lam in (0.5, 1., 2., 4.):
                    new = form_scores(scores, q['touches_topic'], pairs, compat, anchors,
                                      FORMS[2], lam, gate_value)
                    order = np.argsort(-new, kind='stable')
                    row[f'{name} 权重{lam:g} 还缺'] = len(q['targets'] - {q['names'][t] for t in order[:K]})
            rows.append(row)
    frame = pd.DataFrame(rows)
    log('')
    log(f'== 理想相容性能救回的题：训练好的模型还缺几个关键三元组（共 {len(frame)} 题）')
    if len(frame):
        log(frame.round(3).to_string(index=False))
    return frame


def trace_missing(val, scorer, gate, scope, ids, log, lam=4., anchors=300):
    """逐题追踪：基础排序漏掉的关键三元组，在双向支持（给定权重与前驱范围）下为什么
    没被提上来。对每个漏掉的候选，列出它的前驱与后继（基础得分的名次、得分、相容性、
    是否在理想相容性里为正例）以及重排后的名次。"""
    with torch.no_grad():
        for index, sample in enumerate(val.dataset.processed_dict_list):
            if sample['id'] not in ids:
                continue
            q = val.get(index)
            positives, scores = val.positives(index), q['scores']
            g = float(gate(ChainLengthGate.features(
                q['q_emb'], scores, q['num_topic'], 300))[0])
            pairs = enumerate_pairs(q, anchors, scope)
            i_idx, j_idx, d1, d2, rank = pairs
            is_positive = np.fromiter(
                ((int(a), int(b), int(c), int(e)) in positives
                 for a, b, c, e in zip(i_idx, d1, j_idx, d2)), dtype=bool, count=len(i_idx))
            logit = pair_logits(q, scorer, pairs).cpu().numpy().astype(np.float64)
            compat = 1 / (1 + np.exp(-logit))
            base_order = np.argsort(-scores, kind='stable')
            base_rank = np.empty(len(scores), dtype=np.int64)
            base_rank[base_order] = np.arange(len(scores))
            new_scores = form_scores(scores, q['touches_topic'], pairs, compat, anchors,
                                     FORMS[2], lam, g)
            new_rank = np.empty(len(scores), dtype=np.int64)
            new_rank[np.argsort(-new_scores, kind='stable')] = np.arange(len(scores))
            oracle_scores = form_scores(scores, q['touches_topic'], pairs,
                                        is_positive.astype(np.float64), anchors,
                                        FORMS[2], lam, float(q['max_path_length'] >= 2))
            oracle_rank = np.empty(len(scores), dtype=np.int64)
            oracle_rank[np.argsort(-oracle_scores, kind='stable')] = np.arange(len(scores))
            log('')
            log(f'== {q["id"]}：{q["question"]}；最短路径 {q["max_path_length"]} 跳，链长风险 {g:.3f}，'
                f'候选 {len(scores)} 条，相邻对 {len(i_idx)}，前 100 名的得分门槛 {scores[base_order[K - 1]]:.3f}')
            top_names = {q['names'][t] for t in base_order[:K]}
            for j in base_order:
                if q['names'][j] in q['targets'] and q['names'][j] not in top_names:
                    log(f'漏掉的关键三元组 [{j}] {q["names"][j]}：得分 {scores[j]:.3f}，'
                        f'基础名次 {base_rank[j]}，重排后 {new_rank[j]}，理想相容性下 {oracle_rank[j]}')
                    for label, mask, partner, direction in (
                            ('前驱', (j_idx == j) & (rank < anchors), i_idx, '→它'),
                            ('后继', (i_idx == j), j_idx, '它→')):
                        for k in np.flatnonzero(mask):
                            log(f'    {label} [{partner[k]}] {q["names"][partner[k]]}：'
                                f'得分 {scores[partner[k]]:.3f}，基础名次 {base_rank[partner[k]]}，'
                                f'{direction} 相容性 {compat[k]:.3f}'
                                f'{"，理想正例" if is_positive[k] else ""}')


def validation_set(config, checkpoint, device, ckpt):
    """按检查点训练时的设置（是否带邻域摘要）加载验证集。"""
    return QuestionProvider(config, 'val', checkpoint, device,
                            ckpt.get('args', {}).get('neighborhood', False))


def diagnose(dataset, checkpoint, model_dir, out_dir, log=print, limit=0):
    from sklearn.metrics import roc_auc_score

    from src.config.retriever import load_yaml

    enter(f'chain_diagnostics {dataset}', 3., log=log)
    config = load_yaml(f'configs/retriever/{dataset}.yaml')
    device = torch.device('cuda:0')
    with open(os.path.join(model_dir, 'gate.pkl'), 'rb') as f:
        gate = pickle.load(f)
    ckpt = torch.load(os.path.join(model_dir, 'ckpt.pth'), map_location='cpu', weights_only=False)
    val = validation_set(config, checkpoint, device, ckpt)
    selected = (ckpt['best']['anchors'], ckpt['best']['lam'])
    scope = ckpt['best'].get('scope', 'all')
    scorer = ChainScorer(val.get(0)['features'].shape[1]).to(device)
    scorer.load_state_dict(ckpt['state_dict'], strict=False)
    scorer.eval()
    null = float(scorer.null.detach().reshape(-1)[0])
    log(f'验证集选定的配置：前驱范围 {selected[0]}，权重 {selected[1]}，前驱限定 {scope}；'
        f'空选项 logit {null:.3f}')

    flags = {}      # (规则, 前驱范围, 权重) -> 逐题标记
    oracle = {}     # (链长来源, 前驱范围, 权重) -> 逐题标记
    rows, segments, pair_label, pair_compat, missing = [], [], [], [], []
    with torch.no_grad():
        for i in range(len(val) if not limit else limit):
            q = val.get(i)
            if not q['targets']:
                continue
            positives = val.positives(i)
            scores = q['scores']
            g = float(gate(ChainLengthGate.features(
                q['q_emb'], scores, q['num_topic'], 300))[0])
            pairs = enumerate_pairs(q, 300, scope)
            i_idx, j_idx, d1, d2, rank = pairs
            logit = pair_logits(q, scorer, pairs).cpu().numpy().astype(np.float64)
            is_positive = np.fromiter(
                ((int(a), int(b), int(c), int(e)) in positives
                 for a, b, c, e in zip(i_idx, d1, j_idx, d2)), dtype=bool, count=len(i_idx))
            rules = inference_rules(i_idx, j_idx, d1, scores, logit, null)
            oracle_value = is_positive.astype(np.float64)

            base_order = np.argsort(-scores, kind='stable')
            base = int(len(q['targets'] - {q['names'][t] for t in base_order[:K]}) == 0)
            row = {'问题': q['id'], '跳数组': hop_group(q['max_path_length']), '链长风险': g,
                   '相邻对': len(i_idx), '正例对': int(is_positive.sum()), '基础排序': base}
            for name, value in rules.items():
                support = (i_idx, j_idx, value, rank)
                for a in ANCHORS:
                    for lam in LAMS:
                        flags.setdefault((name, a, lam), []).append(complete(q, support, a, lam, g))
                row[f'{name}·选定配置'] = complete(q, support, selected[0], selected[1], g)
            # ① 前驱范围：两个范围下每条候选的支持度是否相同。
            dense = (i_idx, j_idx, rules['稠密'], rank)
            boost = {a: rerank(q, dense, 1., a, 1., use_indicator=False)[1] - scores for a in ANCHORS}
            row['支持度是否不同'] = int(np.any(np.abs(boost[100] - boost[300]) > 1e-12))
            # ② 理想上限。
            ideal = (i_idx, j_idx, oracle_value, rank)
            ideal_gate = float(q['max_path_length'] >= 2)
            for gate_name, gate_value in (('理想链长', ideal_gate), ('学习链长', g), ('全一', 1.)):
                for a in ANCHORS:
                    for lam in LAMS:
                        oracle.setdefault((gate_name, a, lam), []).append(
                            complete(q, ideal, a, lam, gate_value))
            row['理想·选定配置'] = complete(q, ideal, selected[0], selected[1], ideal_gate)
            rows.append(row)

            # ③ 模型：有真实后继的分段里真实后继的名次；全部相邻对的判别。
            segments += [(row['跳数组'], size, position) for size, position in segment_ranks(
                i_idx, d1, rules['稠密'], is_positive, rank < selected[0])]
            pair_label.append(is_positive)
            pair_compat.append(rules['稠密'])

            # ④ 基础排序没做完整的题。
            if not base:
                missing += missing_cases(
                    q, pairs, q['targets'] - {q['names'][t] for t in base_order[:K]},
                    scores[base_order[K - 1]], base_order)

    frame = pd.DataFrame(rows)
    groups = [('全部', frame)] + [(hop, frame[frame['跳数组'] == hop]) for hop in HOPS
                                  if (frame['跳数组'] == hop).any()]
    hop_of = frame['跳数组'].values

    def best_table(table, names):
        """每个名称下在验证集上最好的配置及其均值，外加逐跳的均值。"""
        out = []
        for name in names:
            means = {(a, lam): np.mean(table[(name, a, lam)]) for a in ANCHORS for lam in LAMS}
            config_ = max(means, key=means.get)
            marks = np.array(table[(name,) + config_])
            out.append({'规则': name, '前驱范围': config_[0], '权重': config_[1],
                        '全部': marks.mean(),
                        **{f'跳数{hop}': marks[hop_of == hop].mean() for hop in HOPS
                           if (hop_of == hop).any()}})
        return pd.DataFrame(out)

    rules_table = best_table(flags, list(rules))
    oracle_table = best_table(oracle, ['理想链长', '学习链长', '全一'])
    base_marks = frame['基础排序'].values
    base_row = {'规则': '基础排序', '前驱范围': None, '权重': 0.,
                '全部': base_marks.mean(),
                **{f'跳数{hop}': base_marks[hop_of == hop].mean() for hop in HOPS if (hop_of == hop).any()}}
    selected_table = pd.DataFrame(
        [{'规则': name, '全部': frame[f'{name}·选定配置'].mean(),
          **{f'跳数{hop}': frame.loc[hop_of == hop, f'{name}·选定配置'].mean()
             for hop in HOPS if (hop_of == hop).any()}} for name in list(rules) + ['理想']])

    segment = pd.DataFrame(segments, columns=['跳数组', '分段规模', '真实后继名次'])
    segment_summary = segment.groupby('跳数组').agg(
        有真实后继的分段数=('真实后继名次', 'size'), 分段平均规模=('分段规模', 'mean'),
        真实后继排第一=('真实后继名次', lambda x: (x == 1).mean()),
        真实后继排前三=('真实后继名次', lambda x: (x <= 3).mean())).reset_index()
    label = np.concatenate(pair_label)
    value = np.concatenate(pair_compat)
    auc = roc_auc_score(label, value)

    missing_frame = pd.DataFrame(missing)
    if len(missing_frame):
        missing_summary = missing_frame.groupby(['跳数组', '情形']).size().reset_index(name='三元组数')
        missing_summary['需要的权重中位数'] = missing_summary.apply(
            lambda r: missing_frame[(missing_frame['跳数组'] == r['跳数组'])
                                    & (missing_frame['情形'] == r['情形'])]['需要的权重'].median(), axis=1)
    else:
        missing_summary = pd.DataFrame(columns=['跳数组', '情形', '三元组数'])

    out = os.path.join(out_dir, dataset)
    os.makedirs(out, exist_ok=True)
    for name, table in (('rules', rules_table), ('oracle', oracle_table),
                        ('selected', pd.concat([pd.DataFrame([base_row]), selected_table])),
                        ('segments', segment_summary), ('missing', missing_summary),
                        ('questions', frame), ('missing_detail', missing_frame)):
        table.to_csv(os.path.join(out, f'{name}.csv'), index=False, encoding='utf-8-sig')
    for name, table in (('各推理规则在验证集上的最好配置', pd.concat([pd.DataFrame([base_row]), rules_table], ignore_index=True)),
                        ('理想相容性的上限', oracle_table),
                        ('验证集选定的配置（前驱范围 {}，权重 {}）'.format(*selected),
                         pd.concat([pd.DataFrame([base_row]), selected_table], ignore_index=True)),
                        ('前驱范围 100 与 300：支持度不同的题数', pd.DataFrame(
                            [{'问题数': len(frame), '支持度不同': int(frame['支持度是否不同'].sum())}])),
                        ('有真实后继的前驱分段', segment_summary),
                        ('基础排序没做完整的题：缺失三元组的情形', missing_summary)):
        log(f'\n== {name}')
        log(table.round(4).to_string(index=False))
    log(f'\n相邻对判别能力（AUC）：{auc:.4f}；正例对平均相容性 {value[label].mean():.4f}，'
        f'负例对平均相容性 {value[~label].mean():.4f}')
    log(f'结果写入 {out}')


def epoch_checkpoints(model_dir):
    """模型目录里逐个回合保存的检查点（epochs/epoch_<回合>.pth），按回合排序；没有则为空。"""
    folder = os.path.join(model_dir, 'epochs')
    if not os.path.isdir(folder):
        return []
    names = [n for n in os.listdir(folder) if n.startswith('epoch_') and n.endswith('.pth')]
    number = lambda n: int(n[len('epoch_'):-len('.pth')])  # noqa: E731
    return [(number(n), os.path.join(folder, n)) for n in sorted(names, key=number)]


def selection_for(frame, scope, epoch, base_value, anchors=None):
    """验证集上的选择：主方法与各对照分别在原定权重网格（0.125 到 4）与前驱范围三个水平内，
    按答案证据齐备问题占比取最好的配置；并列时取被破坏的题更少、权重更小、前驱范围更小的。
    主方法在五种形式（双向支持取大；加并列支持；加乘 (1 − 链长风险) 的并列支持；
    以及在双向支持取大与最后一种之上加链打包）里选。
    anchors 给出时只在等于这个前驱范围的配置里选：预算变体，推理时只给前驱范围内的相邻对打分。
    frame 是 study_forms 输出的全部配置的表。"""
    def select(source, forms):
        part = frame[(frame['相容性来源'] == source) & frame['形式'].isin(forms)
                     & frame['权重'].isin(GRID_LAM)]
        if anchors is not None:
            part = part[part['前驱范围'] == anchors]
        if part.empty:
            raise ValueError(f'来源「{source}」在前驱范围 {anchors} 下没有配置')
        row = pick(part)
        return {'form': FORM_CODE[row['形式']],
                'partner_score': row['支持度'] == '乘伙伴得分',
                'anchors': None if row['前驱范围'] == ALL else int(row['前驱范围']),
                'lam': float(row['权重']),
                'val_answer_served': float(row[PRIMARY]),
                'answer_rescued': int(row['答案齐备救回']), 'answer_broken': int(row['答案齐备破坏']),
                'val_chain_complete': float(row['全部']), 'rescued': int(row['救回']),
                'broken': int(row['破坏'])}
    selection = {'scope': scope, 'epoch': epoch, 'primary': PRIMARY, 'base': base_value,
                 'rakgr': select('模型·稠密', MAIN_FORMS), 'successor_only': select('模型·稠密', (FORMS[0],)),
                 'no_gate': select('模型·稠密·无链长风险', MAIN_FORMS),
                 'sibling_only': select('并列支持', (FORMS[7],)),
                 'table': select('查表', (FORMS[2],)), 'cosine': select('余弦', (FORMS[2],)),
                 'untrained': select('不训练', (FORMS[2],))}
    if anchors is not None:
        selection['anchors_limit'] = anchors
    return selection


def select_from_table(dataset, model_dir, out_dir, table_dir, anchors, log=print):
    """预算变体的配置选择：不重新计算验证集，从已有的验证集结果（--forms 写出的 forms_all.csv 与
    flags.pkl）里按同一规则选出前驱范围等于 anchors 的配置，写入模型目录的 selection.json；
    这个前驱范围下的全部配置另存一张表。纯 CPU，不占显卡与重任务锁。"""
    folder = os.path.join(table_dir, dataset)
    frame = pd.read_csv(os.path.join(folder, 'forms_all.csv'), encoding='utf-8-sig')
    # 表文件里的前驱范围读回后是文字（100、300、全部），转回与三个水平一致的写法。
    frame['前驱范围'] = [ALL if value == ALL else int(value) for value in frame['前驱范围']]
    with open(os.path.join(folder, 'flags.pkl'), 'rb') as f:
        saved = pickle.load(f)
    base_flags = saved['base_flags']
    base_value = {'val_chain_complete': float(base_flags[:, 0].mean()),
                  'val_answer_served': float(np.nanmean(base_flags[:, 1]))}
    selection = selection_for(frame, saved['scope'], saved.get('epoch'), base_value, anchors)
    with open(os.path.join(model_dir, 'selection.json'), 'w', encoding='utf-8') as f:
        json.dump(selection, f, ensure_ascii=False, indent=1)
    part = frame[frame['前驱范围'] == anchors]
    out = os.path.join(out_dir, dataset)
    os.makedirs(out, exist_ok=True)
    part.to_csv(os.path.join(out, f'forms_anchors_{anchors}.csv'), index=False, encoding='utf-8-sig')
    log(f'== 预算变体（前驱范围 {anchors}）：从 {folder} 已有的验证集结果里按同一规则选出，'
        '已写入 ' + os.path.join(model_dir, 'selection.json'))
    log(pd.DataFrame(selection).T.to_string(index=False))
    log(f'基础排序：证据链完整问题占比 {base_value["val_chain_complete"]:.4f}，'
        f'答案证据齐备问题占比 {base_value["val_answer_served"]:.4f}')
    return selection


def forms(dataset, checkpoint, model_dir, out_dir, limit=0, sample=0):
    """验证集上的形式比较与配置选择。sample 为 0 时用验证集全量，否则在固定随机子集上做。"""
    from src.config.retriever import load_yaml

    def log(message):
        print(f'[{time.strftime("%H:%M:%S")}] {message}', flush=True)

    enter(f'chain_diagnostics forms {dataset}', 3., log=log)
    config = load_yaml(f'configs/retriever/{dataset}.yaml')
    device = torch.device('cuda:0')
    with open(os.path.join(model_dir, 'gate.pkl'), 'rb') as f:
        gate = pickle.load(f)
    ckpt = torch.load(os.path.join(model_dir, 'ckpt.pth'), map_location='cpu', weights_only=False)
    val = validation_set(config, checkpoint, device, ckpt)
    full_size = len(val)
    # 大数据集：验证集选择在固定随机子集上做（种子 0），逐题标记里记下子集的下标。
    val = subset(val, sample)
    sampled = len(val) != full_size
    if sampled:
        log(f'验证集选择在固定随机子集上做：验证集 {full_size} 题里取 {len(val)} 题（种子 0）')
    scope = ckpt['best'].get('scope', 'all')
    scorer = ChainScorer(val.get(0)['features'].shape[1]).to(device)
    # 回合也在验证集上选：训练目录里留有逐个回合的检查点时，按最终的重排序形式选出回合，
    # 之后的形式比较、对照与测试集评价都用选出的回合。
    epoch, epoch_frame = None, None
    saved = epoch_checkpoints(model_dir)
    if saved:
        states = [(n, torch.load(path, map_location='cpu', weights_only=False)['state_dict'])
                  for n, path in saved]
        epoch_frame, epoch = select_epoch(val, gate, scope, states, log, limit)
        ckpt['state_dict'] = dict(states)[epoch]
        log(f'按主方法的五种重排序形式选出的回合：{epoch}')
    scorer.load_state_dict(ckpt['state_dict'], strict=False)
    scorer.eval()
    untrained = ChainScorer(val.get(0)['features'].shape[1]).to(device)
    untrained.init_from_base(val.base)
    untrained.eval()
    baselines = {'查表': TableScorer(dataset, 'data_files'), '余弦': CosineScorer(), '不训练': untrained}
    frame, best, base_flags, flags = study_forms(val, scorer, gate, scope, limit, baselines, log)
    base_value = {'val_chain_complete': float(base_flags[:, 0].mean()),
                  'val_answer_served': float(np.nanmean(base_flags[:, 1]))}
    selection = selection_for(frame, scope, epoch, base_value)
    if sampled:
        selection['validation_sample'] = {'size': len(val), 'of': full_size, 'seed': 0}
    # 逐题细节按主方法选定的前驱范围来看：理想相容性能救回的题，训练好的模型还差多少。
    detail = rescued_detail(val, scorer, gate, scope, log, limit, selection['rakgr']['anchors'])
    with open(os.path.join(model_dir, 'selection.json'), 'w', encoding='utf-8') as f:
        json.dump(selection, f, ensure_ascii=False, indent=1)
    log('')
    log('== 验证集上的选择（原定权重网格内，按答案证据齐备问题占比），已写入 '
        + os.path.join(model_dir, 'selection.json'))
    log(pd.DataFrame(selection).T.to_string(index=False))
    out = os.path.join(out_dir, dataset)
    os.makedirs(out, exist_ok=True)
    frame.to_csv(os.path.join(out, 'forms_all.csv'), index=False, encoding='utf-8-sig')
    best.to_csv(os.path.join(out, 'forms_best.csv'), index=False, encoding='utf-8-sig')
    detail.to_csv(os.path.join(out, 'forms_rescued.csv'), index=False, encoding='utf-8-sig')
    # 逐题的标记留下来：换选择口径时不必重算。
    with open(os.path.join(out, 'flags.pkl'), 'wb') as f:
        pickle.dump({'flags': flags, 'base_flags': base_flags, 'scope': scope, 'epoch': epoch,
                     'sample': getattr(val, 'indices', None)}, f)
    if epoch_frame is not None:
        epoch_frame.to_csv(os.path.join(out, 'epoch_selection.csv'), index=False, encoding='utf-8-sig')
    log(f'基础排序：证据链完整问题占比 {base_value["val_chain_complete"]:.4f}，'
        f'答案证据齐备问题占比 {base_value["val_answer_served"]:.4f}')
    tables = [('各重排序配置在验证集上的最好结果', best)]
    for anchors in ANCHORS:
        label = ALL if anchors is None else anchors
        part = frame[frame['形式'].isin(MAIN_FORMS) & (frame['前驱范围'] == label)]
        tables.append((f'主方法的五种形式、前驱范围 {label}：逐个权重与支持度的救回与破坏',
                       part.sort_values(['形式', '相容性来源', '支持度', '权重'])))
    for name, table in tables:
        log('')
        log(f'== {name}')
        log(table.round(4).to_string(index=False))


def compose(dataset, checkpoint, model_dir, out_dir, limit=0):
    """形式 R（链支持与并列支持各用各的权重，带链打包）在验证集上的比较。不改 selection.json：
    结果写入 <out>/<数据集>/forms_compose.csv，逐题标记写入 compose_flags.pkl。"""
    from src.config.retriever import load_yaml

    def log(message):
        print(f'[{time.strftime("%H:%M:%S")}] {message}', flush=True)

    enter(f'chain_diagnostics compose {dataset}', 3., log=log)
    config = load_yaml(f'configs/retriever/{dataset}.yaml')
    device = torch.device('cuda:0')
    with open(os.path.join(model_dir, 'gate.pkl'), 'rb') as f:
        gate = pickle.load(f)
    ckpt = torch.load(os.path.join(model_dir, 'ckpt.pth'), map_location='cpu', weights_only=False)
    val = validation_set(config, checkpoint, device, ckpt)
    scope = ckpt['best'].get('scope', 'all')
    selection = {}
    path = os.path.join(model_dir, 'selection.json')
    if os.path.exists(path):
        with open(path, encoding='utf-8') as f:
            selection = json.load(f)
    # 与形式比较、测试集评价一致：selection.json 记了回合就用那个回合的检查点。
    state = ckpt['state_dict']
    if selection.get('epoch') is not None:
        state = torch.load(os.path.join(model_dir, 'epochs', f'epoch_{selection["epoch"]}.pth'),
                           map_location='cpu', weights_only=False)['state_dict']
    scorer = ChainScorer(val.get(0)['features'].shape[1]).to(device)
    scorer.load_state_dict(state, strict=False)
    scorer.eval()
    flags, hops, base_flags = compose_flags(val, scorer, gate, scope, limit)
    frame = compose_stability(compose_frame(flags, hops, base_flags), flags)
    out = os.path.join(out_dir, dataset)
    os.makedirs(out, exist_ok=True)
    frame.to_csv(os.path.join(out, 'forms_compose.csv'), index=False, encoding='utf-8-sig')
    with open(os.path.join(out, 'compose_flags.pkl'), 'wb') as f:
        pickle.dump({'flags': flags, 'hops': hops, 'base_flags': base_flags, 'scope': scope,
                     'epoch': selection.get('epoch')}, f)
    chosen = selection.get('rakgr') or {}
    log('')
    log(f'== 形式 R（链支持与并列支持各用各的权重，带链打包，乘伙伴得分）：基础排序的证据链完整 '
        f'{base_flags[:, 0].mean():.4f}、答案证据齐备 {np.nanmean(base_flags[:, 1]):.4f}；'
        f'主方法按既定规则选出的配置（形式 {chosen.get("form")}）在验证集上 '
        f'{chosen.get("val_answer_served", float("nan")):.4f}')
    top = frame.drop(columns=['选中次数']).sort_values([PRIMARY, '答案齐备破坏'], ascending=False).head(10)
    log(top.round(4).to_string(index=False))
    log('')
    log('== 按答案证据齐备问题占比选配置（并列时取破坏少、两个权重之和小、前驱范围小），'
        '1000 次重采样里各配置被选中的次数：前八名')
    log(frame.head(8).round(4).to_string(index=False))
    return frame


def trace_questions(dataset, checkpoint, model_dir, ids):
    from src.config.retriever import load_yaml

    lines = []

    def log(message):
        lines.append(str(message))
        print(message, flush=True)

    enter(f'chain_diagnostics trace {dataset}', 3., log=log)
    config = load_yaml(f'configs/retriever/{dataset}.yaml')
    device = torch.device('cuda:0')
    with open(os.path.join(model_dir, 'gate.pkl'), 'rb') as f:
        gate = pickle.load(f)
    ckpt = torch.load(os.path.join(model_dir, 'ckpt.pth'), map_location='cpu', weights_only=False)
    val = validation_set(config, checkpoint, device, ckpt)
    scorer = ChainScorer(val.get(0)['features'].shape[1]).to(device)
    scorer.load_state_dict(ckpt['state_dict'], strict=False)
    scorer.eval()
    trace_top(val, scorer, gate, ckpt['best'].get('scope', 'all'), ids, log)
    out = os.path.join(os.environ.get('RA_KGR_DIAGNOSTICS', 'results/phase3/diagnostics'), dataset)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'trace_top.txt'), 'w', encoding='utf-8') as f:
        f.write(chr(10).join(lines))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='验证集上重排序机制的诊断')
    parser.add_argument('-d', '--dataset', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--model', required=True, help='训练输出目录（ckpt.pth 与 gate.pkl）')
    parser.add_argument('--out', default='results/phase3/diagnostics')
    parser.add_argument('--limit', type=int, default=0, help='只用前几题（把输出路径先跑一遍）')
    parser.add_argument('--forms', action='store_true', help='只做重排序形式的理想上限比较')
    parser.add_argument('--sample', type=int, default=0,
                        help='--forms：验证集选择在固定随机子集上做的题数，0 表示验证集全量')
    parser.add_argument('--select-only', action='store_true',
                        help='--forms：不重新计算，从已有的验证集结果里选配置（预算变体），纯 CPU')
    parser.add_argument('--anchors', type=int, default=0, help='--select-only：只在等于这个前驱范围的配置里选')
    parser.add_argument('--from', dest='table_dir', help='--select-only：已有的验证集结果所在目录')
    parser.add_argument('--compose', action='store_true',
                        help='只比较形式 R（链支持与并列支持各用各的权重），不改 selection.json')
    parser.add_argument('--trace', nargs='*', default=[], help='逐题追踪这些问题的漏掉三元组')
    args = parser.parse_args()
    if args.trace:
        trace_questions(args.dataset, args.checkpoint, args.model, args.trace)
    elif args.compose:
        compose(args.dataset, args.checkpoint, args.model, args.out, args.limit)
    elif args.select_only:
        if not (args.anchors and args.table_dir):
            parser.error('--select-only 要与 --anchors 和 --from 一起用')
        select_from_table(args.dataset, args.model, args.out, args.table_dir, args.anchors)
    elif args.forms:
        forms(args.dataset, args.checkpoint, args.model, args.out, args.limit, args.sample)
    else:
        diagnose(args.dataset, args.checkpoint, args.model, args.out, limit=args.limit)
