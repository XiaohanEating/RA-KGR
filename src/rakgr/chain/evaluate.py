"""在测试集上评价：基础排序、各对照、RA-KGR 与各消融，输出两个统计量与配对区间，
并按官方格式保存每个方法的检索结果，供官方评价脚本重算三项召回率。

两个统计量（都在 K 下逐题计算）：
- 证据链完整问题占比：关键三元组（官方口径：主题实体到答案实体的全部最短路径上的三元组）
  全部被检索到的问题占比。
- 答案证据齐备问题占比：每个可达的答案实体在检索结果里都至少有一条从主题实体出发的
  完整路径的问题占比。关键三元组里大部分是并行的最短路径，回答问题每个答案只需要一条。

每个方法的配置（重排序形式、是否乘伙伴的基础得分、前驱范围、权重、回合）来自验证集上的
选择，记录在模型目录的 selection.json（由 rakgr.analysis.chain_diagnostics --forms 写出）；
没有这个文件时退回到训练时按「只给后继加支持度」形式选出的配置。
测试集只在这里使用一次，不参与任何选择。
"""
import json
import os
import pickle

import numpy as np
import pandas as pd
import torch

from rakgr.chain.data import QuestionProvider
from rakgr.chain.model import ChainLengthGate, ChainScorer
from rakgr.chain.rerank import compat_from_pairs, enumerate_pairs, metrics_at, rerank
from rakgr.analysis.results import hop_group

K_LIST = (50, 100, 200)
# 链长风险的特征取基础得分前 300 条的分位数；相邻对枚举到各方法里最宽的前驱范围为止
# （pairs_range），每个方法的前驱范围由 selection.json 给出（null 表示不限）。
GATE_ANCHORS = 300
# 链打包：按前 100 名打包，相容性超过 tau 的伙伴可以带上，
# 带上的条数不超过 budget × 100 × 链长风险。与验证集上的形式比较保持一致。
PACKAGE_TAU, PACKAGE_BUDGET, PACKAGE_K = 0.5, 0.2, 100
BOOTSTRAP = 1000


class CosineScorer:
    """消融用、不训练的相容性：两条三元组关系嵌入的余弦相似度，映射到 0 到 1。"""

    def start(self, question):
        """整道题只归一化一次关系嵌入，返回逐块打分的函数（在显卡上算）。"""
        rel = torch.from_numpy(np.asarray(question['relation_embs'], dtype=np.float32))
        rel = (rel / (rel.norm(dim=1, keepdim=True) + 1e-9)).to(question['features'].device)

        def score(i_idx, j_idx, dir_idx):
            value = ((rel[i_idx] * rel[j_idx]).sum(1) + 1) / 2
            return torch.logit(value.clamp(1e-6, 1 - 1e-6))
        return score


class TableScorer:
    """对照 R2：训练集最短路径上带方向关系对的转移概率（向单变量分布加平滑）。
    相容性不看问题，只看两条关系的名称与行进方向。用稀疏矩阵查表。"""

    def __init__(self, dataset, data_dir):
        import scipy.sparse as sp

        from rakgr.analysis.transition import TransitionModel, load_processed

        os.makedirs('results/phase3/cache', exist_ok=True)
        cache = f'results/phase3/cache/{dataset}_transition.pkl'
        if os.path.exists(cache):
            with open(cache, 'rb') as f:
                self.transition = pickle.load(f)
        else:
            self.transition = TransitionModel(load_processed(data_dir, dataset, 'train'))
            with open(cache, 'wb') as f:
                pickle.dump(self.transition, f)
        table = self.transition.table()
        names = sorted({key[0] for key in table}
                       | {key2[0] for row in table.values() for key2 in row})
        self.name_id = {n: k for k, n in enumerate(names)}
        rows, cols, values = [], [], []
        for (r1, d1), row in table.items():
            for (r2, d2), prob in row.items():
                rows.append(self.name_id[r1] * 2 + (d1 > 0))
                cols.append(self.name_id[r2] * 2 + (d2 > 0))
                values.append(prob)
        size = len(names) * 2
        self.matrix = sp.csr_matrix((values, (rows, cols)), shape=(size, size))
        self.seen = sp.csr_matrix((np.ones(len(values)), (rows, cols)), shape=(size, size))
        self.unseen = len(names) * 2

    def bind(self, question):
        base = np.array([self.name_id.get(n, 0) for n in question['triple_relations']])
        self.unknown = np.array([n not in self.name_id for n in question['triple_relations']])
        self.code = base * 2

    @staticmethod
    def lookup(matrix, row, col):
        """逐点取值。逐点索引在稀疏矩阵上得到稠密的 np.matrix，在稀疏数组上得到一维数组。"""
        import scipy.sparse as sp

        value = matrix[row, col]
        return value.toarray().reshape(-1) if sp.issparse(value) else np.asarray(value).reshape(-1)

    def __call__(self, features, i_idx, j_idx, dir_idx):
        i_idx, j_idx = i_idx.cpu().numpy(), j_idx.cpu().numpy()
        code = dir_idx.cpu().numpy()
        # 方向编码：首位是前驱是否沿边方向，末位是后继是否沿边方向。
        d1 = (code >= 2).astype(np.int64)
        d2 = (code % 2 == 1).astype(np.int64)
        row = self.code[i_idx] + d1
        col = self.code[j_idx] + d2
        unknown = self.unknown[i_idx] | self.unknown[j_idx]
        prob = self.lookup(self.matrix, row, col)
        prob[(self.lookup(self.seen, row, col) == 0) | unknown] = 1e-3
        prob = np.clip(prob, 1e-6, 1 - 1e-6)
        return torch.from_numpy(np.log(prob / (1 - prob)))


def hop_of(question):
    return hop_group(question['max_path_length'])


def paired_bootstrap(base, other, seed=0):
    """两个逐问题标记数组的差的均值与 95% 自助区间。"""
    rng = np.random.default_rng(seed)
    diff = np.asarray(other, dtype=float) - np.asarray(base, dtype=float)
    n = len(diff)
    boots = np.array([diff[rng.integers(0, n, n)].mean() for _ in range(BOOTSTRAP)])
    return float(diff.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def method_specs(selection, scope, anchors, lam):
    """每个方法用哪个模型、哪种重排序形式、哪些参数。selection 里没有的方法退回到
    训练时选出的配置（只给后继加支持度、乘伙伴得分）。
    RA-KGR、只给后继加支持度、去掉链长风险、只用并列支持与三个对照（不训练、余弦、查表）
    各自用验证集上为自己选出的配置；不乘伙伴得分、带指示函数是 RA-KGR 配置上去掉一个部件。
    形式代码：A 只给后继加支持度；C 双向支持取大；F、G 另外加并列支持；H 只用并列支持；
    P、Q 在 C、G 之上加链打包（按前 100 名打包，伙伴名额 = 20% × 100 × 链长风险，相容性超过 0.5）。"""
    def chosen(name):
        config = selection.get(name)
        if config is None:
            return {'bidirectional': False, 'use_indicator': True, 'use_predecessor_score': True,
                    'anchors': anchors, 'lam': lam}
        # anchors 为 null 表示不限前驱范围。
        spec = {'bidirectional': config['form'] != 'A', 'use_indicator': config['form'] == 'A',
                'use_predecessor_score': config['partner_score'],
                'anchors': config['anchors'], 'lam': config['lam']}
        if config['form'] in ('F', 'G', 'H', 'Q'):
            spec['sibling'] = 'G' if config['form'] == 'Q' else config['form']
        if config['form'] in ('P', 'Q'):
            spec['package'] = (PACKAGE_TAU, PACKAGE_BUDGET, PACKAGE_K)
        return spec

    main = chosen('rakgr')
    specs = {
        'base': {'model': None},
        'rakgr': {'model': 'scorer', **main},
        # 消融：只给后继加支持度（指示函数保留）；去掉链长风险（权重单独选）；
        # 不乘伙伴得分；只对远离主题实体的候选加后继方向的支持度。
        'successor_only': {'model': 'scorer', **chosen('successor_only')},
        'no_gate': {'model': 'scorer', **(chosen('no_gate') if 'no_gate' in selection else main),
                    'gate_value': 1.},
        'no_partner_score': {'model': 'scorer', **main, 'use_predecessor_score': False},
        'with_indicator': {'model': 'scorer', **main, 'use_indicator': True},
        'untrained': {'model': 'untrained', **chosen('untrained')},
        'cosine': {'model': 'cosine', **chosen('cosine')},
        'table': {'model': 'table', 'scope': scope, **chosen('table')},
    }
    if 'sibling_only' in selection:
        # 对照：只用并列支持，不用相容性模型。
        specs['sibling_only'] = {'model': 'sibling', **chosen('sibling_only')}
    # 主方法用了并列支持或链打包时，各自去掉这个部件也是一条消融。
    if main.get('sibling') and main['sibling'] != 'H':
        specs['no_sibling'] = {'model': 'scorer', **{k: v for k, v in main.items() if k != 'sibling'}}
    if main.get('package'):
        specs['no_package'] = {'model': 'scorer', **{k: v for k, v in main.items() if k != 'package'}}
    return specs


def build_transition_table(dataset, log=print):
    """建立关系转移查表（对照 R2）的缓存。第一次要把训练集的预处理结果整份读进内存来数关系转移
    （CWQ 约 13GB），所以单独一个进程做：训练进程里载着训练集时再建表会越过工作集上限。
    在 SubgraphRAG-main/retrieve 目录下运行。"""
    scorer = TableScorer(dataset, 'data_files')
    log(f'关系转移查表已建好并写入缓存 results/phase3/cache/{dataset}_transition.pkl：'
        f'{len(scorer.name_id)} 个关系')


def pairs_range(specs):
    """相邻对枚举到哪个前驱范围为止：各方法里最宽的前驱范围；有方法不限前驱范围时枚举到底。
    每个方法的支持度只取前驱范围内的相邻对，所以枚举到最宽的范围为止对不做链打包的方法
    结果不变。主方法带链打包时相邻对枚举到底：链打包的伙伴要在全部相邻对里找，
    与验证集上选择配置时的计算一致；其余带链打包的方法（对照）的伙伴在枚举到的相邻对里找。"""
    if specs.get('rakgr', {}).get('package'):
        return None
    ranges = [spec['anchors'] for spec in specs.values() if spec['model'] is not None]
    return None if any(anchors is None for anchors in ranges) else max(ranges)


def evaluate(args, log=print):
    from src.config.retriever import load_yaml

    config = load_yaml(f'configs/retriever/{args.dataset}.yaml')
    device = torch.device('cuda:0')
    with open(os.path.join(args.model, 'gate.pkl'), 'rb') as f:
        gate = pickle.load(f)
    ckpt = torch.load(os.path.join(args.model, 'ckpt.pth'), map_location='cpu', weights_only=False)
    # 加入「前驱限定」之前的检查点（逐对损失的对照）不限定前驱，等价于 all。
    scope = ckpt['best'].get('scope', 'all')
    selection = {}
    selection_path = os.path.join(args.model, 'selection.json')
    if os.path.exists(selection_path):
        with open(selection_path, encoding='utf-8') as f:
            selection = json.load(f)
    specs = method_specs(selection, scope, ckpt['best']['anchors'], ckpt['best']['lam'])
    # 预算受限时可以不评价个别对照（--without，逗号分隔）：它们在验证集上的配置照常选出，
    # 只是不进测试集评价。基础排序与主方法不能去掉。
    skipped = {name.strip() for name in getattr(args, 'without', '').split(',') if name.strip()}
    assert not skipped & {'base', 'rakgr'}, '基础排序与主方法不能从评价里去掉'
    unknown = skipped - set(specs)
    assert not unknown, f'--without 里有未知的方法：{sorted(unknown)}'
    specs = {name: spec for name, spec in specs.items() if name not in skipped}
    if skipped:
        log('测试集评价不跑的方法：' + '、'.join(sorted(skipped)))
    for name, spec in specs.items():
        log(f'方法 {name}：' + '，'.join(f'{k}={v}' for k, v in spec.items()))
    pair_range = pairs_range(specs)
    log('相邻对枚举到的前驱范围：' + ('不限' if pair_range is None else str(pair_range)))

    neighborhood = ckpt.get('args', {}).get('neighborhood', False)
    test = QuestionProvider(config, 'test', args.checkpoint, device, neighborhood)
    start = min(getattr(args, 'start', 0), len(test))
    indices = (range(start, len(test)) if not args.limit
               else range(start, min(start + args.limit, len(test))))
    # 评价与各消融都用 selection.json 选出的回合（训练目录里逐个回合的检查点）；
    # 没有逐个回合的检查点时用 ckpt.pth。
    state = ckpt['state_dict']
    if selection.get('epoch') is not None:
        chosen = torch.load(os.path.join(args.model, 'epochs', f'epoch_{selection["epoch"]}.pth'),
                            map_location='cpu', weights_only=False)
        state = chosen['state_dict']
        log(f'相容性模型取验证集上选出的回合 {selection["epoch"]}')
    feature_size = test.get(0)['features'].shape[1]
    scorer = ChainScorer(feature_size).to(device)
    # 逐对损失的对照检查点没有列表损失的空选项参数 null（推理不用它）。
    missing, unexpected = scorer.load_state_dict(state, strict=False)
    assert not unexpected and set(missing) <= {'null'}, (missing, unexpected)
    scorer.eval()
    # 只为评价里还留着的方法准备模型。
    needed = {spec['model'] for spec in specs.values() if spec['model'] is not None}
    models = {'scorer': scorer}
    if 'untrained' in needed:
        # 「不训练」消融与主模型同一起点：φ 用基础检索器第一层初始化，ρ 保持随机初始化。
        untrained = ChainScorer(feature_size).to(device)
        untrained.init_from_base(test.base)
        untrained.eval()
        models['untrained'] = untrained
    if 'cosine' in needed:
        models['cosine'] = CosineScorer()
    if 'table' in needed:
        models['table'] = TableScorer(args.dataset, 'data_files')

    # 每个方法：{K: [逐问题指标三元组]}，另存逐问题标记供配对自助抽样。
    records = {}
    retrieval = {name: {} for name in specs}
    # 全量评价每 200 题落盘一次；中断后用 --resume 从断点续算，不重算已完成的题。
    # 断点文件记下每个方法的配置，续算时逐项比对：两次运行之间配置变了就拒绝续算，
    # 避免把两种配置的结果混在一张表里。
    full_run = not args.limit and not start
    partial = os.path.join(args.out, 'partial.pth')
    if full_run and args.resume and os.path.exists(partial):
        saved = torch.load(partial, weights_only=False)
        records, retrieval = saved['records'], saved['retrieval']
        assert set(retrieval) == set(specs), '断点文件里的方法与当前方法不一致'
        assert saved.get('specs') == specs, '断点文件里的方法配置与当前配置不一致，删除断点后重跑'
        log(f'从断点续算：已完成 {len(retrieval["base"])} 题')

    def checkpoint(count):
        if full_run:
            os.makedirs(args.out, exist_ok=True)
            torch.save({'records': records, 'retrieval': retrieval, 'specs': specs}, partial)
            log(f'已评价 {count} 题')

    scopes = {scope, specs['table']['scope']}
    with torch.no_grad():
        count = 0
        for i in indices:
            q = test.get(i)
            if q['id'] in retrieval['base']:
                continue
            g = float(gate(ChainLengthGate.features(
                q['q_emb'], q['scores'], q['num_topic'], GATE_ANCHORS))[0])
            outputs = {}
            # 带链打包的方法每个 K 各打各的包（名额按 K 给）；保存的检索结果用 K=100 的顺序。
            orders_at_k = {}
            # 没有关键三元组的问题（主题实体到答案没有路径）不进入证据链指标，
            # 与第二阶段分析的总数一致；它们的检索结果仍然保存，官方评价脚本同样会跳过。
            scored_targets = len(q['targets']) > 0
            pairs_of = {sc: enumerate_pairs(q, pair_range, sc) for sc in scopes}
            supports = {}
            for name, spec in specs.items():
                if spec['model'] is None:
                    outputs[name] = rerank(q, (np.zeros(0, dtype=np.int64),) * 4, g, 1, 0.)
                    continue
                used = spec['scope'] if spec['model'] == 'table' else scope
                key = (spec['model'], used)
                if key not in supports:
                    if spec['model'] == 'sibling':
                        # 只用并列支持：相邻对的相容性取 0，链支持为零。
                        i_idx, j_idx, _, _, rank = pairs_of[used]
                        supports[key] = (i_idx, j_idx, np.zeros(len(i_idx)), rank)
                    else:
                        supports[key] = compat_from_pairs(q, models[spec['model']], pairs_of[used])

                def apply(package=None):
                    return rerank(
                        q, supports[key], spec.get('gate_value', g), spec['anchors'], spec['lam'],
                        spec['use_predecessor_score'], spec['use_indicator'], spec['bidirectional'],
                        spec.get('sibling'), pairs_of[used], package)
                outputs[name] = apply(spec.get('package'))
                if spec.get('package') and scored_targets:
                    tau, budget, _ = spec['package']
                    orders_at_k[name] = {k: apply((tau, budget, k))[0] for k in K_LIST}
            for name, (order, new_scores) in outputs.items():
                retrieval[name][q['id']] = official_result(q, order, new_scores)
                if scored_targets:
                    for k in K_LIST:
                        records.setdefault((name, k), []).append(
                            (hop_of(q), *metrics_at(q, orders_at_k.get(name, {}).get(k, order), k)))
            count += 1
            if count % 200 == 0:
                checkpoint(count)
        if count % 200:
            checkpoint(count)

    os.makedirs(args.out, exist_ok=True)
    for name, result in retrieval.items():
        if result:
            torch.save(result, os.path.join(args.out, f'retrieval_{name}.pth'))
    if ('base', 100) not in records:
        # 定向冒烟的切片里可能没有带关键三元组的问题，这时只保存检索结果。
        log('这批问题里没有带关键三元组的问题，只保存检索结果')
        return pd.DataFrame(), pd.DataFrame()

    rows = []
    metric_columns = ['证据链完整', '三元组召回率', '答案实体召回率', '答案证据齐备', '齐备答案占比']
    for (name, k), items in records.items():
        df = pd.DataFrame(items, columns=['跳数组'] + metric_columns)
        for group, part in [('全部', df)] + list(df.groupby('跳数组')):
            rows.append({'方法': name, 'K': k, '跳数组': group, '问题数': len(part),
                         '证据链完整问题占比': part['证据链完整'].mean(),
                         '三元组召回率': part['三元组召回率'].mean(),
                         '答案实体召回率': part['答案实体召回率'].mean(),
                         # 答案证据齐备：没有可达答案的问题不计（取均值时跳过空值）。
                         '答案证据齐备问题数': int(part['答案证据齐备'].notna().sum()),
                         '答案证据齐备问题占比': part['答案证据齐备'].mean(),
                         '齐备答案占比': part['齐备答案占比'].mean()})
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(args.out, 'summary.csv'), index=False, encoding='utf-8-sig')
    log('\n== K=100')
    log(summary[summary.K == 100].round(4).to_string(index=False))

    # 与基础排序的配对自助区间（K=100）：证据链完整、三元组召回率、答案证据齐备。
    columns = ['跳数组'] + metric_columns
    base_rows = pd.DataFrame(records[('base', 100)], columns=columns)
    ci_rows = []
    for name in retrieval:
        if (name, 100) not in records:
            continue
        other = pd.DataFrame(records[(name, 100)], columns=columns)
        for group in ['全部'] + sorted(base_rows['跳数组'].unique()):
            m = np.ones(len(base_rows), bool) if group == '全部' else (base_rows['跳数组'] == group).values
            both = m & base_rows['答案证据齐备'].notna().values & other['答案证据齐备'].notna().values
            d, lo, hi = paired_bootstrap(base_rows['证据链完整'].values[m], other['证据链完整'].values[m])
            t, tlo, thi = paired_bootstrap(base_rows['三元组召回率'].values[m], other['三元组召回率'].values[m])
            s, slo, shi = paired_bootstrap(base_rows['答案证据齐备'].values[both],
                                           other['答案证据齐备'].values[both])
            ci_rows.append({'方法': name, '跳数组': group, '问题数': int(m.sum()),
                            '证据链完整问题占比的差': d, '区间下限': lo, '区间上限': hi,
                            '三元组召回率的差': t, '三元组召回率区间下限': tlo, '三元组召回率区间上限': thi,
                            '答案证据齐备的题数': int(both.sum()),
                            '答案证据齐备问题占比的差': s, '齐备区间下限': slo, '齐备区间上限': shi})
    ci = pd.DataFrame(ci_rows)
    ci.to_csv(os.path.join(args.out, 'paired_bootstrap.csv'), index=False, encoding='utf-8-sig')
    log('\n== 相对基础排序的配对差与 95% 自助区间（K=100）')
    log(ci.round(4).to_string(index=False))
    if os.path.exists(partial):
        os.remove(partial)
    return summary, ci


def official_result(question, order, new_scores, max_k=500):
    """与官方 inference.py 的输出结构一致，供官方 eval.py 使用。"""
    top = order[:max_k]
    entity_names = question['entity_names']
    scored = [(entity_names[question['h_id'][i]], question['triple_relations'][i],
               entity_names[question['t_id'][i]], float(new_scores[i])) for i in top]
    return {
        'question': question['question'],
        'scored_triples': scored,
        'q_entity': question['q_entity'],
        'q_entity_in_graph': [question['entity_names'][e] for e in question['q_entity_id_list']],
        'a_entity': question['a_entity'],
        'a_entity_in_graph': [question['entity_names'][e] for e in question['answer_ids']],
        'max_path_length': question['max_path_length'],
        'target_relevant_triples': [
            (question['entity_names'][question['h_id'][i]], question['triple_relations'][i],
             question['entity_names'][question['t_id'][i]])
            for i in np.flatnonzero(question['target_probs'])],
    }
