"""问答对照与检索变化的逐题对照（纯 CPU，不占显卡，不需要重任务锁）。

回答两个问题。
一、下游答案的变化是否落在证据发生变化的题上。把测试题按「检索结果里答案证据怎么变」分四类：
   救回（基础排序不齐备、RA-KGR 齐备）、保持齐备、破坏（基础排序齐备、RA-KGR 不齐备）、一直不齐备；
   没有关键三元组的题单列。在每一类上给出下游命中率（官方原版脚本）与宏平均 F1（修正版脚本）
   在两种检索结果下的读数、差与 95% 自助区间。
二、证据不变时，答案是否跟着上下文里参考证据的多少走。两侧都齐备的题再按前 k 条里关键三元组
   （参考标注）条数的变化分成更少、不变、更多三组；贴主题实体的条数、不同实体的个数用同样的分法作对照。
每个数据集写出三张表：<前缀>_alignment.csv（按证据变化）、<前缀>_breadth.csv（保持齐备的题按前 k 条里
各类条数的变化）、<前缀>_alignment_by_hop.csv（各跳数组里按证据变化）。
前 k 条与读者看到的一致：按保存的顺序去重后取前 k 条（与官方提示词的构造一致）。

在 SubgraphRAG-main/retrieve 目录下运行：
    python -m rakgr.analysis.qa_alignment -d cwq --retrieval results/phase3/cwq/test \\
        --base results/phase4/reason/base --rakgr results/phase4/reason/rakgr \\
        --model qwen-plus --out results/phase4/reason/qa_cwq_alignment.csv
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch

from rakgr.analysis import qa_report
from rakgr.analysis.chain_rescore import load_questions
from rakgr.chain.rerank import answer_served

K = 100
CATEGORIES = [('rescued', '答案证据：救回'), ('kept', '答案证据：保持齐备'), ('broken', '答案证据：破坏'),
              ('unserved', '答案证据：一直不齐备'), ('no path', '没有关键三元组')]
# 读者看到的上下文里可数的东西：参考三元组的条数是主对照，另两项是对照的对照（答案是不是跟着任何
# 上下文构成的变化走）。键是 context() 里每题记录的键。
FEATURES = [('关键三元组', 'reference triples'), ('贴主题实体', 'triples touching a topic entity'),
            ('实体数', 'distinct entities')]
CHANGES = [('更少', 'fewer'), ('不变', 'unchanged'), ('更多', 'more')]
HOP_GROUPS = ('1跳', '2跳', '3跳及以上')
STAT_COLUMNS = ['题数', '命中率·基础排序', '命中率·RA-KGR', '命中率差', '命中率区间下限', '命中率区间上限',
                'F1·基础排序', 'F1·RA-KGR', 'F1差', 'F1区间下限', 'F1区间上限']
COLUMNS = ['数据集', '证据变化'] + STAT_COLUMNS
BREADTH_COLUMNS = ['数据集', '变化特征', '变化方向'] + STAT_COLUMNS


def prompt_names(entry, k=K):
    """读者看到的前 k 条三元组：按保存的顺序去重后取前 k 条（与官方提示词的构造一致）。"""
    names, seen = [], set()
    for triple in entry['scored_triples']:
        name = tuple(triple[:3])
        if name not in seen:
            seen.add(name)
            names.append(name)
            if len(names) == k:
                break
    return names


def context(retrieval_dir, dataset, method, k=K, log=print):
    """{题号: {齐备: 答案证据是否齐备 1 / 0 / None, 关键三元组: 前 k 条里关键三元组的条数, 跳数: 最短路径跳数,
    贴主题实体: 前 k 条里首实体或尾实体是主题实体的条数, 实体数: 前 k 条里不同实体的个数}}。
    按保存的检索结果（前 k 条）重算；没有关键三元组的题不在里面。"""
    questions = load_questions(dataset, 'test')
    result = torch.load(os.path.join(retrieval_dir, f'retrieval_{method}.pth'), weights_only=False)
    found = {}
    for qid, entry in result.items():
        q = questions[qid]
        if not q['targets']:
            continue
        top = []
        for name in prompt_names(entry, k):
            top.extend(q['index_of'].get(name, []))
        top = sorted(set(top))
        served, _, _ = answer_served(q, np.asarray(top, dtype=np.int64))
        topics = set(q['q_entity_id_list'])
        found[qid] = {
            '齐备': None if np.isnan(served) else int(served),
            '关键三元组': len(q['targets'] & set(prompt_names(entry, k))),
            '跳数': entry.get('max_path_length'),
            '贴主题实体': sum(int(q['h_id'][i]) in topics or int(q['t_id'][i]) in topics for i in top),
            '实体数': len({int(x) for i in top for x in (q['h_id'][i], q['t_id'][i])}),
        }
    log(f'{method}：{len(found)} 题有关键三元组（答案证据齐备 '
        f'{sum(1 for v in found.values() if v["齐备"] == 1)}）')
    return found


def category(qid, base, rakgr):
    if qid not in base or qid not in rakgr:
        return 'no path'
    before, after = base[qid]['齐备'], rakgr[qid]['齐备']
    if before is None or after is None:
        return 'no path'  # 没有可达答案，「齐备」没有定义
    return {(0, 1): 'rescued', (1, 1): 'kept', (1, 0): 'broken', (0, 0): 'unserved'}[(before, after)]


def change(before, after):
    """上下文里某个可数的东西怎么变：更少、不变、更多。"""
    return '更少' if after < before else '更多' if after > before else '不变'


def hop_group(hop):
    return '1跳' if hop == 1 else '2跳' if hop == 2 else '3跳及以上'


def answered(hit, f1):
    """两个评价脚本下两侧都有作答的题号。"""
    return [i for i in sorted({qid for _, qid in hit} | {qid for _, qid in f1})
            if all((side, i) in scores for scores in (hit, f1) for side in ('base', 'rakgr'))]


def paired_row(dataset, members, hit, f1, n_boot, **labels):
    """一道题组一行：题数、两种检索结果下的下游读数、差与 95% 自助区间。"""
    row = {'数据集': dataset, **labels, '题数': len(members)}
    for name, metric, values in (('命中率', 'hit', hit), ('F1', 'f1', f1)):
        paired = qa_report.paired({i: {metric: values[('base', i)]} for i in members},
                                  {i: {metric: values[('rakgr', i)]} for i in members}, members, metric, n_boot)
        row[f'{name}·基础排序'], row[f'{name}·RA-KGR'] = paired['base'], paired['rakgr']
        row[f'{name}差'], row[f'{name}区间下限'], row[f'{name}区间上限'] = paired['diff'], paired['lo'], paired['hi']
    return row


def tabulate(dataset, base, rakgr, hit, f1, n_boot=qa_report.N_BOOT):
    """按证据变化分类的表。"""
    ids = answered(hit, f1)
    rows = [paired_row(dataset, members, hit, f1, n_boot, 证据变化=label)
            for key, label in CATEGORIES
            if (members := [i for i in ids if category(i, base, rakgr) == key])]
    return pd.DataFrame(rows, columns=COLUMNS)


def breadth(dataset, base, rakgr, hit, f1, n_boot=qa_report.N_BOOT):
    """两侧答案证据都齐备的题，按前 k 条里参考三元组条数的变化分三组；
    贴主题实体的条数、不同实体的个数用同样的分法作对照。"""
    ids = [i for i in answered(hit, f1) if category(i, base, rakgr) == 'kept']
    rows = []
    for feature, _ in FEATURES:
        for direction, _ in CHANGES:
            members = [i for i in ids if change(base[i][feature], rakgr[i][feature]) == direction]
            if members:
                rows.append(paired_row(dataset, members, hit, f1, n_boot, 变化特征=feature, 变化方向=direction))
    return pd.DataFrame(rows, columns=BREADTH_COLUMNS)


def by_hop(dataset, base, rakgr, hit, f1, n_boot=qa_report.N_BOOT):
    """各跳数组里按证据变化分类（跳数组与 qa_report 一致：一跳、两跳、三跳及以上）。"""
    ids = answered(hit, f1)
    rows = []
    for group in HOP_GROUPS:
        in_group = [i for i in ids if i in base and hop_group(base[i]['跳数']) == group]
        for key, label in CATEGORIES[:4]:
            members = [i for i in in_group if category(i, base, rakgr) == key]
            if members:
                rows.append(paired_row(dataset, members, hit, f1, n_boot, 跳数组=group, 证据变化=label))
    return pd.DataFrame(rows, columns=['数据集', '跳数组', '证据变化'] + STAT_COLUMNS)


def read_scores(result_dir, dataset, model):
    """{(哪一侧, 题号): 读数} 两个：命中率取官方原版脚本，F1 取修正版脚本。一侧的键统一写成 base。"""
    files = qa_report.result_files(result_dir, dataset, model)
    hit = {('base', i): float(row['hit']) for i, row in qa_report.read_detailed(files['官方原版']).items()}
    f1 = {('base', i): float(row['f1']) for i, row in qa_report.read_detailed(files['修正版']).items()}
    return hit, f1


def align(dataset, retrieval_dir, base_dir, rakgr_dir, model='qwen-plus', k=K, log=print):
    """返回三张表：按证据变化；保持齐备的题按关键三元组条数的变化；各跳数组里按证据变化。"""
    base = context(retrieval_dir, dataset, 'base', k, log=log)
    rakgr = context(retrieval_dir, dataset, 'rakgr', k, log=log)
    hit, f1 = {}, {}
    for result_dir, side in ((base_dir, 'base'), (rakgr_dir, 'rakgr')):
        hit_side, f1_side = read_scores(result_dir, dataset, model)
        hit |= {(side, qid): value for (_, qid), value in hit_side.items()}
        f1 |= {(side, qid): value for (_, qid), value in f1_side.items()}
    return (tabulate(dataset, base, rakgr, hit, f1), breadth(dataset, base, rakgr, hit, f1),
            by_hop(dataset, base, rakgr, hit, f1))


def sibling(path, ending):
    """把输出路径结尾的 _alignment.csv 换成另一个结尾。"""
    assert path.endswith('_alignment.csv'), path
    return path[:-len('_alignment.csv')] + ending + '.csv'


def show(frame, label):
    """打印一张表：题数不动，其余数值换成百分点。"""
    index = [name for name in ('跳数组', '证据变化', '变化特征', '变化方向') if name in frame]
    shown = frame.drop(columns=['数据集']).set_index(index)
    print(f'--- {label}')
    print(pd.concat([shown['题数'], (shown.drop(columns=['题数']) * 100).round(2)], axis=1).to_string())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='问答对照与检索变化的逐题对照（纯 CPU）')
    parser.add_argument('-d', '--dataset', required=True)
    parser.add_argument('--retrieval', required=True, help='存有 retrieval_base.pth 与 retrieval_rakgr.pth 的目录')
    parser.add_argument('--base', required=True, help='基础排序检索结果的作答目录')
    parser.add_argument('--rakgr', required=True, help='RA-KGR 检索结果的作答目录')
    parser.add_argument('--model', default='qwen-plus')
    parser.add_argument('--out', required=True, help='按证据变化的表写成这个 CSV（以 _alignment.csv 结尾）')
    args = parser.parse_args()
    tables = align(args.dataset, args.retrieval, args.base, args.rakgr, args.model)
    outputs = [(args.out, tables[0]), (sibling(args.out, '_breadth'), tables[1]),
               (sibling(args.out, '_alignment_by_hop'), tables[2])]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    pd.set_option('display.unicode.east_asian_width', True)
    pd.set_option('display.width', 300)
    for path, frame in outputs:
        frame.to_csv(path, index=False, encoding='utf-8-sig')
        print(f'写出 {path}（{len(frame)} 行）')
    show(tables[0], '按证据变化')
    show(tables[1], '保持齐备的题，按前 100 条里各类条数的变化')
    show(tables[2], '各跳数组里按证据变化')
