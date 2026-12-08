"""比较两个相容性模型在验证集上的重排序结果（纯 CPU，不占显卡，不需要重任务锁）。

两个模型目录各有一份 chain_diagnostics --forms 的输出（forms_all.csv 与 flags.pkl），例如
主特征模型与加邻域摘要的模型。这里给出三张表：
① 选出的配置：按相容性来源与重排序形式，两个模型各自在原定权重网格与前驱范围三个水平内
   按答案证据齐备问题占比选出的配置（与 chain_diagnostics.forms 的选择规则相同）；
② 网格对比：主方法的每个（形式、支持度、前驱范围）上两个模型在权重网格内各自的最好值，
   以及逐权重比较里对照模型更高、持平、更低的格数；
③ 逐题配对：两个模型各用自己选出的主方法配置时，逐题标记的配对差与 95% 自助区间，
   按跳数的答案证据齐备占比，以及只有其中一个模型做齐备的题数；
④ 选择的稳定性：对验证集做有放回的重采样，每次按同样的规则重新选主方法的配置，统计各配置被选中的次数。
在 SubgraphRAG-main/retrieve 目录下运行：
    python -m rakgr.analysis.forms_compare -d webqsp --main <主模型的诊断目录> --other <对照模型的诊断目录>
结果写入 --out（默认是主模型诊断目录下的 compare_<对照目录名>）。
"""
import argparse
import os
import pickle

import numpy as np
import pandas as pd
import torch

from rakgr.analysis.chain_diagnostics import (
    ALL, ANCHORS, FORMS, FORM_CODE, GRID_LAM, MAIN_FORMS, PRIMARY, WEIGHTS, pick, selection_stability)
from rakgr.analysis.results import hop_group
from rakgr.chain.evaluate import paired_bootstrap

# （相容性来源, 形式, 名称）：与 chain_diagnostics.forms 里各方法的选择范围一致。
GROUPS = (('模型·稠密', MAIN_FORMS, '主方法'), ('模型·稠密', (FORMS[0],), '只给后继加支持度'),
          ('模型·稠密·无链长风险', MAIN_FORMS, '去掉链长风险'), ('并列支持', (FORMS[7],), '只用并列支持'),
          ('理想', MAIN_FORMS, '理想相容性'), ('查表', (FORMS[2],), '查表'), ('余弦', (FORMS[2],), '余弦'),
          ('不训练', (FORMS[2],), '不训练'))
HOPS = (('1', '一跳'), ('2', '两跳'), ('3+', '三跳及以上'))


def load(folder):
    """一个模型的形式比较结果：全部配置的表与逐题标记。前驱范围从表文件读回来是文字
    （100、300、全部），这里把数字转回整数，与前驱范围三个水平的写法一致。"""
    frame = pd.read_csv(os.path.join(folder, 'forms_all.csv'), encoding='utf-8-sig')
    frame['前驱范围'] = frame['前驱范围'].map(lambda v: ALL if v == ALL else int(v))
    with open(os.path.join(folder, 'flags.pkl'), 'rb') as f:
        flags = pickle.load(f)['flags']
    return frame, flags


def key_of(row):
    """表里一行对应的逐题标记的键（前驱范围「全部」对应 None）。"""
    return (row['相容性来源'], row['支持度'], row['形式'],
            None if row['前驱范围'] == ALL else int(row['前驱范围']), float(row['权重']))


def chosen(frame, source, forms):
    """某个来源在给定形式与原定权重网格内选出的配置，与 chain_diagnostics.forms 的选择一致；
    表里没有这个来源时返回 None。"""
    part = frame[(frame['相容性来源'] == source) & frame['形式'].isin(forms)
                 & frame['权重'].isin(GRID_LAM)]
    return None if part.empty else pick(part)


def describe(model, row):
    return {'模型': model, '形式': FORM_CODE[row['形式']], '支持度': row['支持度'],
            '前驱范围': row['前驱范围'], '权重': row['权重'],
            '证据链完整问题占比': row['全部'], PRIMARY: row[PRIMARY],
            '答案齐备救回': int(row['答案齐备救回']), '答案齐备破坏': int(row['答案齐备破坏'])}


def selected_table(frame_main, frame_other, name_main, name_other):
    """表①：每个比较项下两个模型各自选出的配置。"""
    rows = []
    for source, forms, label in GROUPS:
        for name, frame in ((name_main, frame_main), (name_other, frame_other)):
            row = chosen(frame, source, forms)
            if row is not None:
                rows.append({'比较项': label, **describe(name, row)})
    return pd.DataFrame(rows)


def grid_table(frame_main, frame_other, source, forms):
    """表②：逐个（形式、支持度、前驱范围），两个模型在权重网格内各自的最好值与逐权重比较的格数。"""
    rows = []
    for form in forms:
        for _, weight_name in WEIGHTS:
            for anchors in ANCHORS:
                label = ALL if anchors is None else anchors
                values = []
                for frame in (frame_main, frame_other):
                    part = frame[(frame['相容性来源'] == source) & (frame['形式'] == form)
                                 & (frame['支持度'] == weight_name) & (frame['前驱范围'] == label)
                                 & (frame['权重'].isin(GRID_LAM))]
                    values.append(part.set_index('权重')[PRIMARY])
                main, other = values
                if main.empty or other.empty:
                    # 有一方没比较过这个配置（例如旧的结果只有三种形式）就不比。
                    continue
                rows.append({'形式': FORM_CODE[form], '支持度': weight_name, '前驱范围': label,
                             '主模型最好': main.max(), '主模型权重': main.idxmax(),
                             '对照模型最好': other.max(), '对照模型权重': other.idxmax(),
                             '对照模型更高': int((other > main).sum()), '持平': int((other == main).sum()),
                             '对照模型更低': int((other < main).sum())})
    return pd.DataFrame(rows)


def paired_table(flags_main, flags_other, row_main, row_other, hops):
    """表③：两个模型各用自己选出的配置时的逐题比较。
    标记按（证据链完整, 答案证据齐备）取；没有可达答案的问题不进答案证据齐备的比较。"""
    a = np.array(flags_main[key_of(row_main)], dtype=float)
    b = np.array(flags_other[key_of(row_other)], dtype=float)
    if len(a) != len(hops) or len(b) != len(hops):
        raise ValueError(f'逐题标记数（{len(a)}、{len(b)}）与验证集题数（{len(hops)}）不一致')
    both = ~np.isnan(a[:, 1]) & ~np.isnan(b[:, 1])
    served, s_lo, s_hi = paired_bootstrap(a[:, 1][both], b[:, 1][both])
    complete, c_lo, c_hi = paired_bootstrap(a[:, 0], b[:, 0])
    row = {'主模型配置': f'{FORM_CODE[row_main["形式"]]}／{row_main["支持度"]}／前驱范围 {row_main["前驱范围"]}'
                      f'／权重 {row_main["权重"]:g}',
           '对照模型配置': f'{FORM_CODE[row_other["形式"]]}／{row_other["支持度"]}／前驱范围 {row_other["前驱范围"]}'
                         f'／权重 {row_other["权重"]:g}',
           '对照减主模型·答案证据齐备': served, '齐备区间下限': s_lo, '齐备区间上限': s_hi,
           '答案证据齐备题数': int(both.sum()),
           '对照减主模型·证据链完整': complete, '完整区间下限': c_lo, '完整区间上限': c_hi,
           '只有对照模型齐备': int(((b[:, 1] == 1) & (a[:, 1] == 0)).sum()),
           '只有主模型齐备': int(((a[:, 1] == 1) & (b[:, 1] == 0)).sum())}
    for hop, name in HOPS:
        mask = hops == hop
        if mask.any():
            row[f'{name}题数'] = int(mask.sum())
            row[f'{name}主模型齐备'] = np.nanmean(a[mask, 1])
            row[f'{name}对照模型齐备'] = np.nanmean(b[mask, 1])
            row[f'{name}主模型完整'] = a[mask, 0].mean()
            row[f'{name}对照模型完整'] = b[mask, 0].mean()
    return row


def validation_hops(dataset, data_dir='data_files'):
    """验证集逐题的跳数组：官方数据集在验证集上跳过没有路径的问题，形式比较再跳过没有关键三元组的问题。"""
    with open(os.path.join(data_dir, dataset, 'processed', 'val.pkl'), 'rb') as f:
        data = pickle.load(f)
    labels = torch.load(os.path.join(data_dir, dataset, 'triple_scores', 'val.pth'), weights_only=False)
    return np.array([hop_group(labels[s['id']]['max_path_length']) for s in data
                     if labels[s['id']]['max_path_length'] not in (None, 0)
                     and labels[s['id']]['triple_scores'].any()])


def stability(frame, flags, source, forms, resamples=1000, seed=0):
    """验证集上选择的稳定性：对验证集做有放回的重采样，每次按同样的规则（主统计量最高，并列时
    被破坏的题更少、权重更小、前驱范围更小）重新选配置，统计每个配置被选中的次数
    （重采样与并列规则在 chain_diagnostics.selection_stability 里）。
    返回按选中次数从多到少排的表（全部配置）。"""
    part = frame[(frame['相容性来源'] == source) & frame['形式'].isin(forms)
                 & frame['权重'].isin(GRID_LAM)]
    keys = [key_of(row) for _, row in part.iterrows()]
    served = np.array([[x[1] for x in flags[k]] for k in keys], dtype=float)
    broken = np.array([[(x[1] == 0) & (x[3] == 1) for x in flags[k]] for k in keys], dtype=float)
    tiebreak = list(zip(part['权重'].to_numpy(dtype=float),
                        part['前驱范围'].map({100: 0, 300: 1, ALL: 2}).to_numpy()))
    count = selection_stability(served, tiebreak, resamples, seed, broken=broken)
    part = part.assign(选中次数=count)
    return part.sort_values(['选中次数', PRIMARY], ascending=False).reset_index(drop=True)


def describe_stable(row):
    return {'形式': FORM_CODE[row['形式']], '支持度': row['支持度'], '前驱范围': row['前驱范围'],
            '权重': row['权重'], PRIMARY: row[PRIMARY], '选中次数': int(row['选中次数']),
            '证据链完整问题占比': row['全部']}


def compare(dataset, folder_main, folder_other, data_dir='data_files', resamples=1000, log=print):
    """比较两个模型，返回 (选出的配置, 主方法的网格对比, 主方法各用自己配置时的逐题配对, 选择的稳定性)。"""
    frame_main, flags_main = load(folder_main)
    frame_other, flags_other = load(folder_other)
    name_main, name_other = (os.path.basename(os.path.normpath(f)) for f in (folder_main, folder_other))
    hops = validation_hops(dataset, data_dir)
    selected = selected_table(frame_main, frame_other, name_main, name_other)
    grid = grid_table(frame_main, frame_other, '模型·稠密', MAIN_FORMS)
    paired = pd.DataFrame([paired_table(
        flags_main, flags_other,
        chosen(frame_main, '模型·稠密', MAIN_FORMS), chosen(frame_other, '模型·稠密', MAIN_FORMS), hops)])
    stable = []
    for name, frame, flags in ((name_main, frame_main, flags_main), (name_other, frame_other, flags_other)):
        table = stability(frame, flags, '模型·稠密', MAIN_FORMS, resamples)
        stable.append(pd.DataFrame([{'模型': name, **describe_stable(row)} for _, row in table.head(8).iterrows()]))
    stable = pd.concat(stable, ignore_index=True)
    log(f'验证集 {len(hops)} 题（' + '、'.join(f'{name} {int((hops == hop).sum())}' for hop, name in HOPS)
        + f'）；主模型 {name_main}，对照模型 {name_other}')
    return selected, grid, paired, stable


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='比较两个相容性模型在验证集上的重排序结果（纯 CPU）')
    parser.add_argument('-d', '--dataset', default='webqsp')
    parser.add_argument('--main', required=True, help='主模型的诊断目录（含 forms_all.csv 与 flags.pkl）')
    parser.add_argument('--other', required=True, help='对照模型的诊断目录')
    parser.add_argument('--out', help='输出目录，默认是主模型诊断目录下的 compare_<对照目录名>')
    parser.add_argument('--data-dir', default='data_files')
    parser.add_argument('--resamples', type=int, default=1000, help='选择稳定性里重采样的次数')
    args = parser.parse_args()
    out = args.out or os.path.join(
        args.main, 'compare_' + os.path.basename(os.path.normpath(args.other)))
    os.makedirs(out, exist_ok=True)
    selected, grid, paired, stable = compare(args.dataset, args.main, args.other, args.data_dir, args.resamples)
    for name, table in (('selected', selected), ('grid', grid), ('paired', paired), ('stability', stable)):
        table.to_csv(os.path.join(out, f'compare_{name}.csv'), index=False, encoding='utf-8-sig')
    pd.set_option('display.unicode.east_asian_width', True)
    for title, table in (('两个模型各自选出的配置', selected), ('主方法的网格对比', grid),
                         ('主方法各用自己配置时的逐题配对', paired),
                         (f'验证集上选择的稳定性（{args.resamples} 次重采样里各配置被选中的次数，前八名）', stable)):
        print()
        print(f'== {title}')
        print(table.round(4).to_string(index=False))
