"""测试集结果出表工具的检查（纯 CPU）：用合成的目录分别模拟现在的评价输出（长表，两个统计量都有）
与旧的评价输出（只有严格口径，两个统计量在重算结果里），核对两种目录得到同一张表，
并核对取值与列的顺序。在 . 下运行：PYTHONPATH=src python tests/test_chain_report.py
"""
import os
import sys
import tempfile

import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'src'))

from rakgr.analysis import chain_report as cr  # noqa: E402

HOPS = ('全部', '1', '2')
KS = (50, 100)
METHODS = ('base', 'rakgr')


def values(method, k):
    """两个统计量在各个跳数组下的取值：方法 rakgr 比 base 高 0.1，K 越大越高。"""
    return {(stat, hop): base + 0.1 * (method == 'rakgr') + 0.002 * k
            for stat, base in zip(cr.STATS, (0.5, 0.7)) for hop in HOPS}


def differences(k):
    """两个统计量的（差, 下限, 上限），一跳题、两跳题与全部题相同。"""
    return {cr.STATS[0]: (0.1 + 0.002 * k, 0.05, 0.15), cr.STATS[1]: (0.2 + 0.002 * k, 0.1, 0.3)}


def write(frame, folder, name):
    frame.to_csv(os.path.join(folder, name), index=False, encoding='utf-8-sig')


def build(folder, modern):
    """两个方法（base、rakgr）、两个 K 的合成目录。modern 为真时写现在的评价输出，否则写旧输出加重算结果。"""
    if modern:
        rows = []
        for m in METHODS:
            for k in KS:
                for h in HOPS:
                    value = values(m, k)
                    rows.append({'方法': m, 'K': k, '跳数组': h, '问题数': 1000,
                                 **{stat: value[(stat, h)] for stat in cr.STATS}})
        write(pd.DataFrame(rows), folder, 'summary.csv')
        rows = []
        for m in METHODS:
            for h in HOPS:
                row = {'方法': m, '跳数组': h, '问题数': 7}
                for stat in cr.STATS:
                    for column, value in zip(cr.DIFF[stat], differences(100)[stat]):
                        row[column] = value if m == 'rakgr' else 0.
                rows.append(row)
        write(pd.DataFrame(rows), folder, 'paired_bootstrap.csv')
    else:
        write(pd.DataFrame([{'方法': m, 'K': k, '跳数组': h, '问题数': 1000, cr.STATS[0]: values(m, k)[(cr.STATS[0], h)]}
                            for m in METHODS for k in KS for h in HOPS]), folder, 'summary.csv')
        write(pd.DataFrame([{'方法': m, 'K': k, '问题数': 1000,
                             **{cr.RESCORED[stat][h][0]: values(m, k)[(stat, h)]
                                for stat in cr.STATS for h in HOPS}} for m in METHODS for k in KS]),
              folder, 'rescore_summary.csv')
        write(pd.DataFrame([{'方法': m, '跳数组': h, '问题数': 7,
                             **{column: (differences(100)[cr.STATS[0]][i] if m == 'rakgr' else 0.)
                                for i, column in enumerate(cr.DIFF[cr.STATS[0]])}}
                            for m in METHODS for h in HOPS]), folder, 'paired_bootstrap.csv')
        rows = []
        for m in METHODS:
            for k in KS:
                row = {'方法': m, 'K': k, '问题数': 7}
                for stat in cr.STATS:
                    for h in HOPS:
                        for column, value in zip(cr.RESCORED[stat][h][1:], differences(k)[stat]):
                            row[column] = value if m == 'rakgr' else 0.
                rows.append(row)
        write(pd.DataFrame(rows), folder, 'rescore_paired_bootstrap.csv')
    for m in METHODS:
        with open(os.path.join(folder, f'official_eval_{m}.txt'), 'w', encoding='utf-8') as f:
            f.write('  K  ans_recall  sp  gpt\n 50  0.900  0.800  0.700\n100  0.950  0.880  0.860\n')


def test_both_layouts_agree():
    with tempfile.TemporaryDirectory() as root:
        new, old = os.path.join(root, 'new'), os.path.join(root, 'old')
        os.makedirs(new), os.makedirs(old)
        build(new, True), build(old, False)
        pd.testing.assert_frame_equal(cr.table(new), cr.table(old))
        pd.testing.assert_frame_equal(cr.intervals(new), cr.intervals(old))


def test_values_and_column_order():
    with tempfile.TemporaryDirectory() as root:
        build(root, True)
        frame = cr.table(root)
        assert list(frame.columns) == cr.TABLE_COLUMNS
        assert list(frame['K']) == [50, 50, 100, 100] and list(frame['方法']) == ['base', 'rakgr', 'base', 'rakgr']
        assert frame['答案实体召回率'].tolist() == [0.9, 0.9, 0.95, 0.95]
        near = lambda a, b: abs(a - b) < 1e-9  # noqa: E731
        assert near(frame.loc[1, cr.label(cr.STATS[0], '2')], 0.7)          # rakgr、K=50：0.5 + 0.1 + 0.1
        assert near(frame.loc[1, cr.label(cr.STATS[1], '全部')], 0.9)       # rakgr、K=50：0.7 + 0.1 + 0.1
        assert near(frame.loc[0, cr.label(cr.STATS[1], '全部')], 0.8)       # base、K=50：0.7 + 0.1
        ci = cr.intervals(root)
        assert list(ci.columns) == cr.INTERVAL_COLUMNS
        row = ci[ci['方法'] == 'rakgr'].iloc[0]
        # K=100：证据链完整的差 0.1 + 0.2，答案证据齐备的差 0.2 + 0.2；区间按合成时给定的数。
        assert near(row['答案证据齐备问题占比的差'], 0.4) and near(row['一跳题答案证据齐备问题占比的差'], 0.4)
        assert near(row['证据链完整问题占比的差'], 0.3) and near(row['两跳题证据链完整问题占比区间上限'], 0.15)


if __name__ == '__main__':
    for name, check in list(globals().items()):
        if name.startswith('test_') and callable(check):
            check()
            print(f'通过：{name}')
    print('全部通过')
