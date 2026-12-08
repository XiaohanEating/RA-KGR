"""链长风险汇总函数的检查：合成分数与标签，核对 AUC、区间、分箱校准与布里尔分数。纯 CPU。

运行（. 下）：PYTHONUTF8=1 PYTHONPATH=src python tests/test_gate_quality.py
"""
import os
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))

from rakgr.analysis import gate_quality as gq  # noqa: E402


class GateQualityTest(unittest.TestCase):
    def setUp(self):
        # 10 道题：前 5 道一跳、风险 0.1 到 0.3；后 5 道两跳及以上、风险 0.6 到 0.9（第 6 题与第 5 题并列）
        self.frame = pd.DataFrame({'问题': [f'q{i}' for i in range(10)],
                                   '跳数': [1] * 5 + [2, 2, 2, 3, 2],
                                   '链长风险': [0.1, 0.2, 0.3, 0.3, 0.3, 0.3, 0.6, 0.7, 0.8, 0.9]})

    def test_auc_counts_ties_as_half(self):
        score, label = self.frame['链长风险'].to_numpy(), (self.frame['跳数'] >= 2).astype(int).to_numpy()
        # 25 对里：读数 0.3 的那道两跳题对三道读数 0.3 的一跳题并列，记 1.5 分；其余 22 对全部排序正确
        expected = (22 + 1.5) / 25
        self.assertAlmostEqual(gq.auc(score, label), expected)
        self.assertTrue(np.isnan(gq.auc([0.5, 0.5], [1, 1])))  # 没有负例

    def test_summary(self):
        summary = gq.summarize(self.frame)
        self.assertEqual((summary['题数'], summary['两跳及以上']), (10, 5))
        self.assertLessEqual(summary['auc区间'][0], summary['auc'])
        self.assertLessEqual(summary['auc'], summary['auc区间'][1])
        self.assertAlmostEqual(summary['布里尔分数'], float(np.mean((self.frame['链长风险'] - (self.frame['跳数'] >= 2)) ** 2)))
        # 等题数分箱：(0.1, 0.2) (0.3, 0.3) (0.3, 0.3) (0.3, 0.6) → 依次是 0、0、0.5、1.0、1.0
        self.assertEqual([row['题数'] for row in summary['校准']], [2, 2, 2, 2, 2])
        self.assertEqual([row['两跳及以上占比'] for row in summary['校准']], [0.0, 0.0, 0.5, 1.0, 1.0])

    def test_validation_frame(self):
        import tempfile

        self.assertTrue(gq.validation_frame(os.path.join(os.path.dirname(__file__), 'no_such_root')).empty)
        with tempfile.TemporaryDirectory() as tmp:
            folder = os.path.join(tmp, 'results', 'phase3', 'diagnostics', 'webqsp')
            os.makedirs(folder)
            pd.DataFrame({'问题': ['a', 'b'], '跳数组': ['1', '2'], '链长风险': ['0.1', '0.9'],
                          '相邻对': [10, 20]}).to_csv(os.path.join(folder, 'questions.csv'), index=False,
                                                        encoding='utf-8-sig')
            frame = gq.validation_frame(tmp, 'webqsp')
        self.assertEqual(list(frame.columns), gq.COLUMNS)
        self.assertEqual(frame['跳数'].tolist(), [1, 2])
        self.assertAlmostEqual(frame['链长风险'].tolist()[1], 0.9)
        # 字典的迭代器也能整表（每一列都要读到全部行）
        rows = gq.frame_of(iter([{'问题': 'a', '跳数': '1', '链长风险': '0.2'}]))
        self.assertEqual((len(rows), rows['跳数'][0]), (1, 1))


if __name__ == '__main__':
    unittest.main(verbosity=2)
