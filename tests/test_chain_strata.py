"""检索结果分层对照与两两配对的检查：合成两份检索结果，核对分层、配对差与救回破坏题数。纯 CPU。

运行（. 下）：PYTHONUTF8=1 PYTHONPATH=src python tests/test_chain_strata.py
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))

from rakgr.analysis import chain_strata as cs  # noqa: E402


def marks(mapping):
    """{题号: (证据链完整, 答案证据齐备)}。"""
    return dict(mapping)


class ChainStrataTest(unittest.TestCase):
    def test_pair_counts_and_interval(self):
        # 甲乙各 8 题：乙救回 3 题、破坏 1 题，其余 4 题相同 → 差 +0.25
        left = marks({f'q{i}': (1.0, 1.0) for i in range(4)})
        left |= {f'r{i}': (0.0, 0.0) for i in range(3)}
        left |= {'b0': (1.0, 1.0)}
        right = marks({f'q{i}': (1.0, 1.0) for i in range(4)})
        right |= {f'r{i}': (1.0, 1.0) for i in range(3)}
        right |= {'b0': (0.0, 0.0)}
        ids = sorted(left)
        r = cs._pair(ids, left, right, 1)
        self.assertEqual((r['n'], r['rescued'], r['broken']), (8, 3, 1))
        self.assertAlmostEqual(r['diff'], 0.25)
        self.assertAlmostEqual(r['left'], 0.625)
        self.assertAlmostEqual(r['right'], 0.875)
        self.assertLessEqual(r['lo'], r['diff'])
        self.assertGreaterEqual(r['hi'], r['diff'])
        # 证据链完整那一列同样成立
        c = cs._pair(ids, left, right, 0)
        self.assertAlmostEqual(c['diff'], 0.25)

    def test_pair_skips_undefined(self):
        # 答案证据齐备对没有可达答案的题没有定义（None），这些题不进分母
        left = marks({'a': (1.0, 1.0), 'b': (0.0, None), 'c': (0.0, 0.0)})
        right = marks({'a': (1.0, 1.0), 'b': (1.0, None), 'c': (1.0, 1.0)})
        r = cs._pair(sorted(left), left, right, 1)
        self.assertEqual(r['n'], 2)
        self.assertAlmostEqual(r['diff'], 0.5)
        c = cs._pair(sorted(left), left, right, 0)
        self.assertEqual(c['n'], 3)  # 证据链完整对这三题都有定义
        self.assertAlmostEqual(c['diff'], 2 / 3)

    def test_strata_definitions(self):
        # 分层依据按物理条件写死：跳数取评价里的分组，主题实体个数取预处理文件里的个数
        q1 = {'hops': '1'}
        q3 = {'hops': '3+'}
        self.assertTrue(cs.HOP_STRATA[0][1](q1, 1))
        self.assertFalse(cs.HOP_STRATA[0][1](q3, 1))
        self.assertTrue(cs.HOP_STRATA[2][1](q3, 2))
        self.assertTrue(cs.TOPIC_STRATA[0][1](q1, 1))
        self.assertTrue(cs.TOPIC_STRATA[1][1](q1, 2))
        self.assertFalse(cs.TOPIC_STRATA[1][1](q1, 1))
        self.assertEqual([name for name, _ in cs.HOP_STRATA], ['一跳', '两跳', '三跳及以上'])

    def test_ordered_follows_evaluation_order(self):
        # 自助抽样抽的是位置，同一批题换个顺序会得到不同的区间，所以要沿用评价时的题目顺序
        order = ['c', 'a', 'b']
        self.assertEqual(cs.ordered({'a', 'b', 'c'}, order), ['c', 'a', 'b'])
        self.assertEqual(cs.ordered({'b', 'x'}, order), ['b', 'x'])  # 不在顺序里的排在最后


if __name__ == '__main__':
    unittest.main(verbosity=2)
