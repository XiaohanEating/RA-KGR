"""在检索结果上运行遗漏分析，各表写入 results/phase2/<数据集>/。

用法：
    python -m rakgr.analysis.run -d webqsp -p <检索结果.pth> [-o results/phase2]
"""
import argparse
import os

import pandas as pd

from rakgr.analysis import omission
from rakgr.analysis.results import load_retrieval_results

K_LIST = (50, 100, 200, 400)


def run(dataset, results_path, out_root):
    questions = load_retrieval_results(results_path)
    out_dir = os.path.join(out_root, dataset)
    os.makedirs(out_dir, exist_ok=True)

    summary = pd.Series({
        '有问题数': len(questions),
        **{f'跳数组 {g} 的问题数': sum(q['group'] == g for q in questions)
           for g in ['1', '2', '3+', 'no_path']},
        '候选三元组总数': sum(len(q['ranked']) for q in questions),
        '关键三元组总数': sum(len(q['targets']) for q in questions),
        '关键三元组不在排序列表中的个数': sum(q['targets_unranked'] for q in questions),
    })

    tables = {
        'recall_by_hops': omission.table_recall_by_hops(questions, K_LIST),
        'chain_completeness': omission.table_chain_completeness(questions, K_LIST),
        'position_recall': omission.table_position_recall(questions, K_LIST),
        'headroom': omission.table_headroom(questions, K_LIST),
    }
    tables['redundancy'], tables['redundancy_vs_incompleteness'] = \
        omission.table_redundancy(questions, K_LIST)

    rows = omission.target_rows(questions, k=100)
    feature_names = [
        '连接主题实体', '头实体度', '尾实体度', '关系在子图中的频次',
        '同头同关系三元组数', '同尾同关系三元组数', '存在反向边']
    tables['miss_by_position'] = omission.miss_rate_by_position(rows)
    tables['risk_auc'], tables['risk_coefficients'] = \
        omission.risk_estimability(rows, feature_names)

    for name, table in tables.items():
        table.to_csv(os.path.join(out_dir, f'{name}.csv'), index=True, encoding='utf-8-sig')
    for name, table in [('summary', summary)] + list(tables.items()):
        print(f'\n== {name}')
        print(table.round(3).to_string())
    return tables


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='关键三元组遗漏分析')
    parser.add_argument('-d', '--dataset', required=True)
    parser.add_argument('-p', '--results', required=True, help='检索结果 .pth 路径')
    parser.add_argument('-o', '--out', default='results/phase2')
    args = parser.parse_args()
    run(args.dataset, args.results, args.out)
