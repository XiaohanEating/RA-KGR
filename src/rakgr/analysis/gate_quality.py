"""链长风险的判别力与校准：一道题的最短推理链需要两跳及以上时，风险读数有多准。

测试集上的逐题风险要占显卡（基础检索器的前向），经 scripts/heavy.sh 运行；汇总是纯 CPU。
只做描述统计：不在这里选配置，也不改任何读数。WebQSP 验证集的逐题风险已经写在
diagnostics/webqsp/questions.csv 里，直接汇总。

在 SubgraphRAG-main/retrieve 目录下运行（逐题风险）：
    python -m rakgr.analysis.gate_quality -d webqsp --checkpoint webqsp_Dec01-16-34-40/cpt.pth \\
        --model results/phase3/webqsp --out results/phase3/webqsp/test/gate_quality.csv
汇总（任意目录，纯 CPU）：
    python -m rakgr.analysis.gate_quality --summarize <逐题 CSV> --json <汇总 JSON>
逐题 CSV 的列：问题、跳数（最短路径的跳数）、链长风险。
"""
import argparse
import json
import os
import pickle

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata

COLUMNS = ['问题', '跳数', '链长风险']
N_BOOT = 1000


def auc(score, label):
    """秩和法 AUC：两跳及以上的题的风险读数高于一跳题的概率（并列记半分）。没有正例或没有负例时为 nan。"""
    score, label = np.asarray(score, dtype=float), np.asarray(label, dtype=int)
    positive, negative = label == 1, label == 0
    n_positive, n_negative = int(positive.sum()), int(negative.sum())
    if not n_positive or not n_negative:
        return float('nan')
    rank = rankdata(score)
    return float((rank[positive].sum() - n_positive * (n_positive + 1) / 2) / (n_positive * n_negative))


def auc_interval(score, label, n_boot=N_BOOT, seed=0):
    """对题重抽样的 95% 自助区间。"""
    rng = np.random.default_rng(seed)
    score, label = np.asarray(score, dtype=float), np.asarray(label, dtype=int)
    boots = []
    for _ in range(n_boot):
        index = rng.integers(0, len(score), len(score))
        value = auc(score[index], label[index])
        if value == value:
            boots.append(value)
    return [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]


def calibration(frame, bins=5):
    """按风险从低到高把题等分成几箱：每箱的风险均值与实际两跳及以上占比。"""
    order = np.argsort(frame['链长风险'].to_numpy(dtype=float), kind='stable')
    rows = []
    for chunk in np.array_split(order, bins):
        part = frame.iloc[chunk]
        rows.append({'链长风险': float(part['链长风险'].mean()),
                     '两跳及以上占比': float((part['跳数'] >= 2).mean()), '题数': int(len(part))})
    return rows


def summarize(frame):
    """题数、AUC 与 95% 自助区间、布里尔分数、分箱校准。"""
    score = frame['链长风险'].to_numpy(dtype=float)
    label = (frame['跳数'].to_numpy() >= 2).astype(int)
    return {'题数': int(len(frame)), '两跳及以上': int(label.sum()), 'auc': auc(score, label),
            'auc区间': auc_interval(score, label),
            '布里尔分数': float(np.mean((score - label) ** 2)), '校准': calibration(frame)}


@torch.no_grad()
def compute(dataset, checkpoint, model_dir, out, device_name='cuda:0', log=print):
    """测试集上每道有路径的题的链长风险，写成逐题 CSV，返回表。"""
    from src.config.retriever import load_yaml

    from rakgr.chain.data import QuestionProvider
    from rakgr.chain.model import ChainLengthGate
    from rakgr.resources import enter

    config = load_yaml(f'configs/retriever/{dataset}.yaml')
    device = torch.device(device_name)
    enter(f'gate_quality {dataset}', 3. if device.type == 'cuda' else None, log=log)
    with open(os.path.join(model_dir, 'gate.pkl'), 'rb') as f:
        gate = pickle.load(f)
    test = QuestionProvider(config, 'test', checkpoint, device)
    rows, skipped = [], 0
    for index in range(len(test)):
        question = test.get(index)
        if question['max_path_length'] in (None, 0):
            skipped += 1  # 主题实体到答案没有路径的题，「两跳及以上」没有定义
            continue
        risk = float(gate(ChainLengthGate.features(
            question['q_emb'], question['scores'], question['num_topic'], gate.anchors))[0])
        rows.append({'问题': question['id'], '跳数': int(question['max_path_length']), '链长风险': risk})
    frame = pd.DataFrame(rows, columns=COLUMNS)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    frame.to_csv(out, index=False, encoding='utf-8-sig')
    log(f'{dataset}：{len(frame)} 题有路径（跳过没有路径的 {skipped} 题），逐题风险写入 {out}')
    return frame


def frame_of(rows):
    """把逐题读数（字典的列表或迭代器，值可以是字符串，例如 csv.DictReader 读出的行）整成汇总用的表。"""
    rows = list(rows)
    return pd.DataFrame({'问题': [str(row['问题']) for row in rows],
                         '跳数': [int(row['跳数']) for row in rows],
                         '链长风险': [float(row['链长风险']) for row in rows]})[COLUMNS]


def validation_frame(root, dataset='webqsp'):
    """验证集上的逐题风险（chain_diagnostics 写出的 questions.csv）；没有时返回空表。"""
    path = os.path.join(root, 'results', 'phase3', 'diagnostics', dataset, 'questions.csv')
    if not os.path.exists(path):
        return pd.DataFrame(columns=COLUMNS)
    frame = pd.read_csv(path, encoding='utf-8-sig')
    return frame_of({'问题': row['问题'], '跳数': row['跳数组'], '链长风险': row['链长风险']}
                    for row in frame.to_dict('records'))


def main():
    parser = argparse.ArgumentParser(description='链长风险的判别力与校准')
    parser.add_argument('-d', '--dataset', default='webqsp')
    parser.add_argument('--checkpoint', help='基础检索器的检查点（算测试集的逐题风险时给）')
    parser.add_argument('--model', help='模型目录（含 gate.pkl）')
    parser.add_argument('--out', help='逐题风险写成这个 CSV')
    parser.add_argument('--summarize', help='改为汇总这个逐题 CSV（纯 CPU）')
    parser.add_argument('--json', help='汇总写成这个 JSON')
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if args.summarize:
        summary = summarize(pd.read_csv(args.summarize, encoding='utf-8-sig'))
        text = json.dumps(summary, ensure_ascii=False, indent=1)
        print(text)
        if args.json:
            with open(args.json, 'w', encoding='utf-8') as f:
                f.write(text + '\n')
        return
    if not (args.checkpoint and args.model and args.out):
        parser.error('算逐题风险要给 --checkpoint、--model、--out；汇总要给 --summarize')
    compute(args.dataset, args.checkpoint, args.model, args.out, args.device)


if __name__ == '__main__':
    main()
