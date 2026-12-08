"""证据链检索的命令行入口。必须在 SubgraphRAG 的 retrieve 目录下运行，
并把该目录与本项目的 src 加入模块搜索路径（scripts/chain_phase3.sh 负责这两件事）。

    python -m rakgr.chain.run train -d webqsp --checkpoint webqsp_Dec01-16-34-40/cpt.pth --out results/phase3/webqsp
    python -m rakgr.analysis.chain_diagnostics --forms -d webqsp ...   （验证集上选择配置）
    python -m rakgr.chain.run evaluate -d webqsp --checkpoint ... --model results/phase3/webqsp
    python -m rakgr.chain.run table -d cwq     （建立关系转移查表的缓存，单独一个进程，纯 CPU）
"""
import argparse
import sys
import time

from rakgr.chain import evaluate as evaluate_module
from rakgr.chain import train as train_module
from rakgr.resources import enter

# 本进程的显存分配上限：训练与评价的实际峰值在 1GB 以内，超过 3GB 说明有失控的分配，
# 让它直接报显存不足，而不是溢出到系统内存。
GPU_BUDGET_GB = 3.


def main():
    parser = argparse.ArgumentParser(description='证据链检索（RA-KGR）')
    parser.add_argument('command', choices=['train', 'evaluate', 'table'])
    parser.add_argument('-d', '--dataset', required=True, choices=['webqsp', 'cwq'])
    parser.add_argument('--checkpoint', required=True, help='自训练的 SubgraphRAG 检查点')
    parser.add_argument('--out', default='results/phase3', help='训练输出目录')
    parser.add_argument('--model', help='评价时读取的模型目录，默认为 --out/<数据集>')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--patience', type=int, default=3)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--questions-per-epoch', type=int, default=0,
                        help='每个回合随机抽取的训练问题数，0 表示全部')
    parser.add_argument('--val-sample', type=int, default=0,
                        help='训练时每个回合的验证在固定随机子集上做的题数，0 表示验证集全量')
    parser.add_argument('--gate-sample', type=int, default=0,
                        help='链长风险（逻辑回归）在训练集的固定随机子集上拟合的题数，0 表示训练集全量')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--loss', default='listwise', choices=['bce', 'listwise'])
    parser.add_argument('--neighborhood', action='store_true',
                        help='相容性模型的输入接上邻域摘要（中间节点相邻边的关系与实体文本）')
    parser.add_argument('--limit', type=int, default=0, help='评价时只跑前几题（冒烟检查）')
    parser.add_argument('--start', type=int, default=0, help='评价时从第几题开始（定向冒烟检查）')
    parser.add_argument('--resume', action='store_true', help='全量评价从断点续算')
    parser.add_argument('--without', default='',
                        help='评价时不跑的方法，逗号分隔（例如 untrained,cosine）；验证集上它们的配置照常选出')
    args = parser.parse_args()

    def log(message):
        print(f'[{time.strftime("%H:%M:%S")}] {message}', flush=True)

    enter(f'rakgr.chain.run {args.command} {args.dataset}', GPU_BUDGET_GB, log=log)
    if args.command == 'train':
        train_module.train(args, log=log)
    elif args.command == 'table':
        evaluate_module.build_transition_table(args.dataset, log=log)
    else:
        args.model = args.model or f'{args.out}/{args.dataset}'
        args.out = f'{args.model}/test'
        evaluate_module.evaluate(args, log=log)


if __name__ == '__main__':
    main()
