"""分批、可断点续算的问题、实体与关系嵌入计算。

与官方 emb.py 的数据流程完全一致（同一数据集、同一 EmbInferDataset 处理、同一
编码器、同一 L2 归一化），输出写入官方目录 data_files/<数据集>/emb/gte-large-en-v1.5/
<划分>.pth，官方训练与推理入口直接读取。差别只在三点：文本分批送入模型；每个样本
算完即写入部分结果文件，中断后从中断处续算；每个样本之前检查可用内存与显存。

用法（在 SubgraphRAG-main/retrieve 下运行）：
    python -m rakgr.embed.run -d webqsp [--splits train val test]
"""
import argparse
import os
import time

import torch
from datasets import load_dataset

from rakgr.embed.gte import BatchedGTE
from rakgr.resources import enter, wait_for_resources
from rakgr.runtime import GTE_PAPER_REVISION, GTE_REPO

DATASET_REPOS = {'webqsp': 'ml1996/webqsp', 'cwq': 'rmanluo/RoG-cwq'}
SAVE_EVERY = 20
EMB_SIZE = 1024
# 模型加载后约占 2.2GB 显存（含运算上下文）。每批词元预算 5 万时，额外峰值约 0.3GB。
# Windows 的显示驱动下，不同进程读到的空闲显存互不一致（后台进程读到 0.0GB 时，
# 新进程读到 6.6GB），显存不设保护线，由 BatchedGTE 捕获显存不足后等待重试。
MIN_RAM_GB = 8.
MIN_GPU_GB = 0.


def _save(obj, path):
    tmp = path + '.tmp'
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _embed_split(subset, encoder, emb_dir, split):
    """逐样本编码，按分片落盘；中断后跳过已写完的分片，最后合并为官方文件名。"""
    path = os.path.join(emb_dir, f'{split}.pth')
    if os.path.exists(path):
        print(f'已存在，跳过: {path}')
        return
    shard_dir = os.path.join(emb_dir, f'{split}_shards')
    os.makedirs(shard_dir, exist_ok=True)
    num_shards = (len(subset) + SAVE_EVERY - 1) // SAVE_EVERY

    for shard in range(num_shards):
        shard_path = os.path.join(shard_dir, f'{shard:05d}.pth')
        if os.path.exists(shard_path):
            continue
        chunk = {}
        for i in range(shard * SAVE_EVERY, min((shard + 1) * SAVE_EVERY, len(subset))):
            id_, q_text, text_entity_list, relation_list = subset[i]
            wait_for_resources(MIN_RAM_GB, MIN_GPU_GB)
            chunk[id_] = {
                'q_emb': encoder.embed([q_text]),
                'entity_embs': encoder.embed(text_entity_list),
                'relation_embs': encoder.embed(relation_list),
            }
            encoder.release()
        _save(chunk, shard_path)

    result = {}
    for shard in range(num_shards):
        result.update(torch.load(
            os.path.join(shard_dir, f'{shard:05d}.pth'), weights_only=True))
    # 合并前核对：三组嵌入都必须是二维张量且维度正确；测试集允许出现没有文本实体
    # 或没有关系的问题（官方流程不跳过），对应的嵌入行数为 0。
    for id_, emb in result.items():
        for key in ('q_emb', 'entity_embs', 'relation_embs'):
            value = emb[key]
            assert torch.is_tensor(value) and value.dim() == 2 \
                and value.shape[1] == EMB_SIZE, (id_, key)
        assert emb['q_emb'].shape[0] == 1, id_
    assert len(result) == len(subset), (len(result), len(subset))
    _save(result, path)
    for shard in range(num_shards):
        os.remove(os.path.join(shard_dir, f'{shard:05d}.pth'))
    os.rmdir(shard_dir)


def main(args):
    enter('rakgr.embed.run', gpu_budget_gb=5.)
    repo = DATASET_REPOS[args.dataset]
    # 官方文件名用 val，数据集划分名为 validation。
    hf_split = {'train': 'train', 'val': 'validation', 'test': 'test'}
    sets = {split: load_dataset(repo, split=hf_split[split]) for split in args.splits}

    config_dir = 'configs/emb/gte-large-en-v1.5'
    with open(os.path.join(config_dir, f'{args.dataset}.yaml'), encoding='utf-8') as f:
        entity_identifier_file = [
            line.split(':', 1)[1].strip().strip("'")
            for line in f if line.startswith('entity_identifier_file')][0]
    with open(entity_identifier_file, encoding='utf-8') as f:
        entity_identifiers = set(line.strip() for line in f)

    # 与官方 emb.py 相同：训练与验证划分跳过图中没有主题实体或答案实体的样本，
    # 测试划分不跳过。
    from src.dataset.emb import EmbInferDataset
    save_dir = f'data_files/{args.dataset}/processed'
    os.makedirs(save_dir, exist_ok=True)
    for split, raw in sets.items():
        is_test = split == 'test'
        subset = EmbInferDataset(
            raw, entity_identifiers,
            os.path.join(save_dir, f'{split}.pkl'),
            skip_no_topic=not is_test, skip_no_ans=not is_test)

        encoder = BatchedGTE(
            torch.device('cuda:0'), GTE_REPO, GTE_PAPER_REVISION,
            token_budget=args.token_budget)
        emb_dir = f'data_files/{args.dataset}/emb/gte-large-en-v1.5'
        os.makedirs(emb_dir, exist_ok=True)
        start = time.time()
        _embed_split(subset, encoder, emb_dir, split)
        print(f'{split} 完成，用时 {time.time() - start:.0f} 秒')
        del encoder
        torch.cuda.empty_cache()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='分批嵌入计算')
    parser.add_argument('-d', '--dataset', required=True, choices=list(DATASET_REPOS))
    parser.add_argument('--splits', nargs='+', default=['val', 'test', 'train'])
    parser.add_argument('--token-budget', type=int, default=50000,
                        help='每批「条数乘补齐后长度」的上限')
    main(parser.parse_args())
