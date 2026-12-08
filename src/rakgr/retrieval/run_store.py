"""为 CWQ 建立全局嵌入表：官方预处理 → 去重文本索引 → 逐片编码。

用法（在 SubgraphRAG-main/retrieve 下运行）：
    python -m rakgr.embed.run_store -d cwq
"""
import argparse

import torch

from datasets import load_dataset

from rakgr.embed.gte import BatchedGTE
from rakgr.embed import store
from rakgr.resources import enter, wait_for_resources
from rakgr.runtime import GTE_PAPER_REVISION, GTE_REPO

DATASET_REPOS = {'webqsp': 'ml1996/webqsp', 'cwq': 'rmanluo/RoG-cwq'}
HF_SPLIT = {'train': 'train', 'val': 'validation', 'test': 'test'}
MIN_RAM_GB, MIN_GPU_GB = 8., 0.


def main(args):
    enter('rakgr.embed.run_store', gpu_budget_gb=5.)
    from src.dataset.emb import EmbInferDataset

    with open(f'configs/emb/gte-large-en-v1.5/{args.dataset}.yaml', encoding='utf-8') as f:
        entity_identifier_file = [
            line.split(':', 1)[1].strip().strip("'")
            for line in f if line.startswith('entity_identifier_file')][0]
    with open(entity_identifier_file, encoding='utf-8') as f:
        entity_identifiers = set(line.strip() for line in f)

    # 与官方 emb.py 相同的预处理与跳过规则。
    save_dir = f'data_files/{args.dataset}/processed'
    import os
    os.makedirs(save_dir, exist_ok=True)
    for split in ['test', 'val', 'train']:
        is_test = split == 'test'
        EmbInferDataset(
            load_dataset(DATASET_REPOS[args.dataset], split=HF_SPLIT[split]),
            entity_identifiers,
            os.path.join(save_dir, f'{split}.pkl'),
            skip_no_topic=not is_test, skip_no_ans=not is_test)

    encoder = BatchedGTE(torch.device('cuda:0'), GTE_REPO, GTE_PAPER_REVISION,
                         token_budget=50000)
    wait = lambda: wait_for_resources(MIN_RAM_GB, MIN_GPU_GB)
    wait()
    texts = store.build_index('data_files', args.dataset, ['train', 'val', 'test'],
                              encoder.tokenizer)
    print(f'去重文本数 {len(texts)}', flush=True)
    store.embed_index('data_files', args.dataset, encoder, wait)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='建立全局嵌入表')
    parser.add_argument('-d', '--dataset', required=True, choices=list(DATASET_REPOS))
    main(parser.parse_args())
