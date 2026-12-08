"""跨问题去重的全局嵌入表。

同一实体文本或关系文本在很多问题的子图里重复出现，逐样本保存嵌入会把同一段文本
的向量存很多份（CWQ 逐样本保存约 220GB）。这里把全部问题、实体文本、关系文本去重
后只编码一次，存成一张 [文本数, 维度] 的表；样本只保存行号，使用时按行号取向量。
向量与逐样本编码完全相同（同一条文本、同一模型、同一 L2 归一化）。

目录结构：data_files/<数据集>/emb_store/
    texts.json            按词元数从短到长排序的去重文本列表，行号即下标
    shard_00000.pt ...   每片若干行的向量，全部算完后合并为 embeddings.npy
    embeddings.npy       [文本数, 维度] 的 float32 数组（原始格式）；EmbeddingStore 启动时整表读进内存
"""
import json
import os
import time

import numpy as np
import torch

TEXTS_PER_SHARD = 5000


def store_dir(data_dir, dataset):
    return os.path.join(data_dir, dataset, 'emb_store')


def _processed_texts(data_dir, dataset, splits):
    import pickle

    texts = set()
    for split in splits:
        with open(os.path.join(data_dir, dataset, 'processed', f'{split}.pkl'), 'rb') as f:
            for sample in pickle.load(f):
                texts.add(sample['question'])
                texts.update(sample['text_entity_list'])
                texts.update(sample['relation_list'])
    return sorted(texts)


def build_index(data_dir, dataset, splits, tokenizer):
    """收集去重文本并按词元数排序，使相邻文本长度相近、分批时补齐最少。"""
    path = store_dir(data_dir, dataset)
    os.makedirs(path, exist_ok=True)
    text_file = os.path.join(path, 'texts.json')
    if os.path.exists(text_file):
        with open(text_file, encoding='utf-8') as f:
            return json.load(f)

    texts = _processed_texts(data_dir, dataset, splits)
    lengths = [
        len(ids) for ids in tokenizer(
            texts, add_special_tokens=True, truncation=True,
            max_length=8192)['input_ids']]
    texts = [text for _, text in sorted(zip(lengths, texts))]
    with open(text_file, 'w', encoding='utf-8') as f:
        json.dump(texts, f, ensure_ascii=False)
    return texts


def embed_index(data_dir, dataset, encoder, wait):
    """逐片编码并落盘；已存在的分片跳过。全部完成后合并为 embeddings.npy。"""
    path = store_dir(data_dir, dataset)
    with open(os.path.join(path, 'texts.json'), encoding='utf-8') as f:
        texts = json.load(f)
    table_file = os.path.join(path, 'embeddings.npy')
    if os.path.exists(table_file):
        return

    num_shards = (len(texts) + TEXTS_PER_SHARD - 1) // TEXTS_PER_SHARD
    for shard in range(num_shards):
        shard_file = os.path.join(path, f'shard_{shard:05d}.pt')
        if os.path.exists(shard_file):
            continue
        wait()
        part = texts[shard * TEXTS_PER_SHARD:(shard + 1) * TEXTS_PER_SHARD]
        emb = encoder.embed(part)
        encoder.release()
        torch.save(emb, shard_file + '.tmp')
        os.replace(shard_file + '.tmp', shard_file)
        print(f'嵌入表 {min((shard + 1) * TEXTS_PER_SHARD, len(texts))} / {len(texts)}',
              flush=True)

    table = torch.cat([
        torch.load(os.path.join(path, f'shard_{shard:05d}.pt'), weights_only=True)
        for shard in range(num_shards)])
    assert table.shape[0] == len(texts) and torch.isfinite(table).all()
    np.save(table_file + '.tmp.npy', table.numpy())
    os.replace(table_file + '.tmp.npy', table_file)
    for shard in range(num_shards):
        os.remove(os.path.join(path, f'shard_{shard:05d}.pt'))


class EmbeddingStore:
    """只读的嵌入表，向量整表读进内存，按行号取向量不碰磁盘。

    不用内存映射：映射时每一行是一次 4KB 的随机读，项目所在的机械硬盘被别的程序的零散读写
    占满时，一道题的几千行要等几十秒（2026-12-03 CWQ 冒烟时全系统每秒只有 60 次磁盘读）。"""

    def __init__(self, data_dir, dataset):
        path = store_dir(data_dir, dataset)
        with open(os.path.join(path, 'texts.json'), encoding='utf-8') as f:
            self.texts = json.load(f)
        self.row = {text: i for i, text in enumerate(self.texts)}
        started = time.time()
        self.table = np.load(os.path.join(path, 'embeddings.npy'))
        print(f'嵌入表 {self.table.shape[0]} 行已读进内存（{self.table.nbytes / 2 ** 30:.2f}GB），'
              f'用时 {time.time() - started:.0f} 秒', flush=True)

    def rows(self, texts):
        """把一组文本转成行号张量；不在表中的文本记为 -1，由调用方报告。"""
        return torch.tensor([self.row.get(text, -1) for text in texts], dtype=torch.long)

    def gather(self, rows):
        """按行号取向量，返回内存连续的 float32 张量。"""
        if (rows < 0).any():
            raise KeyError('有文本不在嵌入表中')
        return torch.from_numpy(np.ascontiguousarray(self.table[rows.numpy()]))
