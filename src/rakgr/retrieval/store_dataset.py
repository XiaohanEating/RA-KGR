"""让官方 RetrieverDataset 从全局嵌入表取向量。

官方数据集在 _load_emb 里读入整份逐样本嵌入文件，CWQ 的训练划分按这种方式需要
一百多 gigabyte 内存。这里保持官方 _assembly 不变，只把 _load_emb 返回的字典换成
「行号视图」：每个样本的 q_emb、entity_embs、relation_embs 是 StoredEmb 对象，
体积只有行号列表；官方流程在 prepare_sample 里对它们调用 .to(device) 时才真正取向量。
预处理结果的 pkl 也改成整份一次读入再反序列化。
"""
import pickle
import time

import torch

from rakgr.embed.store import EmbeddingStore

EMB_SIZE = 1024


class StoredEmb:
    """全局嵌入表中若干行的视图，接口与官方流程用到的张量操作一致。"""

    def __init__(self, store, rows):
        self._store = store
        self._rows = rows
        self.shape = (len(rows), EMB_SIZE)
        self.device = 'cpu'

    def __len__(self):
        return len(self._rows)

    def to(self, device):
        return self._store.gather(self._rows).to(device)


class StoreEmbMap:
    """按样本编号提供行号视图的懒加载字典。"""

    def __init__(self, store, processed_dict_list):
        self._store = store
        self._samples = {sample['id']: sample for sample in processed_dict_list}

    def __getitem__(self, sample_id):
        sample = self._samples[sample_id]
        store = self._store
        return {
            'q_emb': StoredEmb(store, store.rows([sample['question']])),
            'entity_embs': StoredEmb(store, store.rows(sample['text_entity_list'])),
            'relation_embs': StoredEmb(store, store.rows(sample['relation_list'])),
        }


def enable_store(data_dir='data_files'):
    """把官方 RetrieverDataset 改为从全局嵌入表取向量。幂等。"""
    from src.dataset import retriever

    cls = retriever.RetrieverDataset
    if getattr(cls, '_store_enabled', False):
        return
    stores = {}

    def load_processed(self, dataset_name, split):
        # 与官方相同的文件与反序列化结果，只是整份一次读入：pickle.load 边读边反序列化，
        # 每次只读几十 KB，机械硬盘被别的程序占满时 1.8GB 要读十几分钟，一次大块读只要几十秒。
        started = time.time()
        with open(f'data_files/{dataset_name}/processed/{split}.pkl', 'rb') as f:
            processed = pickle.loads(f.read())
        print(f'{split}.pkl 已读入并反序列化：{len(processed)} 条，用时 {time.time() - started:.0f} 秒',
              flush=True)
        self._processed = processed
        store = stores.get(dataset_name)
        if store is None:
            store = stores[dataset_name] = EmbeddingStore(data_dir, dataset_name)
        self._store = store
        return processed

    def load_emb(self, dataset_name, text_encoder_name, split):
        return StoreEmbMap(self._store, self._processed)

    cls._load_processed = load_processed
    cls._load_emb = load_emb
    cls._store_enabled = True
