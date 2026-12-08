"""把官方预处理数据映射到 QA-SubRAG 的 GraphSample 契约（纯 CPU 构造，向量按需取）。

QA-SubRAG 发布的代码要求每题一个 GraphSample：局部下标的三元组、问题与实体关系的嵌入、
主题实体指示、最短路径监督、答案实体。这些全部能从 SubgraphRAG 的官方预处理文件与嵌入文件
直接得到，不新建标注。映射关系见 docs/qasubrag-design.md 第五节。

嵌入有两种来源：WebQSP 用逐样本嵌入文件（整份读进内存）；CWQ 用本项目已建好的全局嵌入表
（逐样本保存在 CWQ 上要一百多 GB）。两者给出完全相同的向量（同一模型、同一 L2 归一化）。

在 SubgraphRAG-main/retrieve 目录下使用（预处理文件按相对路径读取）。
"""
import os
import pickle
import time

import numpy as np
import torch

EMB_DIR = 'data_files/{dataset}/emb/gte-large-en-v1.5'
PROCESSED = 'data_files/{dataset}/processed/{split}.pkl'
LABELS = 'data_files/{dataset}/triple_scores/{split}.pth'


_PROCESSED_CACHE = {}


def load_processed(dataset, split, log=print):
    """官方预处理结果，整份一次读入再反序列化（边读边反序列化在机械硬盘上慢十几倍）。
    同一进程里同一个划分只读一次：build_samples 每个回合都要用它，重复读会反复占内存。"""
    key = (dataset, split)
    if key in _PROCESSED_CACHE:
        return _PROCESSED_CACHE[key]
    started = time.time()
    path = PROCESSED.format(dataset=dataset, split=split)
    with open(path, 'rb') as handle:
        samples = pickle.loads(handle.read())
    log(f'{dataset}/{split}.pkl 已读入：{len(samples)} 题，用时 {time.time() - started:.0f} 秒')
    _PROCESSED_CACHE[key] = samples
    return samples


_LABEL_CACHE = {}


def load_labels(dataset, split):
    """官方标注：每题的关键三元组标记与最短路径跳数。同一进程里只读一次。"""
    key = (dataset, split)
    if key not in _LABEL_CACHE:
        _LABEL_CACHE[key] = torch.load(LABELS.format(dataset=dataset, split=split), weights_only=False)
    return _LABEL_CACHE[key]


class Embeddings:
    """按题提供问题、文本实体、关系三组嵌入。两种来源给出相同的向量。

    同一个数据集的全局嵌入表只读一次：训练与验证各建一个 Embeddings 时，若各读一份表，
    CWQ 上就是两份 3.27GB，加上预处理文件会越过看门狗的工作集上限（2026-12-05 01:23 实测 24.3GB）。"""

    _stores = {}

    def __init__(self, dataset, split, use_store=False, log=print):
        self.dataset = dataset
        self.use_store = use_store
        if use_store:
            from rakgr.embed.store import EmbeddingStore
            if dataset not in Embeddings._stores:
                Embeddings._stores[dataset] = EmbeddingStore('data_files', dataset)
            else:
                log(f'{dataset} 的嵌入表已在内存里，复用')
            self.store = Embeddings._stores[dataset]
            self.per_sample = None
        else:
            path = os.path.join(EMB_DIR.format(dataset=dataset), f'{split}.pth')
            started = time.time()
            self.per_sample = torch.load(path, weights_only=False)
            size = sum(v['entity_embs'].numel() + v['relation_embs'].numel()
                       for v in self.per_sample.values()) * 4 / 2 ** 30
            log(f'{dataset}/{split} 逐样本嵌入已读入：{len(self.per_sample)} 题，'
                f'{size:.2f}GB，用时 {time.time() - started:.0f} 秒')
            self.store = None

    def get(self, sample):
        """(问题嵌入 [1, d], 文本实体嵌入 [E_text, d], 关系嵌入 [R, d])。"""
        if self.use_store:
            rows = self.store.rows([sample['question']])
            question = self.store.gather(rows)
            entity = self.store.gather(self.store.rows(sample['text_entity_list']))
            relation = self.store.gather(self.store.rows(sample['relation_list']))
            return question, entity, relation
        entry = self.per_sample[sample['id']]
        return entry['q_emb'], entry['entity_embs'], entry['relation_embs']


def topic_indicator(sample):
    """[实体总数, 2]：主题实体行取 [0, 1]，其余 [1, 0]。实体顺序是文本实体在前、非文本在后。"""
    total = len(sample['text_entity_list']) + len(sample['non_text_entity_list'])
    indicator = torch.zeros(total, 2, dtype=torch.float32)
    indicator[:, 0] = 1.0
    for index in sample['q_entity_id_list']:
        indicator[index, 0] = 0.0
        indicator[index, 1] = 1.0
    return indicator


class LazyGraphSample:
    """按需取嵌入的 GraphSample 包装：结构张量（下标、指示、监督）常驻内存，
    嵌入只在搬上显卡时才从全局表里取。

    对方的 GraphSample 把嵌入张量直接放在样本里，CWQ 上 5000 题的实体嵌入副本合计约 24GB，
    加预处理文件与嵌入表会越过看门狗的工作集上限（2026-12-05 01:23 实测 24.3GB 被结束）。
    这里只改嵌入的存放方式，前向拿到的张量与原来完全相同。
    """

    def __init__(self, sample, label, embeddings, graph_sample_cls):
        self._sample = sample
        self._label = label
        self._embeddings = embeddings
        self._cls = graph_sample_cls
        scores = np.asarray(label['triple_scores'], dtype=np.float32)
        self.head_ids = torch.as_tensor(sample['h_id_list'], dtype=torch.long)
        self.relation_ids = torch.as_tensor(sample['r_id_list'], dtype=torch.long)
        self.tail_ids = torch.as_tensor(sample['t_id_list'], dtype=torch.long)
        self.topic_entity_one_hot = topic_indicator(sample)
        self.target_triple_labels = torch.from_numpy((scores > 0).astype(np.float32))
        self.answer_entity_ids = tuple(sample['a_entity_id_list'])
        self.num_non_text_entities = len(sample['non_text_entity_list'])
        self.num_triples = len(sample['h_id_list'])

    @property
    def id(self):
        return self._sample['id']

    def materialize(self):
        """取嵌入，构造对方契约里的 GraphSample（结构与监督用已存好的张量）。"""
        question, entity, relation = self._embeddings.get(self._sample)
        return self._cls(
            head_ids=self.head_ids, relation_ids=self.relation_ids, tail_ids=self.tail_ids,
            question_embedding=question, entity_embeddings=entity, relation_embeddings=relation,
            topic_entity_one_hot=self.topic_entity_one_hot,
            target_triple_labels=self.target_triple_labels,
            answer_entity_ids=self.answer_entity_ids,
            num_non_text_entities=self.num_non_text_entities,
        ).validate()

    def validate(self):
        return self

    def to(self, device):
        return self.materialize().to(device)


def to_graph_sample(sample, label, embeddings, graph_sample_cls, lazy=False):
    """一道题映射成对方契约里的 GraphSample。监督信号与官方训练同源（关键三元组标记 > 0）。
    lazy=True 时返回按需取嵌入的包装（CWQ 训练用，避免把全部题的嵌入副本同时留在内存里）。"""
    if lazy:
        return LazyGraphSample(sample, label, embeddings, graph_sample_cls)
    question, entity, relation = embeddings.get(sample)
    scores = np.asarray(label['triple_scores'], dtype=np.float32)
    return graph_sample_cls(
        head_ids=torch.as_tensor(sample['h_id_list'], dtype=torch.long),
        relation_ids=torch.as_tensor(sample['r_id_list'], dtype=torch.long),
        tail_ids=torch.as_tensor(sample['t_id_list'], dtype=torch.long),
        question_embedding=question,
        entity_embeddings=entity,
        relation_embeddings=relation,
        topic_entity_one_hot=topic_indicator(sample),
        target_triple_labels=torch.from_numpy((scores > 0).astype(np.float32)),
        answer_entity_ids=tuple(sample['a_entity_id_list']),
        num_non_text_entities=len(sample['non_text_entity_list']),
    ).validate()


def build_samples(dataset, split, embeddings, graph_sample_cls, indices=None, skip_no_path=True,
                  lazy=False, log=print):
    """构造一批 GraphSample。indices 给定时只取这些题（固定子集训练与验证用）。

    skip_no_path=True 时跳过没有最短路径的题，与官方 RetrieverDataset 在训练与验证划分上的
    做法一致（官方在测试划分上不跳）。嵌入文件本身也只含有路径的题，两者对得上。
    lazy=True 时嵌入按需取（CWQ 训练用）。
    返回 (样本列表, 对应的预处理样本, 标注字典)；三者顺序一致。"""
    samples = load_processed(dataset, split, log)
    labels = load_labels(dataset, split)
    chosen = range(len(samples)) if indices is None else indices
    built, kept = [], []
    skipped = 0
    for index in chosen:
        sample = samples[index]
        label = labels[sample['id']]
        if skip_no_path and label['max_path_length'] in (None, 0):
            skipped += 1
            continue
        built.append(to_graph_sample(sample, label, embeddings, graph_sample_cls, lazy=lazy))
        kept.append(sample)
    log(f'{dataset}/{split}：构造 {len(built)} 个样本，跳过没有路径的 {skipped} 题')
    return built, kept, labels


def subset_indices(size, count, seed=0):
    """固定随机子集的下标（与本项目第三阶段的抽样规则一致：同种子同题数得到同一批题）。"""
    if not count or count >= size:
        return list(range(size))
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(size, size=count, replace=False).tolist())
