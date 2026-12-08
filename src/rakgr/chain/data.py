"""按问题提供基础检索器的特征、得分、邻接关系与监督信号（训练与验证用）。"""
import os

import numpy as np
import torch

from rakgr.analysis.transition import path_sequences
from rakgr.chain.features import triple_inputs
from rakgr.chain.pairs import Adjacency, positive_pairs


class QuestionProvider:
    def __init__(self, config, split, checkpoint, device, neighborhood=False):
        # 设置 RA_KGR_EMB_STORE=1 时（CWQ），官方数据集从全局嵌入表取向量。
        if os.environ.get('RA_KGR_EMB_STORE') == '1':
            from rakgr.retrieval.store_dataset import enable_store

            enable_store()
        from src.dataset.retriever import RetrieverDataset, collate_retriever
        from src.model.retriever import Retriever
        from src.setup import prepare_sample

        self.collate, self.prepare = collate_retriever, prepare_sample
        self.device = device
        self.neighborhood = neighborhood
        is_test = split == 'test'
        self.dataset = RetrieverDataset(
            config=config, split=split, skip_no_path=not is_test)
        cpt = torch.load(checkpoint, map_location='cpu', weights_only=False)
        emb_size = cpt['model_state_dict']['non_text_entity_emb.weight'].shape[1]
        self.base = Retriever(emb_size, **config['retriever']).to(device)
        self.base.load_state_dict(cpt['model_state_dict'])
        self.base.eval()
        self._positives = {}

    def __len__(self):
        return len(self.dataset)

    def positives(self, index):
        """最短路径上相邻两跳的正例集合，按问题缓存。"""
        if index not in self._positives:
            self._positives[index] = positive_pairs(
                path_sequences(self.dataset.processed_dict_list[index]))
        return self._positives[index]

    @torch.no_grad()
    def get(self, index):
        """返回一个问题全部可计算量：特征张量（在显卡上）、基础得分、邻接关系、
        名字与监督信息。"""
        sample = self.dataset[index]
        batch = self.prepare(self.device, self.collate([sample]))
        features, logits = triple_inputs(self.base, batch, self.neighborhood)
        # 没有候选三元组时官方的下标张量是浮点型空张量，统一成整型。
        h_id = batch[0].cpu().numpy().astype(np.int64)
        t_id = batch[2].cpu().numpy().astype(np.int64)
        entities = sample['text_entity_list'] + sample['non_text_entity_list']
        relations = sample['relation_list']
        names = [(entities[h], relations[r], entities[t])
                 for h, r, t in zip(sample['h_id_list'], sample['r_id_list'],
                                    sample['t_id_list'])]
        # 主题实体标记按实体编号建表，长度是实体数（有的问题实体数多于三元组数）。
        topic = np.zeros(len(entities), dtype=bool)
        topic[sample['q_entity_id_list']] = True
        touches_topic = topic[h_id] | topic[t_id]
        target_ids = np.flatnonzero(np.asarray(sample['target_triple_probs']))
        return {
            'index': index, 'id': sample['id'], 'question': sample['question'],
            'features': features, 'scores': torch.sigmoid(logits).cpu().numpy(),
            'q_emb': batch[3].reshape(-1).cpu().numpy(),
            'adjacency': Adjacency(h_id, t_id), 'touches_topic': touches_topic,
            'names': names, 'targets': {names[i] for i in target_ids},
            'answer_ids': list(set(sample['a_entity_id_list'])),
            'h_id': h_id, 't_id': t_id, 'num_topic': len(sample['q_entity_id_list']),
            # 每条三元组的关系编号与按实体编号的主题实体标记：并列支持用。
            'r_id': np.asarray(sample['r_id_list'], dtype=np.int64), 'topic': topic,
            'max_path_length': sample['max_path_length'],
            # 下面几项只为对照方法与官方格式的输出准备。
            'relation_names': relations, 'entity_names': entities,
            'triple_relations': [relations[r] for r in sample['r_id_list']],
            'relation_embs': batch[6][batch[1].long()].cpu().numpy(),
            'q_entity': sample['q_entity'], 'q_entity_id_list': sample['q_entity_id_list'],
            'a_entity': sample['a_entity'],
            'target_probs': np.asarray(sample['target_triple_probs']),
        }


class QuestionSubset:
    """一份问题集合的固定随机子集（种子固定，下标按原顺序排列）。大数据集的验证集选择、
    训练时每个回合的验证在子集上做；对外接口与 QuestionProvider 相同（长度、取题、正例、基础检索器）。"""

    def __init__(self, provider, size, seed=0):
        rng = np.random.default_rng(seed)
        self.indices = np.sort(rng.choice(len(provider), min(size, len(provider)), replace=False))
        self.provider = provider
        self.seed = seed
        self.size = len(provider)

    def __len__(self):
        return len(self.indices)

    def positives(self, index):
        return self.provider.positives(int(self.indices[index]))

    def get(self, index):
        return self.provider.get(int(self.indices[index]))

    @property
    def base(self):
        return self.provider.base


def subset(provider, size, seed=0):
    """size 为 0 时原样返回，否则返回固定随机子集。"""
    return provider if not size else QuestionSubset(provider, size, seed)
