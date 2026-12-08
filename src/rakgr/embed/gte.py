"""分批文本编码器。

官方 GTELargeEN 把整份文本列表一次性分词并送入模型，带掩码注意力按批次内最长
序列补齐，内存与显存占用等于「条数乘最长长度」。本实现把文本按词元数排序后分批，
每批受「条数乘补齐后长度不超过词元预算」约束，输出与逐条编码一致（同一条文本的
词元相同、掩码相同，注意力只在实际词元上计算）。
"""
import time

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


class BatchedGTE:
    def __init__(self, device, model_path, revision, token_budget=50000,
                 attention_budget=4000000, max_batch_size=256, dtype=torch.float32):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, revision=revision)
        self.model = AutoModel.from_pretrained(
            model_path, revision=revision, trust_remote_code=True,
            unpad_inputs=False, use_memory_efficient_attention=False,
            torch_dtype=dtype).to(device).eval()
        self.token_budget = token_budget
        # 带掩码注意力的中间量与「条数乘补齐后长度的平方」成正比，长文本还要受这条约束。
        self.attention_budget = attention_budget
        self.max_batch_size = max_batch_size
        self.embedding_size = self.model.config.hidden_size

    @torch.no_grad()
    def embed(self, text_list):
        """返回 [len(text_list), d] 的 L2 归一化词元向量，行序与输入一致。"""
        num = len(text_list)
        emb = torch.zeros(num, self.embedding_size)
        if num == 0:
            return emb

        lengths = [
            len(ids) for ids in self.tokenizer(
                list(text_list), add_special_tokens=True,
                truncation=True, max_length=8192)['input_ids']]
        order = sorted(range(num), key=lambda i: lengths[i])

        start = 0
        while start < num:
            index = [order[start]]
            max_len = max(1, lengths[order[start]])
            while (start + len(index) < num
                   and len(index) < self.max_batch_size):
                next_len = max(max_len, lengths[order[start + len(index)]])
                if (next_len * (len(index) + 1) > self.token_budget
                        or next_len * next_len * (len(index) + 1) > self.attention_budget):
                    break
                index.append(order[start + len(index)])
                max_len = next_len

            batch = self.tokenizer(
                [text_list[i] for i in index], max_length=8192, padding=True,
                truncation=True, return_tensors='pt').to(self.device)
            cls = self._forward(batch)
            emb[index] = F.normalize(cls, p=2, dim=1).float().cpu()
            start += len(index)

        return emb

    def release(self):
        """把缓存分配器占着的显存还给显卡；每个样本算完后调用。"""
        torch.cuda.empty_cache()

    def _forward(self, batch):
        """显存不足时清空缓存并等待，直至该批算出结果。"""
        while True:
            try:
                return self.model(**batch).last_hidden_state[:, 0]
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                print(f'显存不足，等待 30 秒后重试', flush=True)
                time.sleep(30)
