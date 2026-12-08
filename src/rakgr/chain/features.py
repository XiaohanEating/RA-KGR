"""从一个问题子图提取基础检索器的逐三元组特征与得分。特征与官方 Retriever.forward
的中间量完全一致：问题嵌入、首尾实体嵌入、关系嵌入、主题实体标记、方向性结构距离
编码的拼接。相容性模型的输入层用官方打分网络的第一层初始化。

可选的邻域摘要（neighborhood=True）：知识图谱里没有文本的中间节点（Freebase 的
CVT 节点，例如一次演出、一次贡献）共用同一个嵌入，逐三元组特征分不出它们。邻域
摘要把一个实体其余相邻三元组的「关系嵌入与对面实体嵌入」取平均，接在逐三元组特征
之后，使中间节点带上旁边那条边上的关系与实体文本。
"""
import torch


def neighborhood_inputs(entity, relation, h_id, t_id):
    """每个三元组首、尾实体的邻域摘要，返回 [N, 4D]（首实体 2D，尾实体 2D）。
    实体 e 的摘要是 e 的其余相邻三元组 k 的 [关系嵌入_k; 对面实体嵌入_k] 的平均。"""
    size = entity.shape[1]
    to_head = torch.cat([relation, entity[t_id]], dim=1)
    to_tail = torch.cat([relation, entity[h_id]], dim=1)
    summary = torch.zeros(entity.shape[0], 2 * size, device=entity.device, dtype=entity.dtype)
    summary.index_add_(0, h_id, to_head)
    summary.index_add_(0, t_id, to_tail)
    degree = torch.bincount(torch.cat([h_id, t_id]), minlength=entity.shape[0]).clamp(min=2)
    head = (summary[h_id] - to_head) / (degree[h_id] - 1).unsqueeze(1)
    tail = (summary[t_id] - to_tail) / (degree[t_id] - 1).unsqueeze(1)
    return torch.cat([head, tail], dim=1)


def triple_inputs(model, batch, neighborhood=False):
    """返回 (逐三元组特征 [N, D], 基础 logits [N])。batch 是官方 prepare_sample 的输出。
    neighborhood=True 时特征后面接上邻域摘要。"""
    h_id, r_id, t_id, q_emb, entity_embs, num_non_text, relation_embs, \
        topic_one_hot, _, _ = batch
    device = entity_embs.device
    base_size = model.pred[0].in_features
    if len(h_id) == 0:
        # 没有候选三元组的问题（官方数据里子图为空）：官方的下标张量是浮点型空张量，
        # 送不进结构距离编码，这里直接返回空特征。
        width = base_size + (4 * entity_embs.shape[1] if neighborhood else 0)
        return torch.zeros(0, width, device=device), torch.zeros(0, device=device)

    embedding = torch.cat([
        entity_embs,
        model.non_text_entity_emb(
            torch.LongTensor([0]).to(device)).expand(num_non_text, -1)
    ], dim=0)
    h_e_list = [embedding]
    if model.topic_pe:
        h_e_list.append(topic_one_hot)

    edge_index = torch.stack([h_id, t_id], dim=0)
    reverse_edge_index = torch.stack([t_id, h_id], dim=0)
    h_e_list.extend(model.dde(topic_one_hot, edge_index, reverse_edge_index))
    h_e = torch.cat(h_e_list, dim=1)

    h_r = relation_embs[r_id]
    parts = [q_emb.expand(len(h_r), -1), h_e[h_id], h_r, h_e[t_id]]
    h_triple = torch.cat(parts, dim=1)
    # 基础得分只用逐三元组特征算；邻域摘要只接给相容性模型，不进基础检索器。
    logits = model.pred(h_triple).reshape(-1)
    if neighborhood:
        h_triple = torch.cat([h_triple, neighborhood_inputs(embedding, h_r, h_id, t_id)], dim=1)
    return h_triple, logits
