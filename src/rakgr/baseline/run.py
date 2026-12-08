"""QA-SubRAG 的 QAS-Retriever 复现：训练、验证集早停、测试集评价（经 scripts/heavy.sh 运行）。

用它自己发布的代码与配置，不改它的模型结构、损失与训练协议。适配层只做数据契约映射
（rakgr.baseline.data）与结果落盘。早停按它自己的规则：验证集 SPTR@100 最高，patience 10。

输出 results/baseline/qasubrag/<数据集>/：
    cpt.pth              早停选出的检查点（对方 fit 的 checkpoint_path 格式）
    history.json         逐回合的训练损失与验证读数
    selection.json       选出的回合、验证读数、训练协议
    test/retrieval_qas.pth   官方格式的检索结果（供官方 eval.py 重算三项召回率）
    test/predictions.csv     逐题的两套指标读数（对方实现与官方口径）

在 SubgraphRAG-main/retrieve 目录下运行：
    python -m rakgr.baseline.run train -d webqsp --out results/baseline/qasubrag/webqsp
    python -m rakgr.baseline.run evaluate -d webqsp --out ... --resume
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from rakgr.baseline import data as bd

K_LIST = (50, 100, 200, 300, 400, 500)
PRIMARY_K = 100
GPU_BUDGET_GB = 3.0
# 对方发布的配置（configs/<数据集>.yaml）里的量，原样使用
LEARNING_RATE = 1e-3
PATIENCE = 10
MAX_EPOCHS = 10000
SEED = 42
NUM_ROUNDS = 2
NUM_REVERSE_ROUNDS = 2
GATE_HIDDEN = 32


def imports():
    """对方发布的模块（不改它的源码，通过导入复用）。"""
    from qa_subrag.sample import GraphSample
    from qa_subrag.retriever import QASRetriever
    from qa_subrag.training import fit, set_seed
    from qa_subrag.metrics import evaluate_retrieval
    return GraphSample, QASRetriever, fit, set_seed, evaluate_retrieval


def make_model(cls, embedding_dim=1024, variant='qas_retriever'):
    return cls(embedding_dim, topic_pe=True, num_rounds=NUM_ROUNDS,
               num_reverse_rounds=NUM_REVERSE_ROUNDS, gate_hidden_dim=GATE_HIDDEN, variant=variant)


def train_one_epoch_stream(model, samples, optimizer, device):
    """与对方 training.train_one_epoch 同样的逐题一步（BCE、每题一次 optimizer.step），
    只把当前这一题搬上显卡，算完就释放。对方的实现要求调用方先把整批搬到显卡上，
    WebQSP 全量训练批的嵌入合计约 10GB，会越过显存上限；这里只改搬运方式，不改损失与更新规则。"""
    from qa_subrag.training import _forward
    model.train()
    order = torch.randperm(len(samples)).tolist()
    losses = []
    for index in order:
        sample = samples[index].validate().to(device)
        if sample.num_triples == 0:
            del sample
            continue
        logits = _forward(model, sample)
        targets = sample.target_triple_labels.float().reshape(-1)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
        del sample, logits, targets, loss
    if not losses:
        raise RuntimeError('没有非空的训练样本')
    return sum(losses) / len(losses)


def evaluate_stream(model, samples, k, device):
    """与对方 metrics.evaluate_retrieval 同样的逐题宏平均，逐题搬上显卡。
    指标定义完全用对方的 _sample_metrics，不另写一套。"""
    from qa_subrag.metrics import _sample_metrics, rank_triples
    model.eval()
    values = {}
    with torch.no_grad():
        for sample in samples:
            moved = sample.validate().to(device)
            logits = model(moved.head_ids, moved.relation_ids, moved.tail_ids,
                           moved.question_embedding, moved.entity_embeddings,
                           moved.num_non_text_entities, moved.relation_embeddings,
                           moved.topic_entity_one_hot)
            for name, value in _sample_metrics(logits, moved, k).items():
                values.setdefault(name, []).append(value)
            del moved, logits
    return {name: sum(items) / len(items) for name, items in values.items() if items}


def train(dataset, out, device='cuda:0', questions_per_epoch=0, val_sample=0, variant='qas_retriever',
          max_epochs=MAX_EPOCHS, log=print):
    """按对方自己的早停规则训练。questions_per_epoch 与 val_sample 是 CWQ 上的固定子集协议
    （与本项目第三阶段一致），0 表示全量。"""
    GraphSample, QASRetriever, fit, set_seed, evaluate_retrieval = imports()
    os.makedirs(out, exist_ok=True)
    use_store = dataset == 'cwq'
    started = time.time()
    train_emb = bd.Embeddings(dataset, 'train', use_store=use_store, log=log)
    raw_train = bd.load_processed(dataset, 'train', log)
    labels_train = bd.load_labels(dataset, 'train')
    eligible = [i for i, s in enumerate(raw_train)
                if labels_train[s['id']]['max_path_length'] not in (None, 0)]
    log(f'{dataset} 训练划分有路径的题 {len(eligible)} / {len(raw_train)}')
    val_emb = bd.Embeddings(dataset, 'val', use_store=use_store, log=log)
    raw_val = bd.load_processed(dataset, 'val', log)
    labels_val = bd.load_labels(dataset, 'val')
    val_eligible = [i for i, s in enumerate(raw_val)
                    if labels_val[s['id']]['max_path_length'] not in (None, 0)]
    val_indices = bd.subset_indices(len(raw_val), val_sample, seed=0) if val_sample else val_eligible
    val_indices = [i for i in val_indices if i in set(val_eligible)]
    validation, _, _ = bd.build_samples(dataset, 'val', val_emb, GraphSample, indices=val_indices,
                                        lazy=use_store, log=log)
    # 验证样本留在内存里，逐题搬上显卡再搬回来：整批一次性搬上去会把全部题的嵌入同时压进显存
    # （WebQSP 验证集 234 题的实体嵌入合计约 1GB，加上训练批就越过 3GB 上限）。
    log(f'验证 {len(validation)} 题；训练每回合 {questions_per_epoch or len(eligible)} 题')

    model = make_model(QASRetriever, variant=variant).to(device)
    log(f'模型 {variant}，参数量 {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M')
    checkpoint = os.path.join(out, 'cpt.pth')
    history = []
    rng = np.random.default_rng(SEED)
    set_seed(SEED)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    best_metric, best_epoch, stale = float('-inf'), -1, 0
    from qa_subrag.training import train_one_epoch
    for epoch in range(max_epochs):
        if questions_per_epoch and questions_per_epoch < len(eligible):
            chosen = sorted(rng.choice(eligible, size=questions_per_epoch, replace=False).tolist())
        else:
            chosen = list(eligible)
            rng.shuffle(chosen)
        batch, _, _ = bd.build_samples(dataset, 'train', train_emb, GraphSample, indices=chosen,
                                       lazy=use_store, log=lambda *_: None)
        step = time.time()
        loss = train_one_epoch_stream(model, batch, optimizer, device)
        metric = evaluate_stream(model, validation, PRIMARY_K, device)
        value = metric.get(f'shortest_path_triple_recall@{PRIMARY_K}', float('-inf'))
        record = {'epoch': epoch, 'train_loss': loss, 'questions': len(batch),
                  'seconds': time.time() - step, **metric}
        history.append(record)
        improved = value > best_metric
        if improved:
            best_metric, best_epoch, stale = value, epoch, 0
            torch.save({'model_state_dict': model.state_dict(), 'best_epoch': epoch,
                        'best_metric': value, 'target_k': PRIMARY_K, 'seed': SEED}, checkpoint)
        else:
            stale += 1
        log(f'[{time.strftime("%H:%M:%S")}] 回合 {epoch}：损失 {loss:.4f}，'
            f'验证 SPTR@{PRIMARY_K} {value:.4f}{"（最好）" if improved else ""}，'
            f'用时 {record["seconds"]:.0f} 秒')
        with open(os.path.join(out, 'history.json'), 'w', encoding='utf-8') as handle:
            json.dump(history, handle, ensure_ascii=False, indent=1)
        del batch
        if stale >= PATIENCE:
            log(f'早停：连续 {PATIENCE} 个回合没有改善')
            break
    selection = {'dataset': dataset, 'variant': variant, 'best_epoch': best_epoch,
                 'best_val_sptr': best_metric, 'primary_k': PRIMARY_K, 'seed': SEED,
                 'learning_rate': LEARNING_RATE, 'patience': PATIENCE,
                 'questions_per_epoch': questions_per_epoch or len(eligible),
                 'validation_size': len(validation), 'validation_sample_seed': 0,
                 'train_eligible': len(eligible), 'minutes': (time.time() - started) / 60}
    with open(os.path.join(out, 'selection.json'), 'w', encoding='utf-8') as handle:
        json.dump(selection, handle, ensure_ascii=False, indent=1)
    log(f'训练完成：选出回合 {best_epoch}，验证 SPTR@{PRIMARY_K} {best_metric:.4f}，'
        f'用时 {selection["minutes"]:.1f} 分钟')
    return selection


def rank_official(model, sample, device, k_list=K_LIST):
    """按对方模型打分，返回 (前 max(k_list) 条的下标, 全部候选的得分)。
    名字由调用方从预处理文件补上，与官方 retrieval_<方法>.pth 的格式一致。"""
    with torch.no_grad():
        moved = sample.to(device)
        logits = model(moved.head_ids, moved.relation_ids, moved.tail_ids, moved.question_embedding,
                       moved.entity_embeddings, moved.num_non_text_entities,
                       moved.relation_embeddings, moved.topic_entity_one_hot)
    scores = logits.detach().cpu().numpy()
    order = np.argsort(-scores, kind='stable')[:max(k_list)]
    return order, scores


def evaluate(dataset, out, device='cuda:0', variant='qas_retriever', resume=False, log=print):
    """测试集评价：写出官方格式的检索结果，供官方 eval.py 重算三项召回率。"""
    GraphSample, QASRetriever, _, _, _ = imports()
    test_dir = os.path.join(out, 'test')
    os.makedirs(test_dir, exist_ok=True)
    target = os.path.join(test_dir, 'retrieval_qas.pth')
    if resume and os.path.exists(target):
        log(f'已有 {target}，跳过')
        return target
    checkpoint = torch.load(os.path.join(out, 'cpt.pth'), map_location='cpu', weights_only=False)
    model = make_model(QASRetriever, variant=variant).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    log(f'载入回合 {checkpoint["best_epoch"]} 的检查点（验证 SPTR@100 {checkpoint["best_metric"]:.4f}）')
    use_store = dataset == 'cwq'
    emb = bd.Embeddings(dataset, 'test', use_store=use_store, log=log)
    samples = bd.load_processed(dataset, 'test', log)
    labels = bd.load_labels(dataset, 'test')
    result = {}
    started = time.time()
    for index, sample in enumerate(samples):
        label = labels[sample['id']]
        built = bd.to_graph_sample(sample, label, emb, GraphSample)
        order, scores = rank_official(model, built, device)
        entities = sample['text_entity_list'] + sample['non_text_entity_list']
        relations = sample['relation_list']
        triples = [(entities[sample['h_id_list'][i]], relations[sample['r_id_list'][i]],
                    entities[sample['t_id_list'][i]], float(scores[i])) for i in order]
        names = [(entities[h], relations[r], entities[t])
                 for h, r, t in zip(sample['h_id_list'], sample['r_id_list'], sample['t_id_list'])]
        relevant = [names[i] for i in np.flatnonzero(np.asarray(label['triple_scores']) > 0)]
        result[sample['id']] = {
            'question': sample['question'],
            'scored_triples': triples,
            'q_entity_in_graph': [entities[i] for i in sample['q_entity_id_list']],
            'a_entity_in_graph': [entities[i] for i in sample['a_entity_id_list']],
            'max_path_length': label['max_path_length'],
            'target_relevant_triples': relevant,
        }
        if (index + 1) % 200 == 0 or index + 1 == len(samples):
            log(f'[{time.strftime("%H:%M:%S")}] 已评价 {index + 1}/{len(samples)} 题，'
                f'用时 {(time.time() - started) / 60:.1f} 分钟')
    torch.save(result, target)
    log(f'写出 {target}（{len(result)} 题）')
    return target


def main():
    parser = argparse.ArgumentParser(description='QA-SubRAG 的 QAS-Retriever 复现')
    parser.add_argument('command', choices=['train', 'evaluate'])
    parser.add_argument('-d', '--dataset', required=True, choices=['webqsp', 'cwq'])
    parser.add_argument('--out', required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--variant', default='qas_retriever')
    parser.add_argument('--questions-per-epoch', type=int, default=0, help='0 表示全量')
    parser.add_argument('--val-sample', type=int, default=0, help='0 表示验证集全量')
    parser.add_argument('--max-epochs', type=int, default=MAX_EPOCHS)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--smoke', action='store_true', help='冒烟：不取重任务锁，输出目录须自带 smoke')
    args = parser.parse_args()

    def log(message):
        print(f'[{time.strftime("%H:%M:%S")}] {message}', flush=True)

    torch.set_num_threads(4)
    if args.smoke:
        assert 'smoke' in args.out, '冒烟检查的输出目录必须带 smoke，不往正式目录写东西'
    else:
        from rakgr.resources import enter
        enter(f'rakgr.baseline.run {args.command} {args.dataset}', GPU_BUDGET_GB, log=log)
    if args.command == 'train':
        train(args.dataset, args.out, args.device, args.questions_per_epoch, args.val_sample,
              args.variant, args.max_epochs, log)
    else:
        evaluate(args.dataset, args.out, args.device, args.variant, args.resume, log)


if __name__ == '__main__':
    main()
