"""相容性模型的训练：先拟合链长风险 g_ψ，再训练 c_θ。

训练目标是按前驱分段的列表损失：每个前驱在它的后继加一个「没有后继」选项上做
softmax。前驱取紧邻主题实体、基础得分最高的 100 条，加上最短路径上全部正例的前驱；
每个前驱的后继按基础得分取最高的 40 条（正例全部保留）。前驱按每批 64 个切分，每批
单独做前向、损失、反向，梯度累加后更新一次，所以单批相邻对不超过 64 × 40 × 2 对，
峰值内存与显存有硬上限，不随问题变化。

每个回合结束后在验证集上对「前驱范围 × 权重 × 前驱限定」网格逐格重排，以 K=100 下
证据链完整问题占比选择回合与超参数。测试集不参与任何选择。
"""
import json
import os
import pickle
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import Adam

from rakgr.chain.data import QuestionProvider, subset
from rakgr.chain.model import ChainLengthGate, ChainScorer
from rakgr.chain.pairs import (
    CHILDREN_CAP, anchor_batches, capped_pairs, direction_index, subsample_pairs)
from rakgr.chain.rerank import chain_support, metrics_at, rerank
from rakgr.resources import process_memory_gb, wait_for_resources

# 验证集上搜索的配置：(前驱范围, 权重, 前驱是否限定为紧邻主题实体的三元组)
GRID = [(anchors, lam, scope) for scope in ('topic', 'all')
        for anchors in (100, 300) for lam in (0.125, 0.25, 0.5, 1., 2., 4.)]
MAX_ANCHORS = 300
LISTWISE_ANCHORS = 100
SELECTION_K = 100
# 资源保护线：系统可用内存 16GB、空闲显存 1GB。Windows 的显卡驱动允许显存溢出到
# 系统内存，一旦溢出整机就会卡死，所以必须在本进程内读数并提前等待。
MIN_RAM_GB, MIN_GPU_GB = 16., 1.


def listwise_loss(logits, i_idx, is_positive, null):
    """按前驱分段的列表损失：每个前驱在其全部后继加一个「没有后继」选项上做
    softmax。有正例后继的前驱，目标是正例后继上的均匀分布，每一条正例后继都要拿到
    概率（推理时每条后继各自靠支持度被提起，所以并行的多条最短路径都要被支持）；
    没有正例后继的前驱，目标是「没有后继」。两类前驱各占一半权重，只有一类时就是
    该类的平均。这正是推理时取最大值运算需要的判别：同一个前驱下哪些后继是这道题
    的下一跳。

    全程在对数域计算：记 $Z_{t_1}=\\log\\big(e^{n}+\\sum_{t_2\\in\\mathcal{S}(t_1)}e^{s_\\theta(q,t_1,t_2)}\\big)$，
    $n$ 是空选项的 logit。有正例的前驱的损失是 $Z_{t_1}-\\frac{1}{|\\mathcal{P}(t_1)|}\\sum_{t_2\\in\\mathcal{P}(t_1)}s_\\theta$，
    没有正例的前驱的损失是 $Z_{t_1}-n$。空选项的 logit 远低于后继时损失仍然有限。"""
    device = logits.device
    _, inverse = np.unique(i_idx, return_inverse=True)
    inverse = torch.from_numpy(inverse).to(device)
    num_anchors = int(inverse.max()) + 1
    positive = is_positive.to(device).bool()
    positive_count = torch.zeros(num_anchors, device=device).index_add_(
        0, inverse, positive.to(logits.dtype))
    has_positive = positive_count > 0

    # 每段的 log( e^n + Σ 后继的 exp(logit) )；每段至少有一条后继，所以有限。
    segment_max = torch.full((num_anchors,), -float('inf'), device=device).scatter_reduce(
        0, inverse, logits.detach(), reduce='amax', include_self=True)
    log_total = torch.logaddexp(torch.log(torch.zeros(num_anchors, device=device).index_add_(
        0, inverse, torch.exp(logits - segment_max[inverse]))) + segment_max, null.reshape(1))

    positive_sum = torch.zeros(num_anchors, device=device).index_add_(
        0, inverse, torch.where(positive, logits, torch.zeros_like(logits)))
    mean_positive = positive_sum / positive_count.clamp(min=1)

    parts = []
    if has_positive.any():
        parts.append((log_total[has_positive] - mean_positive[has_positive]).mean())
    if (~has_positive).any():
        parts.append((log_total - null.reshape(1))[~has_positive].mean())
    return torch.stack(parts).mean()


def fit_gate(train, out_dir, log, sample=0):
    """链长风险：在训练集上拟合逻辑回归（sample 为 0 时用训练集全量，否则用固定随机子集，种子 0），
    报告验证集之外的训练集判别能力仅作 sanity，真正的检验在验证集的重排结果里。"""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, 'gate.pkl')
    if os.path.exists(path):
        with open(path, 'rb') as f:
            return pickle.load(f)
    view = subset(train, sample)
    X, y = [], []
    started = time.time()
    for i in range(len(view)):
        q = view.get(i)
        X.append(ChainLengthGate.features(q['q_emb'], q['scores'], q['num_topic'], MAX_ANCHORS))
        y.append(q['max_path_length'] is not None and q['max_path_length'] >= 2)
        if (i + 1) % 2000 == 0:
            log(f'链长风险：已取 {i + 1} 题，用时 {time.time() - started:.0f} 秒')
    gate = ChainLengthGate(MAX_ANCHORS).fit(X, y)
    with open(path, 'wb') as f:
        pickle.dump(gate, f)
    log(f'链长风险：训练集 {len(y)} 题' + (f'（从 {len(train)} 题里取的固定随机子集，种子 0）'
                                          if len(view) != len(train) else '')
        + f'，两跳及以上占 {np.mean(y):.3f}')
    return gate


def gate_value(question, gate):
    return float(gate(ChainLengthGate.features(
        question['q_emb'], question['scores'], question['num_topic'], MAX_ANCHORS))[0])


def validate_base(val, gate):
    """基础排序（不加重排）在验证集上的证据链完整问题占比，作为对照起点。"""
    flags = []
    with torch.no_grad():
        for i in range(len(val)):
            q = val.get(i)
            order, _ = rerank(q, (np.zeros(0, dtype=np.int64),) * 4,
                              gate_value(q, gate), 100, 0.)
            flags.append(metrics_at(q, order, SELECTION_K)[0])
    return float(np.mean(flags))


def validate(scorer, gate, val, log=None):
    """返回 {配置: 每个验证问题的「证据链完整」标记}。scorer 可以是相容性模型，
    也可以是查表对照。"""
    flags = {config: [] for config in GRID}
    if hasattr(scorer, 'eval'):
        scorer.eval()
    with torch.no_grad():
        for i in range(len(val)):
            wait_for_resources(MIN_RAM_GB, MIN_GPU_GB, log=log)
            q = val.get(i)
            g = gate_value(q, gate)
            for scope in ('topic', 'all'):
                support = chain_support(q, scorer, MAX_ANCHORS, scope)
                for (anchors, lam, config_scope) in GRID:
                    if config_scope != scope:
                        continue
                    order, _ = rerank(q, support, g, anchors, lam)
                    flags[(anchors, lam, scope)].append(metrics_at(q, order, SELECTION_K)[0])
    return flags


def listwise_batches(question, positives, num_anchors=LISTWISE_ANCHORS):
    """一个问题在列表损失下使用的全部相邻对批次（每批最多 64 个前驱，
    每个前驱的每个出发实体最多 40 条后继）。"""
    batches = []
    for anchors in anchor_batches(question, positives, num_anchors):
        pairs = capped_pairs(question, anchors, positives, CHILDREN_CAP)
        if pairs is not None:
            batches.append(pairs)
    return batches


def training_batches(question, positives, kind, rng):
    """一个问题在一个训练步里要处理的全部批次。bce 是训练目标的对照：在每批
    相邻对里保留全部正例并抽样负例后做逐对二元交叉熵。"""
    batches = listwise_batches(question, positives)
    if kind == 'bce':
        batches = [subsample_pairs(question, batch, rng=rng) for batch in batches]
    return batches


def objective_for(scorer, kind):
    """一批相邻对的损失函数，输入 (logit, 批次)。"""
    if kind == 'listwise':
        return lambda logits, pairs: listwise_loss(
            logits, pairs[0], torch.from_numpy(pairs[4]).to(logits.device), scorer.null)
    return lambda logits, pairs: F.binary_cross_entropy_with_logits(
        logits, torch.from_numpy(pairs[4].astype(np.float32)).to(logits.device))


def apply_steps(scorer, optimizer, question, batches, objective, device):
    """对一个问题的各批次依次前向、求损失、反向，梯度累加后更新一次。
    任何时刻只有一个批次的计算图留在显存之外的内存里被保留到更新为止，单批相邻对
    不超过 64 × 40 × 2 = 5120 对。返回 (损失, 相邻对数, 正例数, 单批最大相邻对数)。"""
    if not batches:
        return 0., 0, 0, 0
    optimizer.zero_grad()
    total, count, positive, largest = 0., 0, 0, 0
    for pairs in batches:
        i_idx, j_idx, d1, d2, _ = pairs
        logits = scorer(question['features'],
                        torch.from_numpy(i_idx).to(device),
                        torch.from_numpy(j_idx).to(device),
                        torch.from_numpy(direction_index(d1, d2)).to(device))
        loss = objective(logits, pairs)
        (loss / len(batches)).backward()
        total += loss.item() / len(batches)
        count += len(pairs[4])
        positive += int(pairs[4].sum())
        largest = max(largest, len(pairs[4]))
    optimizer.step()
    return total, count, positive, largest


def train(args, log=print):
    from src.config.retriever import load_yaml

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    config = load_yaml(f'configs/retriever/{args.dataset}.yaml')
    device = torch.device('cuda:0')
    out_dir = args.out
    os.makedirs(out_dir, exist_ok=True)

    log(f'加载数据：训练 {args.dataset}')
    train_set = QuestionProvider(config, 'train', args.checkpoint, device, args.neighborhood)
    val_set = QuestionProvider(config, 'val', args.checkpoint, device, args.neighborhood)
    rss, _, private = process_memory_gb()
    log(f'训练 {len(train_set)} 题，验证 {len(val_set)} 题；特征维度 {train_set.get(0)["features"].shape[1]}；'
        f'数据加载后工作集 {rss:.1f}GB，私有提交 {private:.1f}GB')
    # 大数据集：每个回合的验证在固定随机子集上做（种子 0），测试集不参与。
    val_view = subset(val_set, getattr(args, 'val_sample', 0))
    if len(val_view) != len(val_set):
        log(f'训练时每个回合的验证在固定随机子集上做：验证集 {len(val_set)} 题里取 {len(val_view)} 题')
    gate = fit_gate(train_set, out_dir, log, getattr(args, 'gate_sample', 0))

    scorer = ChainScorer(train_set.get(0)['features'].shape[1]).to(device)
    scorer.init_from_base(train_set.base)
    optimizer = Adam(scorer.parameters(), lr=args.lr)
    objective = objective_for(scorer, args.loss)
    history = []
    best = {'value': -1.}
    ckpt_path = os.path.join(out_dir, 'ckpt.pth')
    for epoch in range(args.epochs):
        scorer.train()
        started = time.time()
        order = np.random.permutation(len(train_set))
        if args.questions_per_epoch:
            order = order[:args.questions_per_epoch]
        loss_sum, count, pos_count, pair_count, max_pairs = 0., 0, 0, 0, 0
        for i in order:
            # 每题之前检查系统可用内存与空闲显存，低于保护线就等待。
            wait_for_resources(MIN_RAM_GB, MIN_GPU_GB, log=log)
            q = train_set.get(int(i))
            positives = train_set.positives(int(i))
            batches = training_batches(q, positives, args.loss, rng)
            loss, pairs, positive, largest = apply_steps(
                scorer, optimizer, q, batches, objective, device)
            if not pairs:
                continue
            loss_sum += loss
            count += 1
            pair_count += pairs
            pos_count += positive
            max_pairs = max(max_pairs, largest)
            if count % 200 == 0:
                log(f'回合 {epoch} 已训练 {count} 题：平均损失 {loss_sum / count:.4f}，'
                    f'用时 {time.time() - started:.0f} 秒')
        flags = validate(scorer, gate, val_view, log=log)
        means = {config_: float(np.mean(v)) for config_, v in flags.items()}
        if epoch == 0:
            log(f'验证集基础排序（权重 0）的证据链完整问题占比 {validate_base(val_view, gate):.4f}')
        config_best = max(means, key=means.get)
        history.append({'epoch': epoch, 'loss': loss_sum / max(count, 1),
                        'seconds': time.time() - started,
                        'val_chain_complete': {f'{a}_{l}_{s}': m for (a, l, s), m in means.items()}})
        log(f'回合 {epoch}：损失 {loss_sum / max(count, 1):.4f}，相邻对 {pair_count}（正例 {pos_count}），'
            f'用时 {time.time() - started:.0f} 秒，'
            f'验证集证据链完整问题占比 {means[config_best]:.4f}'
            f'（前驱范围 {config_best[0]}，权重 {config_best[1]}，前驱限定 {config_best[2]}），'
            f'单批最大相邻对 {max_pairs}')
        # 每个回合的检查点都留下（epochs/epoch_<回合>.pth）：验证集上按最终的重排序形式
        # 选回合时用。ckpt.pth 是按训练时的「只给后继加支持度」形式选出的那一步。
        os.makedirs(os.path.join(out_dir, 'epochs'), exist_ok=True)
        torch.save({'state_dict': scorer.state_dict(), 'epoch': epoch, 'args': vars(args)},
                   os.path.join(out_dir, 'epochs', f'epoch_{epoch}.pth'))
        if means[config_best] > best['value']:
            best = {'value': means[config_best], 'epoch': epoch,
                    'anchors': config_best[0], 'lam': config_best[1], 'scope': config_best[2]}
            torch.save({'state_dict': scorer.state_dict(), 'best': best,
                        'args': vars(args)}, ckpt_path)
            patience = 0
        else:
            patience += 1
        with open(os.path.join(out_dir, 'history.json'), 'w', encoding='utf-8') as f:
            json.dump(history, f, ensure_ascii=False, indent=1)
        if patience >= args.patience:
            log(f'验证集连续 {args.patience} 个回合未提升，停止')
            break
    log(f'选定：回合 {best["epoch"]}，前驱范围 {best["anchors"]}，权重 {best["lam"]}，'
        f'前驱限定 {best["scope"]}，验证集证据链完整问题占比 {best["value"]:.4f}')

    # 对照 R2（关系转移查表）同样在验证集上选前驱范围与权重，保证对照被调过参。
    from rakgr.chain.evaluate import TableScorer

    flags = validate(TableScorer(args.dataset, 'data_files'), gate, val_view, log=log)
    means = {config_: float(np.mean(v)) for config_, v in flags.items()}
    config_best = max(means, key=means.get)
    saved = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    saved['table_best'] = {'anchors': config_best[0], 'lam': config_best[1],
                           'scope': config_best[2], 'value': means[config_best]}
    torch.save(saved, ckpt_path)
    log(f'对照 R2 选定：前驱范围 {config_best[0]}，权重 {config_best[1]}，'
        f'前驱限定 {config_best[2]}，验证集证据链完整问题占比 {means[config_best]:.4f}')
    return ckpt_path
