"""列表损失的针对性检查：与逐段直接计算 softmax 的参考实现一致（含极端 logit），
梯度等于解析形式，没有正例的问题也给出有限损失。纯 CPU，直接用 python 调用运行。"""
import math
import os
import sys

import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'src'))

from rakgr.chain.model import ChainScorer  # noqa: E402
from rakgr.chain.train import apply_steps, listwise_loss, objective_for  # noqa: E402


def reference(logits, segments, is_positive, null):
    """逐段直接算 softmax 的参考实现（双精度）。返回损失、对每条后继 logit 的梯度、
    对空选项 logit 的梯度。两类前驱各占一半权重，只有一类时权重为 1。"""
    segments = np.asarray(segments)
    is_positive = np.asarray(is_positive, dtype=np.float64)
    unique = np.unique(segments)
    with_positive = np.array([is_positive[segments == s].any() for s in unique])
    classes = [c for c in (True, False) if (with_positive == c).any()]
    logit_grad, null_grad, class_losses = np.zeros(len(logits)), 0., []
    for c in classes:
        losses = []
        for s, flag in zip(unique, with_positive):
            if flag != c:
                continue
            index = np.flatnonzero(segments == s)
            values = np.concatenate([logits[index], [null]])
            log_prob = values - values.max() - np.log(np.exp(values - values.max()).sum())
            prob = np.exp(log_prob)
            weight = 1 / (with_positive == c).sum() / len(classes)
            if c:
                losses.append(-np.log(prob[:-1][is_positive[index] > 0]).mean())
                logit_grad[index] += weight * (prob[:-1] - is_positive[index] / is_positive[index].sum())
            else:
                losses.append(-np.log(prob[-1]))
                logit_grad[index] += weight * prob[:-1]
                null_grad -= weight
            null_grad += weight * prob[-1]
        class_losses.append(np.mean(losses))
    return float(np.mean(class_losses)), logit_grad, null_grad


def check(name, logits, segments, is_positive, null_value):
    segments = np.asarray(segments)
    logits = torch.tensor(logits, dtype=torch.float32, requires_grad=True)
    null = torch.tensor([null_value], dtype=torch.float32, requires_grad=True)
    is_positive = torch.tensor(is_positive)
    loss = listwise_loss(logits, segments, is_positive, null)
    expected, grad_logits, grad_null = reference(
        logits.detach().numpy().astype(np.float64), segments, is_positive.numpy(), float(null_value))
    assert torch.isfinite(loss), (name, loss)
    assert abs(loss.item() - expected) < 1e-4 * max(1., abs(expected)), (name, loss.item(), expected)
    loss.backward()
    assert np.abs(logits.grad.numpy() - grad_logits).max() < 1e-5, (name, logits.grad.numpy(), grad_logits)
    assert abs(null.grad.item() - grad_null) < 1e-5, (name, null.grad.item(), grad_null)
    print(f'通过：{name}，损失 {loss.item():.4f}（参考 {expected:.4f}）')


def test_both_classes():
    # 三个前驱：第 0 段有两个正例，第 1 段没有正例，第 2 段有一个正例。
    check('两类前驱并存',
          [2.0, -1.0, 0.5, 1.0, -0.5, 0.3, 0.8, -2.0, 1.5],
          [0, 0, 0, 1, 1, 2, 2, 2, 2],
          [1, 0, 1, 0, 0, 0, 0, 0, 1], -0.7)


def test_single_class():
    """没有正例的问题：全部前驱的目标是「没有后继」，损失有限且等于参考实现。"""
    check('只有「没有后继」一类', [2.0, -1.0, 0.5, 1.0, -0.5], [0, 0, 0, 1, 1], [0, 0, 0, 0, 0], -0.7)
    check('只有正例一类', [2.0, -1.0, 0.5, 1.0, -0.5], [0, 0, 0, 1, 1], [1, 0, 1, 0, 1], -0.7)


def test_extreme_null():
    """空选项的 logit 比后继高 200 或低 200：普通写法会溢出或下溢，这里损失仍然有限。"""
    check('空选项远低于后继', [3.0, 2.0, 1.0, 0.5], [0, 0, 0, 1], [1, 0, 0, 0], -200.)
    check('空选项远高于后继', [3.0, 2.0, 1.0, 0.5], [0, 0, 0, 1], [1, 0, 0, 0], 200.)
    check('空选项远低于后继且无正例', [3.0, 2.0, 1.0, 0.5], [0, 0, 0, 1], [0, 0, 0, 0], -200.)


def test_random_against_reference():
    rng = np.random.default_rng(0)
    for trial in range(50):
        num_segments = int(rng.integers(1, 8))
        segments = np.repeat(np.arange(num_segments), rng.integers(1, 6, num_segments))
        logits = rng.normal(0, 5, len(segments)).tolist()
        is_positive = (rng.random(len(segments)) < 0.3).astype(int)
        if trial % 3 == 0:
            is_positive[:] = 0
        if trial % 3 == 1:
            is_positive[:] = 1
        check(f'随机用例 {trial}', logits, segments, is_positive.tolist(), float(rng.normal()))
    print('通过：50 个随机用例与参考实现一致')


def test_real_training_step_is_finite():
    """用真实的相容性网络跑训练步：含一跳题（无正例）与两跳题，损失有限、参数有限。"""
    torch.manual_seed(0)
    features = torch.randn(40, 64)
    scorer = ChainScorer(64, hidden=16, joint=8)
    optimizer = torch.optim.Adam(scorer.parameters(), lr=1e-3)
    objective = objective_for(scorer, 'listwise')
    question = {'features': features}
    pairs = (np.array([0, 0, 0, 1, 1, 5, 5]), np.array([2, 3, 4, 2, 6, 7, 8]),
             np.array([1, 1, 1, -1, -1, 1, 1]), np.array([1, -1, 1, 1, -1, -1, 1]),
             np.array([1, 0, 0, 0, 1, 0, 0]))
    no_positive = (np.array([9, 9, 10]), np.array([11, 12, 13]), np.array([1, 1, -1]),
                   np.array([1, -1, 1]), np.array([0, 0, 0]))
    for _ in range(5):
        for batch in (pairs, no_positive):
            loss, *_ = apply_steps(scorer, optimizer, question, [batch], objective,
                                   torch.device('cpu'))
            assert math.isfinite(loss), loss
    assert all(torch.isfinite(parameter).all() for parameter in scorer.parameters())
    print('通过：真实训练步（含无正例批次）连续 10 步损失与参数有限')


if __name__ == '__main__':
    test_both_classes()
    test_single_class()
    test_extreme_null()
    test_random_against_reference()
    test_real_training_step_is_finite()
    print('全部通过')
