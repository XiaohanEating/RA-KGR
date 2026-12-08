"""证据链相容性模型 c_θ 与链长风险 g_ψ。"""
import numpy as np
import torch
import torch.nn as nn


class ChainScorer(nn.Module):
    """c_θ(q, t1, t2)：两条相邻三元组构成回答问题的一条链上相邻两跳的概率。

    φ 把每条三元组的特征映到隐空间（与 SubgraphRAG 的打分网络第一层同构，可用它
    初始化）；ρ 以 [x1; x2; x1⊙x2; x1−x2; 方向独热] 为输入给出 logit。
    """

    def __init__(self, feature_size, hidden=1024, joint=512):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(feature_size, hidden), nn.ReLU())
        self.rho = nn.Sequential(
            nn.Linear(4 * hidden + 4, joint), nn.ReLU(), nn.Linear(joint, 1))
        self.direction = torch.eye(4)
        # 列表损失里的「没有后继」选项的 logit。
        self.null = nn.Parameter(torch.zeros(1))

    def init_from_base(self, base_model):
        """用基础检索器打分网络的第一层初始化 φ。输入比基础检索器多出来的维度
        （邻域摘要）对应的权重置零，初始行为与基础检索器的第一层完全相同。"""
        first = base_model.pred[0]
        assert self.phi[0].in_features >= first.in_features
        with torch.no_grad():
            self.phi[0].weight.zero_()
            self.phi[0].weight[:, :first.in_features].copy_(first.weight)
            self.phi[0].bias.copy_(first.bias)

    def _joint(self, hidden, i_idx, j_idx, dir_idx):
        direction = self.direction.to(hidden.device)[dir_idx]
        return torch.cat([
            hidden[i_idx], hidden[j_idx],
            hidden[i_idx] * hidden[j_idx], hidden[i_idx] - hidden[j_idx],
            direction], dim=1)

    def forward(self, features, i_idx, j_idx, dir_idx):
        """features [N, D]；其余为相邻对的下标数组。返回 logit [P]。"""
        return self.rho(self._joint(self.phi(features), i_idx, j_idx, dir_idx)).reshape(-1)

    def start(self, question):
        """推理前的准备：整道题只算一次全部候选的隐表示（不带梯度），返回逐块打分的函数。"""
        with torch.no_grad():
            hidden = self.phi(question['features'])

        def score(i_idx, j_idx, dir_idx):
            return self.rho(self._joint(hidden, i_idx, j_idx, dir_idx)).reshape(-1)
        return score


class ChainLengthGate:
    """g_ψ(q)：推理链需要两跳及以上的概率。逻辑回归，输入是问题嵌入与前 M 条候选
    基础得分的分位数、候选总数的对数、主题实体个数。"""

    QUANTILES = (0., 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.)

    @staticmethod
    def features(q_emb, scores, num_topic, anchors):
        top = np.sort(np.asarray(scores, dtype=np.float64))[::-1][:anchors]
        grid = np.quantile(top, ChainLengthGate.QUANTILES) if len(top) else np.zeros(len(ChainLengthGate.QUANTILES))
        return np.concatenate([
            np.asarray(q_emb, dtype=np.float32).reshape(-1), grid.astype(np.float32),
            [np.log1p(len(scores)), np.log1p(num_topic)]])

    def __init__(self, anchors=300, C=1.0):
        from sklearn.linear_model import LogisticRegression

        self.anchors = anchors
        self.model = LogisticRegression(C=C, max_iter=2000)

    def fit(self, X, y):
        self.model.fit(X, np.asarray(y))
        return self

    def __call__(self, X):
        """接受单个特征向量或二维数组，返回概率。"""
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        return self.model.predict_proba(X)[:, 1]
