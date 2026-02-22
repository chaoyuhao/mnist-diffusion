"""
optimizer.py
============
纯 numpy 实现 Adam 优化器。

Adam（Adaptive Moment Estimation，Kingma & Ba 2015）
----------------------------------------------------
Adam 结合了动量（Momentum）和自适应学习率（RMSProp），是深度学习中
最常用的优化器。

更新规则（第 k 步）：
    m_k = β₁ · m_{k-1} + (1 - β₁) · g_k         # 一阶矩（梯度的指数移动平均）
    v_k = β₂ · v_{k-1} + (1 - β₂) · g_k²         # 二阶矩（梯度平方的指数移动平均）

    m̂_k = m_k / (1 - β₁^k)                         # 偏差修正
    v̂_k = v_k / (1 - β₂^k)

    θ_k = θ_{k-1} - lr · m̂_k / (√v̂_k + ε)

直觉解释：
  - 一阶矩：累积梯度方向，减少震荡（类似动量）
  - 二阶矩：自动调整每个参数的学习率（梯度大的参数学习率小，反之亦然）
"""

import numpy as np


class Adam:
    """
    Adam 优化器。

    Parameters
    ----------
    params : dict[str, np.ndarray]  — 可训练参数字典
    grads  : dict[str, np.ndarray]  — 对应梯度字典（键须与 params 一致）
    lr     : 学习率（默认 1e-3）
    beta1  : 一阶矩衰减率（默认 0.9）
    beta2  : 二阶矩衰减率（默认 0.999）
    eps    : 数值稳定项（默认 1e-8）
    weight_decay: L2 正则项系数（默认 0，即不使用）
    """

    def __init__(
        self,
        params: dict,
        grads:  dict,
        lr:     float = 1e-3,
        beta1:  float = 0.9,
        beta2:  float = 0.999,
        eps:    float = 1e-8,
        weight_decay: float = 0.0,
    ):
        assert params.keys() == grads.keys(), "params 与 grads 键集合不一致"

        self.params = params
        self.grads  = grads
        self.lr     = lr
        self.beta1  = beta1
        self.beta2  = beta2
        self.eps    = eps
        self.weight_decay = weight_decay

        self.t = 0  # 全局步数（用于偏差修正）

        # 初始化一阶矩和二阶矩为 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self):
        """用当前 grads 更新一步参数。"""
        self.t += 1
        # 偏差修正系数
        bc1 = 1.0 - self.beta1 ** self.t
        bc2 = 1.0 - self.beta2 ** self.t

        for k, g in self.grads.items():
            # 可选：L2 weight decay（相当于在梯度中加入 weight * param）
            if self.weight_decay > 0.0:
                g = g + self.weight_decay * self.params[k]

            # 更新矩估计
            self.m[k] = self.beta1 * self.m[k] + (1.0 - self.beta1) * g
            self.v[k] = self.beta2 * self.v[k] + (1.0 - self.beta2) * g * g

            # 偏差修正
            m_hat = self.m[k] / bc1
            v_hat = self.v[k] / bc2

            # 参数更新
            self.params[k] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

    def zero_grad(self):
        """清零梯度（必须在每次 backward 前调用）。"""
        for k in self.grads:
            self.grads[k][:] = 0.0

    def set_lr(self, lr: float):
        """动态调整学习率（用于学习率调度）。"""
        self.lr = lr


class CosineAnnealingLR:
    """
    余弦退火学习率调度。

    η_t = η_min + 0.5 * (η_max - η_min) * (1 + cos(π * t / T_max))

    思路：训练初期保持较大学习率探索参数空间，后期逐渐降低以精细收敛。
    """

    def __init__(self, optimizer: Adam, T_max: int, eta_min: float = 1e-6):
        self.optimizer = optimizer
        self.T_max = T_max
        self.eta_min = eta_min
        self.eta_max = optimizer.lr
        self.step_count = 0

    def step(self):
        self.step_count += 1
        t = min(self.step_count, self.T_max)
        lr = self.eta_min + 0.5 * (self.eta_max - self.eta_min) * (
            1.0 + np.cos(np.pi * t / self.T_max)
        )
        self.optimizer.set_lr(lr)
