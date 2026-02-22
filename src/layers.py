"""
layers.py
=========
纯 numpy 实现神经网络基础层。

每一层提供：
  - forward(x)  : 前向传播，计算输出，缓存中间量
  - backward(dout): 反向传播，返回对输入的梯度，同时累积参数梯度
  - params       : 存储可训练参数 (dict: name -> ndarray)
  - grads        : 存储对应梯度 (dict: name -> ndarray)

反向传播遵循链式法则（Chain Rule）：
    如果 y = f(x)，loss = L(y)
    则 dL/dx = dL/dy · dy/dx
"""

import numpy as np


class Linear:
    """
    全连接层：y = x @ W + b
    形状：x (B, D_in) -> y (B, D_out)

    参数：
        W: (D_in, D_out)
        b: (D_out,)

    梯度推导：
        dL/dW = x^T @ dout        形状同 W
        dL/db = sum(dout, axis=0) 形状同 b
        dL/dx = dout @ W^T        形状同 x
    """

    def __init__(self, in_features: int, out_features: int):
        # Kaiming 初始化：适合 ReLU/GELU 激活
        std = np.sqrt(2.0 / in_features)
        self.params = {
            "W": np.random.randn(in_features, out_features).astype(np.float32) * std,
            "b": np.zeros(out_features, dtype=np.float32),
        }
        self.grads = {
            "W": np.zeros_like(self.params["W"]),
            "b": np.zeros_like(self.params["b"]),
        }
        self.x = None  # 缓存输入

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.x = x
        return x @ self.params["W"] + self.params["b"]

    def backward(self, dout: np.ndarray) -> np.ndarray:
        # 注意：grads 累积（+=），优化器会在 step 后清零
        self.grads["W"] += self.x.T @ dout
        self.grads["b"] += dout.sum(axis=0)
        return dout @ self.params["W"].T

    def zero_grad(self):
        for k in self.grads:
            self.grads[k][:] = 0.0


class LayerNorm:
    """
    层归一化：LN(x) = γ * (x - μ) / (σ + ε) + β
    归一化沿最后一维（feature 维）进行。

    为什么用 LayerNorm？
    - BatchNorm 在 batch 维归一化，不适合小 batch
    - LayerNorm 在 feature 维归一化，更稳定
    - 扩散模型中常用 GroupNorm / LayerNorm

    梯度推导（参考 CS231n Layer Normalization Notes）：
        设 x̂ = (x - μ) / σ
        dL/dγ = sum(dout * x̂)
        dL/dβ = sum(dout)
        dL/dx = γ/σ * (dout - mean(dout) - x̂ * mean(dout * x̂))
    """

    def __init__(self, normalized_shape: int, eps: float = 1e-5):
        self.eps = eps
        self.params = {
            "gamma": np.ones(normalized_shape, dtype=np.float32),
            "beta":  np.zeros(normalized_shape, dtype=np.float32),
        }
        self.grads = {
            "gamma": np.zeros(normalized_shape, dtype=np.float32),
            "beta":  np.zeros(normalized_shape, dtype=np.float32),
        }
        # 缓存
        self.x_hat = None
        self.inv_std = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        mu = x.mean(axis=-1, keepdims=True)
        var = x.var(axis=-1, keepdims=True)
        self.inv_std = 1.0 / np.sqrt(var + self.eps)
        self.x_hat = (x - mu) * self.inv_std
        return self.params["gamma"] * self.x_hat + self.params["beta"]

    def backward(self, dout: np.ndarray) -> np.ndarray:
        gamma = self.params["gamma"]
        x_hat = self.x_hat
        N = dout.shape[-1]  # feature 维大小

        # 参数梯度
        self.grads["gamma"] += (dout * x_hat).sum(axis=tuple(range(dout.ndim - 1)))
        self.grads["beta"]  += dout.sum(axis=tuple(range(dout.ndim - 1)))

        # 输入梯度
        dx_hat = dout * gamma
        dx = self.inv_std / N * (
            N * dx_hat
            - dx_hat.sum(axis=-1, keepdims=True)
            - x_hat * (dx_hat * x_hat).sum(axis=-1, keepdims=True)
        )
        return dx

    def zero_grad(self):
        for k in self.grads:
            self.grads[k][:] = 0.0


class Dropout:
    """
    Dropout：训练时以概率 p 随机置零，推断时不操作。
    使用 inverted dropout（除以 1-p 保持期望不变）。
    """

    def __init__(self, p: float = 0.1):
        self.p = p
        self.mask = None
        self.training = True

    def forward(self, x: np.ndarray) -> np.ndarray:
        if not self.training or self.p == 0.0:
            return x
        self.mask = (np.random.rand(*x.shape) > self.p).astype(np.float32)
        return x * self.mask / (1.0 - self.p)

    def backward(self, dout: np.ndarray) -> np.ndarray:
        if not self.training or self.p == 0.0:
            return dout
        return dout * self.mask / (1.0 - self.p)

    # Dropout 没有可训练参数
    params = {}
    grads = {}

    def zero_grad(self):
        pass


class Embedding:
    """
    嵌入层：将整数索引映射到稠密向量。
    用于时间步 t 的嵌入。

    形状：idx (B,) -> out (B, embed_dim)

    梯度推导（稀疏更新）：
        dL/dW[idx[i]] += dout[i]
    """

    def __init__(self, num_embeddings: int, embed_dim: int):
        self.params = {
            "W": np.random.randn(num_embeddings, embed_dim).astype(np.float32) * 0.02
        }
        self.grads = {
            "W": np.zeros_like(self.params["W"])
        }
        self.idx = None

    def forward(self, idx: np.ndarray) -> np.ndarray:
        self.idx = idx
        return self.params["W"][idx]

    def backward(self, dout: np.ndarray) -> np.ndarray:
        np.add.at(self.grads["W"], self.idx, dout)
        # 嵌入层没有"对输入的梯度"（输入是离散整数）
        return None

    def zero_grad(self):
        self.grads["W"][:] = 0.0
