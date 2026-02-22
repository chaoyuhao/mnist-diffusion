"""
activations.py
==============
纯 numpy 实现常用激活函数，每个函数提供前向（forward）和反向（backward）两个方法。

激活函数负责为网络引入非线性，是神经网络能够拟合复杂函数的关键。
"""

import numpy as np


class ReLU:
    """
    ReLU(x) = max(0, x)
    导数: d/dx ReLU(x) = 1 if x > 0 else 0
    """

    def __init__(self):
        self.mask = None  # 缓存前向传播时的掩码，供反向传播使用

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.mask = (x > 0)
        return x * self.mask

    def backward(self, dout: np.ndarray) -> np.ndarray:
        return dout * self.mask

    def __call__(self, x):
        return self.forward(x)


class GELU:
    """
    GELU(x) = x * Φ(x)，其中 Φ 为标准正态分布的 CDF。
    近似实现（Hendrycks & Gimpel 2016）：
        GELU(x) ≈ 0.5 * x * (1 + tanh(√(2/π) * (x + 0.044715 * x³)))

    GELU 比 ReLU 更平滑，常见于 Transformer / 扩散模型。
    """

    def __init__(self):
        self.x = None
        self.tanh_out = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.x = x
        k = np.sqrt(2.0 / np.pi)
        inner = k * (x + 0.044715 * x ** 3)
        self.tanh_out = np.tanh(inner)
        return 0.5 * x * (1.0 + self.tanh_out)

    def backward(self, dout: np.ndarray) -> np.ndarray:
        x = self.x
        k = np.sqrt(2.0 / np.pi)
        inner = k * (x + 0.044715 * x ** 3)
        tanh_val = self.tanh_out
        sech2 = 1.0 - tanh_val ** 2   # sech²(inner)
        d_inner = k * (1.0 + 3 * 0.044715 * x ** 2)
        # d/dx GELU = 0.5*(1+tanh) + 0.5*x * sech²(inner) * d_inner
        dgelu = 0.5 * (1.0 + tanh_val) + 0.5 * x * sech2 * d_inner
        return dout * dgelu

    def __call__(self, x):
        return self.forward(x)


class Sigmoid:
    """
    σ(x) = 1 / (1 + e^{-x})
    导数: σ'(x) = σ(x) * (1 - σ(x))
    """

    def __init__(self):
        self.out = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.out = 1.0 / (1.0 + np.exp(-x))
        return self.out

    def backward(self, dout: np.ndarray) -> np.ndarray:
        return dout * self.out * (1.0 - self.out)

    def __call__(self, x):
        return self.forward(x)


class SiLU:
    """
    SiLU(x) = x * σ(x)  (Swish)
    在扩散模型 U-Net 中非常常见。
    导数: d/dx SiLU(x) = σ(x) + x * σ(x) * (1 - σ(x))
                        = σ(x) * (1 + x * (1 - σ(x)))
    """

    def __init__(self):
        self.x = None
        self.sig = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.x = x
        self.sig = 1.0 / (1.0 + np.exp(-x))
        return x * self.sig

    def backward(self, dout: np.ndarray) -> np.ndarray:
        sig = self.sig
        x = self.x
        grad = sig * (1.0 + x * (1.0 - sig))
        return dout * grad

    def __call__(self, x):
        return self.forward(x)
