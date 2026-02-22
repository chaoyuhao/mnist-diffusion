"""
network.py
==========
用纯 numpy 实现扩散模型的去噪网络（Denoising Network）。

架构选择
--------
MNIST 图像 28×28 = 784 维，我们使用带时间条件的 MLP（而非 U-Net），
更利于理解核心去噪概念，且可以在 CPU 上合理训练。

结构：
    x_t (B,784) ──→ 嵌入层 ──→ [ResBlock × N] ──→ Linear ──→ ε̂ (B,784)
    t   (B,)    ──→ 时间嵌入 ──→ 注入每个 ResBlock

时间嵌入（Sinusoidal Position Encoding）
-----------------------------------------
借用 Transformer 的位置编码思想，将标量时间步 t 编码为向量：

    PE(t, 2i)   = sin(t / 10000^(2i/d))
    PE(t, 2i+1) = cos(t / 10000^(2i/d))

这样网络能够区分不同噪声水平，进而根据时间步调整去噪策略。

ResBlock（残差块）
------------------
    h = x
    h = LN(h) → Linear → GELU → Linear
    h = h + Linear(t_emb)     ← 时间条件注入
    out = x + h                ← 残差连接

残差连接（Skip Connection）有助于：
  1. 缓解梯度消失
  2. 允许网络学习"残差"（增量），更容易优化

所有层均手动实现前向/反向传播，便于学习。
"""

import numpy as np
from .layers import Linear, LayerNorm
from .activations import GELU, SiLU


# ──────────────────────────────────────────────────────────────
# 正弦时间嵌入（无参数，不需要反向传播）
# ──────────────────────────────────────────────────────────────

def sinusoidal_embedding(t: np.ndarray, dim: int) -> np.ndarray:
    """
    将整数时间步 t 编码为 dim 维向量。

    Parameters
    ----------
    t   : (B,)  整数时间步
    dim : 嵌入维度（必须为偶数）

    Returns
    -------
    emb : (B, dim)
    """
    assert dim % 2 == 0, "dim 必须为偶数"
    half = dim // 2
    # 频率：omega_i = 1 / 10000^(2i/dim)
    freqs = np.exp(-np.arange(half, dtype=np.float32) * np.log(10000.0) / half)
    # t (B,) × freqs (half,) → (B, half)
    args = t[:, None].astype(np.float32) * freqs[None, :]
    emb = np.concatenate([np.sin(args), np.cos(args)], axis=-1)  # (B, dim)
    return emb


# ──────────────────────────────────────────────────────────────
# 时间嵌入投影（有参数）
# ──────────────────────────────────────────────────────────────

class TimeEmbedding:
    """
    时间嵌入：Sinusoidal → Linear → SiLU → Linear

    输入：t (B,) 整数时间步
    输出：emb (B, model_dim)
    """

    def __init__(self, sin_dim: int, model_dim: int):
        """
        sin_dim  : 正弦嵌入维度（建议 = model_dim）
        model_dim: 最终输出维度
        """
        self.sin_dim = sin_dim
        self.fc1 = Linear(sin_dim, model_dim * 4)
        self.act = SiLU()
        self.fc2 = Linear(model_dim * 4, model_dim)

        # 汇总所有子层
        self._layers = [self.fc1, self.fc2]

    @property
    def params(self):
        p = {}
        for i, layer in enumerate(self._layers):
            for k, v in layer.params.items():
                p[f"time_emb.fc{i+1}.{k}"] = v
        return p

    @property
    def grads(self):
        g = {}
        for i, layer in enumerate(self._layers):
            for k, v in layer.grads.items():
                g[f"time_emb.fc{i+1}.{k}"] = v
        return g

    def zero_grad(self):
        for layer in self._layers:
            layer.zero_grad()
        self.act.x = None

    def forward(self, t: np.ndarray) -> np.ndarray:
        emb = sinusoidal_embedding(t, self.sin_dim)  # (B, sin_dim)
        emb = self.fc1.forward(emb)                   # (B, model_dim*4)
        emb = self.act.forward(emb)
        emb = self.fc2.forward(emb)                   # (B, model_dim)
        return emb

    def backward(self, demb: np.ndarray) -> None:
        """时间嵌入对 t 不需要反向（t 是离散输入）"""
        demb = self.fc2.backward(demb)
        demb = self.act.backward(demb)
        self.fc1.backward(demb)


# ──────────────────────────────────────────────────────────────
# 残差 MLP 块
# ──────────────────────────────────────────────────────────────

class ResMLPBlock:
    """
    残差 MLP 块，带时间条件注入。

    Forward:
        h = LN(x)
        h = fc1(h) → GELU → fc2(h)
        h = h + t_proj(t_emb)    ← 加入时间信息
        out = x + h               ← 残差连接

    Parameters
    ----------
    dim      : 特征维度
    model_dim: 时间嵌入维度（由 TimeEmbedding 输出）
    """

    def __init__(self, dim: int, model_dim: int):
        self.ln   = LayerNorm(dim)
        self.fc1  = Linear(dim, dim * 2)
        self.act  = GELU()
        self.fc2  = Linear(dim * 2, dim)
        self.t_proj = Linear(model_dim, dim)

        self._named_layers = [
            ("ln",     self.ln),
            ("fc1",    self.fc1),
            ("fc2",    self.fc2),
            ("t_proj", self.t_proj),
        ]

        # 前向缓存
        self._cache = {}

    @property
    def params(self):
        p = {}
        for name, layer in self._named_layers:
            for k, v in layer.params.items():
                p[f"{name}.{k}"] = v
        return p

    @property
    def grads(self):
        g = {}
        for name, layer in self._named_layers:
            for k, v in layer.grads.items():
                g[f"{name}.{k}"] = v
        return g

    def zero_grad(self):
        for _, layer in self._named_layers:
            layer.zero_grad()

    def forward(self, x: np.ndarray, t_emb: np.ndarray) -> np.ndarray:
        """
        x     : (B, dim)
        t_emb : (B, model_dim)
        """
        self._cache["x"] = x

        h = self.ln.forward(x)                   # (B, dim)
        h = self.fc1.forward(h)                  # (B, dim*2)
        h = self.act.forward(h)
        h = self.fc2.forward(h)                  # (B, dim)

        t_cond = self.t_proj.forward(t_emb)      # (B, dim) 时间条件
        h = h + t_cond
        self._cache["h_before_skip"] = h

        return x + h                             # 残差连接

    def backward(self, dout: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Returns
        -------
        dx    : 对输入 x 的梯度
        dt_emb: 对时间嵌入的梯度
        """
        # 残差分支：dout 同时流向 x 和 h
        dh = dout  # d(x+h)/dh = 1
        dx = dout  # d(x+h)/dx = 1（残差直连）

        # 时间投影梯度
        dt_emb = self.t_proj.backward(dh)

        # MLP 分支反向
        dh = self.fc2.backward(dh)
        dh = self.act.backward(dh)
        dh = self.fc1.backward(dh)
        dh = self.ln.backward(dh)

        dx = dx + dh                             # 来自 LN 分支的梯度汇合
        return dx, dt_emb


# ──────────────────────────────────────────────────────────────
# 完整去噪网络
# ──────────────────────────────────────────────────────────────

class DenoiseMLP:
    """
    用于 MNIST 的 MLP 去噪网络。

    Architecture:
        x_t (B, 784) + t (B,)
          ↓
        Input Projection: Linear(784 → hidden_dim)
          ↓
        Time Embedding: Sinusoidal(T) → Linear → SiLU → Linear
          ↓
        [ResMLPBlock] × num_blocks
          ↓
        LN → Linear(hidden_dim → 784)
          ↓
        ε̂ (B, 784)

    Parameters
    ----------
    image_size : 图像展平后的维度，MNIST = 784
    hidden_dim : 隐藏层维度
    num_blocks : 残差块数量
    T          : 最大时间步（用于时间嵌入维度）
    """

    def __init__(
        self,
        image_size: int = 784,
        hidden_dim: int = 256,
        num_blocks: int = 4,
        T: int = 1000,
    ):
        self.image_size = image_size
        self.hidden_dim = hidden_dim

        # 输入投影
        self.in_proj = Linear(image_size, hidden_dim)

        # 时间嵌入
        self.time_embed = TimeEmbedding(sin_dim=hidden_dim, model_dim=hidden_dim)

        # 残差块
        self.blocks = [ResMLPBlock(hidden_dim, hidden_dim) for _ in range(num_blocks)]

        # 输出
        self.out_ln = LayerNorm(hidden_dim)
        self.out_proj = Linear(hidden_dim, image_size)

        # 初始化输出层为 0（让网络初始预测接近 0 噪声，稳定训练）
        self.out_proj.params["W"][:] = 0.0

    # ──────────────────────────────────────────────
    # 参数/梯度字典（供优化器使用）
    # ──────────────────────────────────────────────

    def _iter_layers(self):
        yield "in_proj",  self.in_proj
        yield "out_ln",   self.out_ln
        yield "out_proj", self.out_proj
        for i, blk in enumerate(self.blocks):
            for name, layer in blk._named_layers:
                yield f"block{i}.{name}", layer
        for i, layer in enumerate(self.time_embed._layers):
            yield f"time_embed.fc{i+1}", layer

    def get_params_and_grads(self) -> tuple[dict, dict]:
        """返回所有可训练参数和梯度的扁平字典（供优化器使用）。"""
        params, grads = {}, {}
        for path, layer in self._iter_layers():
            for k in layer.params:
                params[f"{path}.{k}"] = layer.params[k]
                grads[f"{path}.{k}"]  = layer.grads[k]
        return params, grads

    def zero_grad(self):
        for _, layer in self._iter_layers():
            layer.zero_grad()
        self.time_embed.act.x = None

    def num_params(self) -> int:
        params, _ = self.get_params_and_grads()
        return sum(v.size for v in params.values())

    # ──────────────────────────────────────────────
    # 前向传播
    # ──────────────────────────────────────────────

    def forward(self, x_t: np.ndarray, t: np.ndarray) -> np.ndarray:
        """
        Parameters
        ----------
        x_t : (B, 784) — 加噪图像
        t   : (B,)     — 时间步（整数）

        Returns
        -------
        noise_pred : (B, 784) — 预测噪声
        """
        # 时间嵌入（提前计算，供所有 Block 共享）
        t_emb = self.time_embed.forward(t)    # (B, hidden_dim)

        # 输入投影
        h = self.in_proj.forward(x_t)         # (B, hidden_dim)

        # 残差块
        self._t_emb = t_emb
        for block in self.blocks:
            h = block.forward(h, t_emb)

        # 输出
        h = self.out_ln.forward(h)
        noise_pred = self.out_proj.forward(h)
        return noise_pred

    # ──────────────────────────────────────────────
    # 反向传播
    # ──────────────────────────────────────────────

    def backward(self, d_noise_pred: np.ndarray) -> None:
        """
        Parameters
        ----------
        d_noise_pred : (B, 784) — 损失对预测噪声的梯度

        此方法将梯度逐层反向传播，并累积到各层的 .grads 中。
        """
        dh = self.out_proj.backward(d_noise_pred)
        dh = self.out_ln.backward(dh)

        # 逆序遍历残差块
        dt_emb_total = np.zeros_like(self._t_emb)
        for block in reversed(self.blocks):
            dh, dt_emb = block.backward(dh)
            dt_emb_total += dt_emb

        # 输入投影梯度
        self.in_proj.backward(dh)

        # 时间嵌入反向传播
        self.time_embed.backward(dt_emb_total)

    # ──────────────────────────────────────────────
    # 推断时调用（同 forward，保留接口）
    # ──────────────────────────────────────────────

    def __call__(self, x_t: np.ndarray, t: np.ndarray) -> np.ndarray:
        return self.forward(x_t, t)
