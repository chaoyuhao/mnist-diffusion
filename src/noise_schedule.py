"""
noise_schedule.py
=================
扩散模型的噪声调度（Noise Schedule）。

核心思想
--------
DDPM 定义了一个马尔可夫链，将数据逐步加噪至纯高斯噪声：

    q(x_t | x_{t-1}) = N(x_t; √(1 - β_t) * x_{t-1}, β_t * I)

其中 β_t ∈ (0, 1) 称为噪声调度系数。

定义辅助量（方便推导）：
    α_t     = 1 - β_t
    ᾱ_t    = ∏_{s=1}^{t} α_s   （累积乘积）

利用重参数化技巧，可以一步从 x_0 采样 x_t：

    x_t = √ᾱ_t * x_0 + √(1 - ᾱ_t) * ε,   ε ~ N(0, I)

这个公式是整个扩散模型的训练基础。

常见调度策略
------------
1. Linear Schedule（Ho et al. 2020）：β 从 β_start 线性增长到 β_end
2. Cosine Schedule（Nichol & Dhariwal 2021）：ᾱ_t 按余弦曲线衰减，
   避免线性调度在末尾噪声变化过快

本文件提供两种调度，均返回相同格式的字典供 Diffusion 类使用。
"""

import numpy as np


def linear_schedule(
    T: int = 1000,
    beta_start: float = 1e-4,
    beta_end: float = 0.02,
) -> dict:
    """
    线性噪声调度（DDPM 原论文）。

    参数
    ----
    T         : 扩散总步数
    beta_start: 第 1 步的噪声系数
    beta_end  : 第 T 步的噪声系数

    返回
    ----
    dict，包含以下 ndarray（均为 float32，长度 T+1，索引 0 为占位符）：
        betas        : β_t
        alphas       : α_t = 1 - β_t
        alphas_cumprod: ᾱ_t
        sqrt_alphas_cumprod        : √ᾱ_t
        sqrt_one_minus_alphas_cumprod: √(1 - ᾱ_t)
        posterior_variance         : β̃_t = β_t * (1 - ᾱ_{t-1}) / (1 - ᾱ_t)
    """
    # t=0 位置用 0 填充，有效步从 t=1 开始
    betas = np.zeros(T + 1, dtype=np.float64)
    betas[1:] = np.linspace(beta_start, beta_end, T)

    alphas = 1.0 - betas
    alphas_cumprod = np.cumprod(alphas)  # ᾱ_t，包含 t=0 的 1.0
    alphas_cumprod[0] = 1.0              # ᾱ_0 定义为 1

    alphas_cumprod_prev = np.empty_like(alphas_cumprod)
    alphas_cumprod_prev[0] = 1.0
    alphas_cumprod_prev[1:] = alphas_cumprod[:-1]  # ᾱ_{t-1}

    # 后验方差 β̃_t（用于 DDPM 反向采样）
    posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod + 1e-8)
    posterior_variance[1] = posterior_variance[2]   # t=1 时设为 t=2 的值

    return _build_schedule_dict(betas, alphas, alphas_cumprod, alphas_cumprod_prev, posterior_variance)


def cosine_schedule(T: int = 1000, s: float = 0.008) -> dict:
    """
    余弦噪声调度（Improved DDPM, Nichol & Dhariwal 2021）。

    ᾱ_t = f(t) / f(0)，其中
        f(t) = cos( (t/T + s) / (1 + s) * π/2 )²

    参数
    ----
    T: 扩散总步数
    s: 偏移系数，防止 β_t 在 t=0 处过小

    特点
    ----
    - 开头和结尾噪声变化更加平缓
    - 对于高分辨率图像比线性调度效果更好
    """
    t = np.arange(T + 1, dtype=np.float64)
    f_t = np.cos(((t / T) + s) / (1.0 + s) * np.pi / 2.0) ** 2
    alphas_cumprod = f_t / f_t[0]
    alphas_cumprod = np.clip(alphas_cumprod, 1e-8, 1.0)

    # 从 ᾱ_t 反推 β_t
    alphas_cumprod_prev = np.empty_like(alphas_cumprod)
    alphas_cumprod_prev[0] = 1.0
    alphas_cumprod_prev[1:] = alphas_cumprod[:-1]

    alphas = alphas_cumprod / alphas_cumprod_prev
    betas = 1.0 - alphas
    betas = np.clip(betas, 0.0, 0.999)

    posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod + 1e-8)
    posterior_variance[1] = posterior_variance[2]

    return _build_schedule_dict(betas, alphas, alphas_cumprod, alphas_cumprod_prev, posterior_variance)


def _build_schedule_dict(betas, alphas, alphas_cumprod, alphas_cumprod_prev, posterior_variance) -> dict:
    """将各调度量统一打包为 float32 字典。"""
    return {
        "betas":                          betas.astype(np.float32),
        "alphas":                         alphas.astype(np.float32),
        "alphas_cumprod":                 alphas_cumprod.astype(np.float32),
        "alphas_cumprod_prev":            alphas_cumprod_prev.astype(np.float32),
        "sqrt_alphas_cumprod":            np.sqrt(alphas_cumprod).astype(np.float32),
        "sqrt_one_minus_alphas_cumprod":  np.sqrt(1.0 - alphas_cumprod).astype(np.float32),
        "sqrt_recip_alphas":              np.sqrt(1.0 / (alphas + 1e-8)).astype(np.float32),
        "posterior_variance":             posterior_variance.astype(np.float32),
        "log_posterior_variance_clipped": np.log(np.maximum(posterior_variance, 1e-20)).astype(np.float32),
    }
