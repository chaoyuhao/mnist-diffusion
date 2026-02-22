"""
diffusion.py
============
扩散过程的核心逻辑：前向加噪 + 训练损失计算。

DDPM（Denoising Diffusion Probabilistic Models，Ho et al. 2020）核心公式
------------------------------------------------------------------------

【前向过程（加噪）】
    q(x_t | x_{t-1}) = N(x_t; √(1-β_t) x_{t-1}, β_t I)

    利用重参数化，可以从 x_0 直接采样任意时刻 x_t：
    ┌─────────────────────────────────────────────────────────────────┐
    │  x_t = √ᾱ_t · x_0 + √(1-ᾱ_t) · ε,   ε ~ N(0, I)             │
    └─────────────────────────────────────────────────────────────────┘
    其中 ᾱ_t = ∏_{s=1}^{t} (1 - β_s)

【训练目标（去噪）】
    网络 ε_θ(x_t, t) 预测噪声 ε，损失为 MSE：
    ┌─────────────────────────────────────────────────────────────────┐
    │  L = E_{x_0, ε, t} [ || ε - ε_θ(x_t, t) ||² ]                │
    └─────────────────────────────────────────────────────────────────┘

【反向过程（去噪采样）—— 见 sampler.py】
    p_θ(x_{t-1} | x_t) = N(x_{t-1}; μ_θ(x_t, t), σ_t² I)

    其中均值：
    μ_θ(x_t, t) = 1/√α_t * ( x_t - β_t/√(1-ᾱ_t) · ε_θ(x_t, t) )
"""

import numpy as np
from .noise_schedule import linear_schedule, cosine_schedule


class GaussianDiffusion:
    """
    封装扩散过程的所有核心操作。

    Parameters
    ----------
    T            : 扩散总步数（默认 1000）
    schedule_type: "linear" 或 "cosine"
    """

    def __init__(self, T: int = 1000, schedule_type: str = "linear"):
        self.T = T
        if schedule_type == "linear":
            schedule = linear_schedule(T)
        elif schedule_type == "cosine":
            schedule = cosine_schedule(T)
        else:
            raise ValueError(f"未知调度类型: {schedule_type}，请选择 'linear' 或 'cosine'")

        # 将调度量存为实例属性，方便访问
        for k, v in schedule.items():
            setattr(self, k, v)

    # ------------------------------------------------------------------
    # 前向过程：q(x_t | x_0)
    # ------------------------------------------------------------------

    def q_sample(
        self,
        x0: np.ndarray,
        t: np.ndarray,
        noise: np.ndarray = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        从 x_0 采样 x_t（前向加噪）。

        公式：x_t = √ᾱ_t · x_0 + √(1-ᾱ_t) · ε

        Parameters
        ----------
        x0: (B, D) — 原始干净图像（已展平）
        t : (B,)   — 每个样本对应的时间步（整数，1~T）
        noise: (B, D) — 可选，外部指定噪声；否则自动采样

        Returns
        -------
        x_t   : (B, D) — 加噪后的样本
        noise : (B, D) — 实际使用的噪声（训练时作为预测目标）
        """
        if noise is None:
            noise = np.random.randn(*x0.shape).astype(np.float32)

        # 从调度表中取出对应 t 的系数，reshape 为 (B, 1) 便于广播
        sqrt_ab = self.sqrt_alphas_cumprod[t][:, None]        # √ᾱ_t
        sqrt_1ab = self.sqrt_one_minus_alphas_cumprod[t][:, None]  # √(1-ᾱ_t)

        x_t = sqrt_ab * x0 + sqrt_1ab * noise
        return x_t, noise

    # ------------------------------------------------------------------
    # 训练损失
    # ------------------------------------------------------------------

    def training_loss(
        self,
        model_forward,
        x0: np.ndarray,
        t: np.ndarray = None,
    ) -> tuple[float, np.ndarray, np.ndarray]:
        """
        计算单个 mini-batch 的训练损失（MSE）。

        流程：
          1. 随机采样时间步 t（如未提供）
          2. 采样高斯噪声 ε
          3. 前向加噪：x_t = √ᾱ_t · x_0 + √(1-ᾱ_t) · ε
          4. 网络预测噪声：ε_pred = ε_θ(x_t, t)
          5. 损失：L = mean(||ε - ε_pred||²)

        Parameters
        ----------
        model_forward : callable，输入 (x_t, t) 输出预测噪声，形状 (B, D)
        x0            : (B, D) — 原始图像，像素值归一化到 [-1, 1]
        t             : (B,)   — 可选时间步；None 则均匀随机采样

        Returns
        -------
        loss    : 标量 float
        x_t     : 加噪后的图像（供调试可视化）
        noise   : 真实噪声
        """
        B = x0.shape[0]
        if t is None:
            t = np.random.randint(1, self.T + 1, size=(B,))

        x_t, noise = self.q_sample(x0, t)

        # 网络预测
        noise_pred = model_forward(x_t, t)

        # MSE 损失
        diff = noise_pred - noise
        loss = float(np.mean(diff ** 2))

        # 损失对 noise_pred 的梯度：d/d(noise_pred) MSE = 2*(noise_pred - noise) / (B*D)
        dloss_dnoise_pred = 2.0 * diff / (B * x0.shape[1])

        return loss, x_t, noise, dloss_dnoise_pred

    # ------------------------------------------------------------------
    # 工具方法
    # ------------------------------------------------------------------

    def predict_x0_from_noise(
        self, x_t: np.ndarray, t: np.ndarray, noise_pred: np.ndarray
    ) -> np.ndarray:
        """
        根据预测噪声还原 x̂_0：
            x̂_0 = (x_t - √(1-ᾱ_t) · ε_pred) / √ᾱ_t
        """
        sqrt_ab = self.sqrt_alphas_cumprod[t][:, None]
        sqrt_1ab = self.sqrt_one_minus_alphas_cumprod[t][:, None]
        return (x_t - sqrt_1ab * noise_pred) / (sqrt_ab + 1e-8)

    def get_posterior_mean_variance(
        self, x_t: np.ndarray, t: np.ndarray, noise_pred: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        计算后验分布 p_θ(x_{t-1}|x_t) 的均值与方差。

        均值：μ_θ = 1/√α_t * ( x_t - β_t/√(1-ᾱ_t) · ε_pred )
        方差：β̃_t（来自噪声调度）
        """
        beta_t     = self.betas[t][:, None]
        sqrt_ra    = self.sqrt_recip_alphas[t][:, None]
        sqrt_1ab   = self.sqrt_one_minus_alphas_cumprod[t][:, None]
        post_var   = self.posterior_variance[t][:, None]

        mu = sqrt_ra * (x_t - beta_t / sqrt_1ab * noise_pred)
        return mu, post_var
