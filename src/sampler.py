"""
sampler.py
==========
DDPM 反向采样（生成过程）。

反向过程原理
------------
训练好 ε_θ 后，我们从纯高斯噪声 x_T ~ N(0, I) 出发，
逐步去噪直到生成干净图像 x_0：

    p_θ(x_{t-1} | x_t) = N(x_{t-1}; μ_θ(x_t, t), σ_t² I)

其中均值（由预测噪声推导）：
    μ_θ(x_t, t) = 1/√α_t · (x_t - β_t/√(1-ᾱ_t) · ε_θ(x_t, t))

方差：
    σ_t² = β̃_t = β_t · (1 - ᾱ_{t-1}) / (1 - ᾱ_t)   （后验方差）

采样一步：
    x_{t-1} = μ_θ(x_t, t) + σ_t · z,   z ~ N(0, I)（t > 1 时加噪）
    x_0      = μ_θ(x_1, 1)              （最后一步不加噪）

DDPM 需要 T 步去噪，速度较慢，但实现最简单，适合入门理解。

进阶：DDIM（见注释）
--------------------
DDIM（Song et al. 2020）通过确定性采样轨迹将步数从 T=1000 降至 20~50，
且不需要重新训练，这里作为扩展练习给出说明。
"""

import numpy as np
from tqdm import tqdm
from .diffusion import GaussianDiffusion
from .network import DenoiseMLP


class DDPMSampler:
    """
    DDPM 标准采样器：从 x_T 逐步反向去噪到 x_0。

    Parameters
    ----------
    model    : DenoiseMLP — 训练好的去噪网络
    diffusion: GaussianDiffusion — 扩散过程（包含调度系数）
    """

    def __init__(self, model: DenoiseMLP, diffusion: GaussianDiffusion):
        self.model     = model
        self.diffusion = diffusion

    @property
    def T(self):
        return self.diffusion.T

    def p_sample_step(
        self,
        x_t:          np.ndarray,
        t_scalar:     int,
        clip_denoised: bool = True,
    ) -> np.ndarray:
        """
        DDPM 反向一步：x_t → x_{t-1}。

        Parameters
        ----------
        x_t         : (B, D) 当前时刻的带噪样本
        t_scalar    : 当前时间步（标量整数）
        clip_denoised: 是否将预测的 x̂_0 裁剪到 [-1, 1]

        Returns
        -------
        x_prev : (B, D) 上一时刻样本
        """
        B = x_t.shape[0]
        t_batch = np.full((B,), t_scalar, dtype=np.int32)  # (B,) 全部为 t

        # 预测噪声
        eps_pred = self.model(x_t, t_batch)  # (B, D)

        # 可选：通过 x̂_0 做裁剪（改善样本质量）
        if clip_denoised:
            x0_pred = self.diffusion.predict_x0_from_noise(x_t, t_batch, eps_pred)
            x0_pred = np.clip(x0_pred, -1.0, 1.0)
            # 用裁剪后的 x̂_0 重新推算噪声
            sqrt_ab  = self.diffusion.sqrt_alphas_cumprod[t_batch][:, None]
            sqrt_1ab = self.diffusion.sqrt_one_minus_alphas_cumprod[t_batch][:, None]
            eps_pred = (x_t - sqrt_ab * x0_pred) / (sqrt_1ab + 1e-8)

        # 计算后验均值
        mu, post_var = self.diffusion.get_posterior_mean_variance(x_t, t_batch, eps_pred)

        # 加噪（最后一步 t=1 不加噪声）
        if t_scalar > 1:
            z = np.random.randn(*x_t.shape).astype(np.float32)
            x_prev = mu + np.sqrt(post_var) * z
        else:
            x_prev = mu

        return x_prev

    def sample(
        self,
        n_samples:    int = 16,
        image_size:   int = 784,
        clip_denoised: bool = True,
        return_trajectory: bool = False,
        verbose:      bool = True,
    ) -> np.ndarray:
        """
        从纯噪声生成 n_samples 张图像。

        Parameters
        ----------
        n_samples         : 生成样本数
        image_size        : 图像展平维度（MNIST=784）
        clip_denoised     : 是否裁剪 x̂_0
        return_trajectory : 是否返回完整去噪轨迹（用于可视化）
        verbose           : 是否显示 tqdm 进度条

        Returns
        -------
        x_0   : (n_samples, image_size) 生成的图像
        trajectory（可选）: list of (n_samples, image_size)，每 50 步记录一次
        """
        # 从纯高斯噪声出发
        x = np.random.randn(n_samples, image_size).astype(np.float32)

        trajectory = []
        steps = range(self.T, 0, -1)
        if verbose:
            steps = tqdm(steps, desc="DDPM 采样", total=self.T)

        for t in steps:
            x = self.p_sample_step(x, t, clip_denoised=clip_denoised)
            if return_trajectory and (t % 50 == 0 or t == 1):
                trajectory.append(x.copy())

        if return_trajectory:
            return x, trajectory
        return x


class DDIMSampler:
    """
    DDIM 确定性采样器（Denoising Diffusion Implicit Models，Song et al. 2020）。

    DDIM 重写了反向过程，不再依赖马尔可夫链，而是直接跳步：
    ┌─────────────────────────────────────────────────────────────────────────┐
    │  x_{τ_{i-1}} = √ᾱ_{τ_{i-1}} · x̂_0 + √(1-ᾱ_{τ_{i-1}}-η²σ²) · ε_pred  │
    │               + η · σ · z                                               │
    └─────────────────────────────────────────────────────────────────────────┘
    其中 η=0 对应完全确定性（DDIM），η=1 对应 DDPM。

    优势：只需 20~50 步即可获得与 DDPM（1000步）相近的质量！

    Parameters
    ----------
    model     : DenoiseMLP
    diffusion : GaussianDiffusion
    ddim_steps: 实际使用的采样步数（默认 50）
    eta       : 随机性系数（0=确定性，1=DDPM等价）
    """

    def __init__(
        self,
        model:      DenoiseMLP,
        diffusion:  GaussianDiffusion,
        ddim_steps: int   = 50,
        eta:        float = 0.0,
    ):
        self.model      = model
        self.diffusion  = diffusion
        self.eta        = eta

        # 从 [1, T] 均匀选取 ddim_steps 个时间步（子序列）
        self.ddim_timesteps = np.linspace(1, diffusion.T, ddim_steps, dtype=int)[::-1]

    def sample(
        self,
        n_samples:    int = 16,
        image_size:   int = 784,
        verbose:      bool = True,
    ) -> np.ndarray:
        """DDIM 采样，返回 (n_samples, image_size) 图像。"""
        x = np.random.randn(n_samples, image_size).astype(np.float32)

        steps = self.ddim_timesteps
        if verbose:
            steps = tqdm(range(len(self.ddim_timesteps)), desc="DDIM 采样")
            steps = [self.ddim_timesteps[i] for i in steps]

        for i, t in enumerate(self.ddim_timesteps):
            t_batch = np.full((n_samples,), t, dtype=np.int32)
            eps_pred = self.model(x, t_batch)

            # 预测 x̂_0
            ab_t  = self.diffusion.alphas_cumprod[t]
            x0_pred = (x - np.sqrt(1 - ab_t) * eps_pred) / (np.sqrt(ab_t) + 1e-8)
            x0_pred = np.clip(x0_pred, -1.0, 1.0)

            # 下一个时间步
            t_prev = self.ddim_timesteps[i + 1] if i + 1 < len(self.ddim_timesteps) else 0
            ab_prev = self.diffusion.alphas_cumprod[t_prev] if t_prev > 0 else 1.0

            sigma = self.eta * np.sqrt(
                (1 - ab_prev) / (1 - ab_t + 1e-8) * (1 - ab_t / (ab_prev + 1e-8))
            )
            dir_xt = np.sqrt(max(1 - ab_prev - sigma ** 2, 0)) * eps_pred
            noise  = np.random.randn(*x.shape).astype(np.float32) if self.eta > 0 else 0.0

            x = np.sqrt(ab_prev) * x0_pred + dir_xt + sigma * noise

        return x
