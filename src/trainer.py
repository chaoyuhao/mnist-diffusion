"""
trainer.py
==========
扩散模型训练循环。

训练流程（每个 iteration）：
  1. 从 DataLoader 取一个 mini-batch x_0
  2. 均匀随机采样时间步 t ∈ [1, T]
  3. 前向加噪：x_t = √ᾱ_t · x_0 + √(1-ᾱ_t) · ε
  4. 网络预测：ε̂ = ε_θ(x_t, t)
  5. 计算 MSE 损失：L = mean(||ε - ε̂||²)
  6. 反向传播：计算梯度
  7. 梯度裁剪（可选，防止梯度爆炸）
  8. Adam 更新参数

Gradient Clipping（梯度裁剪）
------------------------------
当梯度范数超过阈值 max_norm 时，等比例缩放所有梯度：
    g = g * max_norm / ||g||

这对 RNN 和深层网络尤为重要，可以防止训练初期梯度爆炸。
"""

import os
import time
import numpy as np
from tqdm import tqdm

from .diffusion import GaussianDiffusion
from .network import DenoiseMLP
from .optimizer import Adam, CosineAnnealingLR
from .data_loader import DataLoader
from .utils import save_checkpoint, load_checkpoint


class Trainer:
    """
    扩散模型训练器。

    Parameters
    ----------
    model      : DenoiseMLP — 去噪网络
    diffusion  : GaussianDiffusion — 扩散过程
    dataloader : DataLoader — 训练数据
    lr         : 学习率
    max_grad_norm: 梯度裁剪阈值（None 表示不裁剪）
    checkpoint_dir: 模型保存路径
    log_every  : 每隔多少步打印损失
    save_every : 每隔多少 epoch 保存 checkpoint
    """

    def __init__(
        self,
        model:           DenoiseMLP,
        diffusion:       GaussianDiffusion,
        dataloader:      DataLoader,
        lr:              float = 1e-3,
        max_grad_norm:   float = 1.0,
        checkpoint_dir:  str   = "./checkpoints",
        log_every:       int   = 100,
        save_every:      int   = 5,
        warmup_steps:    int   = 500,
    ):
        self.model          = model
        self.diffusion      = diffusion
        self.dataloader     = dataloader
        self.max_grad_norm  = max_grad_norm
        self.checkpoint_dir = checkpoint_dir
        self.log_every      = log_every
        self.save_every     = save_every
        self.warmup_steps   = warmup_steps
        self.lr_max         = lr

        # 构建优化器
        params, grads = model.get_params_and_grads()
        self.optimizer = Adam(params, grads, lr=lr)

        # 记录训练历史
        self.loss_history  = []
        self.epoch_history = []
        self.global_step   = 0
        self.start_epoch   = 0

    def _clip_gradients(self):
        """梯度裁剪：按全局 L2 范数裁剪所有参数梯度。"""
        if self.max_grad_norm is None:
            return
        _, grads = self.model.get_params_and_grads()
        # 计算所有梯度的全局 L2 范数
        total_norm = np.sqrt(sum(np.sum(g ** 2) for g in grads.values()))
        if total_norm > self.max_grad_norm:
            scale = self.max_grad_norm / (total_norm + 1e-8)
            for g in grads.values():
                g *= scale

    def _update_lr(self):
        """
        学习率调度：线性 warmup → 余弦衰减。

        Warmup 阶段（前 warmup_steps 步）：
            lr = lr_max * step / warmup_steps
        余弦衰减阶段（warmup 之后）：
            lr = lr_max * 0.5 * (1 + cos(π * t / T_cos))

        为什么需要 warmup？
        - 训练初期参数随机，梯度方差很大
        - 直接用大 lr 容易造成参数发散或陷入差的局部极值
        - Warmup 让 Adam 的矩估计「热身」，再逐渐增大步长
        """
        step = self.global_step + 1
        if step <= self.warmup_steps:
            lr = self.lr_max * step / self.warmup_steps
        else:
            # 余弦退火（衰减到 lr_max 的 1%）
            T_cos = max(self._total_steps - self.warmup_steps, 1)
            t_cos = step - self.warmup_steps
            lr = self.lr_max * 0.01 + (self.lr_max - self.lr_max * 0.01) * 0.5 * (
                1 + np.cos(np.pi * t_cos / T_cos)
            )
        self.optimizer.set_lr(lr)

    def _train_step(self, x0: np.ndarray) -> float:
        """单步训练，返回当前 batch 的损失。"""
        # 0. 更新学习率
        self._update_lr()

        # 1. 清零梯度
        self.model.zero_grad()

        # 2. 随机采样时间步
        B = x0.shape[0]
        t = np.random.randint(1, self.diffusion.T + 1, size=(B,))

        # 3. 前向加噪
        x_t, noise = self.diffusion.q_sample(x0, t)

        # 4. 网络前向预测
        noise_pred = self.model.forward(x_t, t)

        # 5. MSE 损失
        #    注意：只除以 B（batch 维），不除以 D（图像维）。
        #    这样梯度量级与单样本 MSE 一致，Adam 的自适应调节更稳定。
        diff = noise_pred - noise
        loss = float(np.mean(diff ** 2))
        d_noise_pred = 2.0 * diff / B

        # 6. 反向传播
        self.model.backward(d_noise_pred)

        # 7. 梯度裁剪
        self._clip_gradients()

        # 8. 参数更新
        self.optimizer.step()

        return loss

    def train(self, num_epochs: int, resume: bool = False):
        """
        训练主循环。

        Parameters
        ----------
        num_epochs: 总训练 epoch 数
        resume    : 是否从最近的 checkpoint 恢复
        """
        if resume:
            ckpt_path = os.path.join(self.checkpoint_dir, "latest.npz")
            if os.path.exists(ckpt_path):
                state = load_checkpoint(ckpt_path, self.model, self.optimizer)
                self.global_step  = state.get("global_step", 0)
                self.start_epoch  = state.get("epoch", 0) + 1
                self.loss_history = state.get("loss_history", [])
                print(f"从 epoch {self.start_epoch} 恢复训练（step {self.global_step}）")

        os.makedirs(self.checkpoint_dir, exist_ok=True)

        # 计算总步数供学习率调度使用
        self._total_steps = (self.start_epoch + num_epochs) * len(self.dataloader)

        print(f"模型参数量：{self.model.num_params():,}")
        print(f"开始训练，共 {num_epochs} epoch，warmup {self.warmup_steps} steps ...")

        for epoch in range(self.start_epoch, self.start_epoch + num_epochs):
            epoch_losses = []
            t0 = time.time()

            pbar = tqdm(self.dataloader, desc=f"Epoch {epoch+1}/{self.start_epoch+num_epochs}", leave=False)
            for x0 in pbar:
                loss = self._train_step(x0.astype(np.float32))
                epoch_losses.append(loss)
                self.loss_history.append(loss)
                self.global_step += 1

                if self.global_step % self.log_every == 0:
                    avg = np.mean(epoch_losses[-self.log_every:])
                    pbar.set_postfix(loss=f"{avg:.4f}", step=self.global_step)

            epoch_loss = np.mean(epoch_losses)
            self.epoch_history.append(epoch_loss)
            elapsed = time.time() - t0
            print(f"Epoch {epoch+1:4d} | loss: {epoch_loss:.4f} | lr: {self.optimizer.lr:.2e} | time: {elapsed:.1f}s")

            # 保存 checkpoint
            if (epoch + 1) % self.save_every == 0:
                path = os.path.join(self.checkpoint_dir, f"epoch_{epoch+1:04d}.npz")
                save_checkpoint(path, self.model, self.optimizer, epoch, self.global_step, self.loss_history)
                # 同时保存 latest
                latest = os.path.join(self.checkpoint_dir, "latest.npz")
                save_checkpoint(latest, self.model, self.optimizer, epoch, self.global_step, self.loss_history)
                print(f"  → Checkpoint 保存至 {path}")

        print("训练完成！")
        return self.loss_history
