"""
sample.py
=========
采样入口脚本：从训练好的模型生成手写数字图像。

使用方法：
    python sample.py
    python sample.py --sampler ddim --ddim_steps 50
    python sample.py --n_samples 64 --out_dir ./outputs
"""

import argparse
import os
import numpy as np

from src import (
    GaussianDiffusion, DenoiseMLP,
    DDPMSampler, DDIMSampler,
    save_checkpoint, load_checkpoint,
    save_image_grid,
)
from src.optimizer import Adam


def parse_args():
    p = argparse.ArgumentParser(description="MNIST Diffusion 采样")
    p.add_argument("--checkpoint",  type=str,   default="./checkpoints/latest.npz")
    p.add_argument("--out_dir",     type=str,   default="./outputs")
    p.add_argument("--n_samples",   type=int,   default=16)
    p.add_argument("--sampler",     type=str,   default="ddpm", choices=["ddpm", "ddim"])
    p.add_argument("--ddim_steps",  type=int,   default=50,  help="DDIM 采样步数")
    p.add_argument("--eta",         type=float, default=0.0, help="DDIM 随机性（0=确定性）")
    # 必须与训练时相同的模型参数（默认值需与 train.py 一致！）
    p.add_argument("--hidden_dim",  type=int,   default=256)
    p.add_argument("--num_blocks",  type=int,   default=4)
    p.add_argument("--T",           type=int,   default=200,
                   help="必须与训练时的 --T 相同，默认 200")
    p.add_argument("--schedule",    type=str,   default="cosine", choices=["linear", "cosine"])
    p.add_argument("--seed",        type=int,   default=0)
    return p.parse_args()


def main():
    args = parse_args()
    np.random.seed(args.seed)

    # 1. 构建与训练时相同的模型结构
    model     = DenoiseMLP(hidden_dim=args.hidden_dim, num_blocks=args.num_blocks, T=args.T)
    diffusion = GaussianDiffusion(T=args.T, schedule_type=args.schedule)

    # 2. 加载 checkpoint（只需要参数，optimizer 状态可忽略）
    params, grads = model.get_params_and_grads()
    dummy_optim = Adam(params, grads, lr=1e-3)

    print(f"加载 checkpoint: {args.checkpoint}")
    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f"找不到 {args.checkpoint}，请先运行 train.py！")
    load_checkpoint(args.checkpoint, model, dummy_optim)

    # 3. 采样
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"使用 {args.sampler.upper()} 采样 {args.n_samples} 张图像 ...")

    if args.sampler == "ddpm":
        sampler = DDPMSampler(model, diffusion)
        images  = sampler.sample(n_samples=args.n_samples)
    else:
        sampler = DDIMSampler(model, diffusion, ddim_steps=args.ddim_steps, eta=args.eta)
        images  = sampler.sample(n_samples=args.n_samples)

    # 4. 保存
    nrow     = min(8, args.n_samples)
    out_path = os.path.join(args.out_dir, f"samples_{args.sampler}.png")
    save_image_grid(images, out_path, nrow=nrow)
    print(f"完成！生成图像保存至 {out_path}")


if __name__ == "__main__":
    main()
