"""
train.py
========
训练入口脚本。

使用方法（在项目根目录执行）：

  # 快速实验（约 20 分钟 CPU，T=200 步）—— 推荐先跑这个看效果
  python train.py --T 200 --epochs 100

  # 完整训练（T=1000，质量更高，需要数小时）
  python train.py --T 1000 --epochs 200

  # 从 checkpoint 续训
  python train.py --resume --T 200 --epochs 100

为什么要改 T？
  T=1000 要求模型学会在 1000 个噪声水平上去噪，30 epoch（~7000 步）
  远远不够。T=200 缩短了调度链，相同 epoch 数下收敛更快。
"""

import argparse
import numpy as np

from src import (
    GaussianDiffusion, DenoiseMLP,
    load_mnist, DataLoader,
    Trainer,
)


def parse_args():
    p = argparse.ArgumentParser(description="MNIST Diffusion 训练")
    p.add_argument("--data_dir",     type=str,   default="./data")
    p.add_argument("--checkpoint_dir", type=str, default="./checkpoints")
    p.add_argument("--epochs",       type=int,   default=30,    help="训练 epoch 数")
    p.add_argument("--batch_size",   type=int,   default=256)
    p.add_argument("--lr",           type=float, default=1e-3,  help="Adam 学习率")
    p.add_argument("--hidden_dim",   type=int,   default=256,   help="MLP 隐藏层维度")
    p.add_argument("--num_blocks",   type=int,   default=4,     help="ResMLPBlock 数量")
    p.add_argument("--T",            type=int,   default=200,
                   help="扩散总步数（小 T 收敛更快，建议先用 200，完整实验用 1000）")
    p.add_argument("--schedule",     type=str,   default="cosine",
                   choices=["linear", "cosine"], help="噪声调度类型")
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--warmup_steps", type=int,   default=500,
                   help="线性 warmup 步数，之后余弦衰减至 lr*0.01")
    p.add_argument("--seed",         type=int,   default=42)
    p.add_argument("--resume",       action="store_true", help="从最近 checkpoint 恢复")
    p.add_argument("--log_every",    type=int,   default=50)
    p.add_argument("--save_every",   type=int,   default=5)
    return p.parse_args()


def main():
    args = parse_args()

    # 固定随机种子，保证可复现
    np.random.seed(args.seed)

    print("=" * 60)
    print("      MNIST 扩散模型（纯 numpy 实现）")
    print("=" * 60)
    print(f"  噪声调度  : {args.schedule}")
    print(f"  扩散步数  : {args.T}")
    print(f"  隐藏维度  : {args.hidden_dim}  x  {args.num_blocks} 块")
    print(f"  学习率    : {args.lr}")
    print(f"  Batch     : {args.batch_size}")
    print(f"  Epochs    : {args.epochs}")
    print("=" * 60)

    # 1. 加载数据
    print("\n[1/3] 加载 MNIST 数据集 ...")
    train_images, _, _, _ = load_mnist(args.data_dir)
    dataloader = DataLoader(train_images, batch_size=args.batch_size, shuffle=True)
    print(f"  训练集大小：{len(train_images)}，每 epoch {len(dataloader)} 批")

    # 2. 构建模型和扩散过程
    print("\n[2/3] 构建模型 ...")
    model = DenoiseMLP(
        image_size  = 784,
        hidden_dim  = args.hidden_dim,
        num_blocks  = args.num_blocks,
        T           = args.T,
    )
    diffusion = GaussianDiffusion(T=args.T, schedule_type=args.schedule)
    print(f"  参数量：{model.num_params():,}")

    # 3. 训练
    print("\n[3/3] 开始训练 ...")
    trainer = Trainer(
        model          = model,
        diffusion      = diffusion,
        dataloader     = dataloader,
        lr             = args.lr,
        max_grad_norm  = args.max_grad_norm,
        checkpoint_dir = args.checkpoint_dir,
        log_every      = args.log_every,
        save_every     = args.save_every,
        warmup_steps   = args.warmup_steps,
    )
    trainer.train(num_epochs=args.epochs, resume=args.resume)

    print("\n训练完成！运行 `python sample.py` 生成图像。")


if __name__ == "__main__":
    main()
