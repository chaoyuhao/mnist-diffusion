"""
utils.py
========
工具函数：Checkpoint 保存/加载、图像网格可视化等。
"""

import os
import numpy as np


# ──────────────────────────────────────────────────────────────
# Checkpoint
# ──────────────────────────────────────────────────────────────

def save_checkpoint(path: str, model, optimizer, epoch: int, global_step: int, loss_history: list):
    """将模型参数、优化器状态和训练信息保存为 .npz 文件。"""
    params, _ = model.get_params_and_grads()
    data = {
        "epoch":        np.array(epoch),
        "global_step":  np.array(global_step),
        "loss_history": np.array(loss_history),
        # Adam 状态
        "adam_m":       np.array(list(optimizer.m.values()), dtype=object),
        "adam_m_keys":  np.array(list(optimizer.m.keys())),
        "adam_v":       np.array(list(optimizer.v.values()), dtype=object),
        "adam_v_keys":  np.array(list(optimizer.v.keys())),
        "adam_t":       np.array(optimizer.t),
    }
    # 参数
    for k, v in params.items():
        data[f"param/${k}"] = v
    np.savez(path, **data)


def load_checkpoint(path: str, model, optimizer) -> dict:
    """从 .npz 文件恢复模型参数和优化器状态。"""
    data = np.load(path, allow_pickle=True)
    params, _ = model.get_params_and_grads()

    # 恢复参数
    for k in params:
        key = f"param/${k}"
        if key in data:
            params[k][:] = data[key]

    # 恢复 Adam 状态
    if "adam_t" in data:
        optimizer.t = int(data["adam_t"])
        m_keys = list(data["adam_m_keys"])
        v_keys = list(data["adam_v_keys"])
        m_vals = list(data["adam_m"])
        v_vals = list(data["adam_v"])
        for k, v in zip(m_keys, m_vals):
            if k in optimizer.m:
                optimizer.m[k][:] = v
        for k, v in zip(v_keys, v_vals):
            if k in optimizer.v:
                optimizer.v[k][:] = v

    return {
        "epoch":        int(data["epoch"]),
        "global_step":  int(data["global_step"]),
        "loss_history": list(data["loss_history"]),
    }


# ──────────────────────────────────────────────────────────────
# 图像工具
# ──────────────────────────────────────────────────────────────

def images_to_grid(images: np.ndarray, nrow: int = 4) -> np.ndarray:
    """
    将 (N, 784) 图像拼成网格，返回 HxW 的 numpy 数组（uint8）。

    Parameters
    ----------
    images : (N, 784) float32，范围 [-1, 1]
    nrow   : 每行显示几张

    Returns
    -------
    grid : (H, W) uint8
    """
    N = images.shape[0]
    ncol = (N + nrow - 1) // nrow
    imgs = ((images + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
    imgs = imgs.reshape(N, 28, 28)
    # 填充到 nrow * ncol
    pad = nrow * ncol - N
    if pad > 0:
        imgs = np.concatenate([imgs, np.zeros((pad, 28, 28), dtype=np.uint8)], axis=0)
    grid = imgs.reshape(ncol, nrow, 28, 28).transpose(0, 2, 1, 3).reshape(ncol * 28, nrow * 28)
    return grid


def save_image_grid(images: np.ndarray, path: str, nrow: int = 4):
    """保存图像网格为 PNG 文件（需要 matplotlib）。"""
    import matplotlib.pyplot as plt
    grid = images_to_grid(images, nrow=nrow)
    plt.figure(figsize=(nrow * 1.5, ((images.shape[0] + nrow - 1) // nrow) * 1.5))
    plt.imshow(grid, cmap="gray", vmin=0, vmax=255)
    plt.axis("off")
    plt.tight_layout(pad=0)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    plt.savefig(path, dpi=100, bbox_inches="tight")
    plt.close()
    print(f"图像保存至 {path}")


def plot_loss_curve(loss_history: list, save_path: str = None):
    """绘制训练损失曲线。"""
    import matplotlib.pyplot as plt
    plt.figure(figsize=(10, 4))
    plt.plot(loss_history, alpha=0.7, linewidth=0.8, label="step loss")
    # 移动平均使曲线更平滑
    if len(loss_history) > 100:
        window = 100
        smooth = np.convolve(loss_history, np.ones(window) / window, mode="valid")
        plt.plot(range(window - 1, len(loss_history)), smooth, linewidth=1.5, label=f"MA-{window}")
    plt.xlabel("训练步数")
    plt.ylabel("MSE Loss")
    plt.title("DDPM 训练损失曲线")
    plt.legend()
    plt.grid(True, alpha=0.3)
    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches="tight")
        print(f"损失曲线保存至 {save_path}")
    plt.show()
