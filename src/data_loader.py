"""
data_loader.py
==============
MNIST 数据集加载与预处理。

MNIST 是经典手写数字数据集：
  - 60,000 训练样本 + 10,000 测试样本
  - 每张图像 28×28 像素，灰度（0~255）

为了配合扩散模型，我们将像素值从 [0, 255] 归一化到 [-1, 1]：
    x = (pixel / 127.5) - 1.0

这样做的原因：
  - 扩散模型在 x_T 时近似纯高斯噪声 N(0, I)
  - 数据归一化到 [-1,1] 与高斯分布的均值/方差更匹配
  - 训练更稳定

数据来源：通过 urllib 自动下载 MNIST 原始二进制文件（IDX 格式）。
"""

import os
import struct
import gzip
import urllib.request
import numpy as np

# MNIST 官方镜像（或 LeCun 原站）
_MIRRORS = [
    "http://yann.lecun.com/exdb/mnist/",
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
]

_FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images":  "t10k-images-idx3-ubyte.gz",
    "test_labels":  "t10k-labels-idx1-ubyte.gz",
}


def _download(data_dir: str):
    """下载 MNIST 原始文件（如果不存在）。"""
    os.makedirs(data_dir, exist_ok=True)
    for fname in _FILES.values():
        fpath = os.path.join(data_dir, fname)
        if not os.path.exists(fpath):
            success = False
            for mirror in _MIRRORS:
                url = mirror + fname
                try:
                    print(f"正在下载 {url} ...")
                    urllib.request.urlretrieve(url, fpath)
                    success = True
                    break
                except Exception as e:
                    print(f"  ✗ 失败: {e}")
            if not success:
                raise RuntimeError(f"无法下载 {fname}，请手动放置到 {data_dir}/")


def _read_images(fpath: str) -> np.ndarray:
    """读取 IDX 格式图像文件，返回 uint8 数组 (N, H, W)。"""
    with gzip.open(fpath, "rb") as f:
        magic, n, h, w = struct.unpack(">IIII", f.read(16))
        assert magic == 0x00000803, f"magic number 不匹配: {magic}"
        data = np.frombuffer(f.read(), dtype=np.uint8).reshape(n, h, w)
    return data


def _read_labels(fpath: str) -> np.ndarray:
    """读取 IDX 格式标签文件，返回 uint8 数组 (N,)。"""
    with gzip.open(fpath, "rb") as f:
        magic, n = struct.unpack(">II", f.read(8))
        assert magic == 0x00000801, f"magic number 不匹配: {magic}"
        labels = np.frombuffer(f.read(), dtype=np.uint8)
    return labels


def load_mnist(data_dir: str = "./data") -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    加载 MNIST，自动下载（若本地不存在）。

    Returns
    -------
    train_images : (60000, 784) float32，归一化至 [-1, 1]
    train_labels : (60000,)    int32
    test_images  : (10000, 784) float32，归一化至 [-1, 1]
    test_labels  : (10000,)    int32
    """
    _download(data_dir)

    train_images = _read_images(os.path.join(data_dir, _FILES["train_images"]))
    train_labels = _read_labels(os.path.join(data_dir, _FILES["train_labels"]))
    test_images  = _read_images(os.path.join(data_dir, _FILES["test_images"]))
    test_labels  = _read_labels(os.path.join(data_dir, _FILES["test_labels"]))

    # 展平 + 归一化 [-1, 1]
    train_images = (train_images.reshape(-1, 784).astype(np.float32) / 127.5) - 1.0
    test_images  = (test_images.reshape(-1, 784).astype(np.float32) / 127.5) - 1.0

    return train_images, train_labels.astype(np.int32), test_images, test_labels.astype(np.int32)


class DataLoader:
    """
    简单的 mini-batch 数据迭代器。

    Parameters
    ----------
    data      : (N, D) 数据数组
    batch_size: 每批样本数
    shuffle   : 是否在每个 epoch 开始时随机打乱
    """

    def __init__(self, data: np.ndarray, batch_size: int = 128, shuffle: bool = True):
        self.data = data
        self.batch_size = batch_size
        self.shuffle = shuffle
        self._idx = np.arange(len(data))

    def __iter__(self):
        if self.shuffle:
            np.random.shuffle(self._idx)
        for start in range(0, len(self.data), self.batch_size):
            end = start + self.batch_size
            batch_idx = self._idx[start:end]
            yield self.data[batch_idx]

    def __len__(self):
        import math
        return math.ceil(len(self.data) / self.batch_size)
