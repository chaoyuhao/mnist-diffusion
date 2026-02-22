# MNIST Diffusion —— 纯 numpy 手搓扩散模型

> 用写代码的方式自学 Diffusion Model（DDPM），零深度学习框架依赖，只需 numpy + matplotlib。

---

## 学习路线

```
噪声调度 → 前向加噪 → 训练目标 → 去噪网络 → 反向采样
```

每一个模块都附有详细的数学原理注释，对照代码阅读可以深刻理解扩散模型的工作机制。

---

## 项目结构

```
mnist-diffusion/
├── src/
│   ├── activations.py      # ReLU / GELU / SiLU / Sigmoid（含反向传播推导）
│   ├── layers.py           # Linear / LayerNorm / Dropout / Embedding
│   ├── noise_schedule.py   # Linear / Cosine 噪声调度（β、ᾱ 等系数计算）
│   ├── diffusion.py        # 前向加噪 q(x_t|x_0)、MSE 训练损失
│   ├── network.py          # MLP 去噪网络（时间嵌入 + ResBlock）
│   ├── optimizer.py        # Adam + 余弦退火学习率
│   ├── data_loader.py      # MNIST 自动下载 & DataLoader
│   ├── trainer.py          # 训练循环（梯度裁剪、checkpoint）
│   ├── sampler.py          # DDPM 采样 + DDIM 快速采样
│   └── utils.py            # checkpoint 读写、图像网格、损失曲线
├── train.py                # 训练入口
├── sample.py               # 采样入口
├── visualize.py            # 可视化（调度曲线、加噪过程、去噪轨迹）
└── requirements.txt
```

---

## 快速开始

```bash
# 安装依赖（仅 numpy / matplotlib / tqdm）
pip install -r requirements.txt

# 1. 可视化噪声调度（无需训练）
python visualize.py --mode schedule

# 2. 可视化前向加噪过程（自动下载 MNIST）
python visualize.py --mode forward

# 3. 训练（快速调试版，~5 分钟）
python train.py --epochs 5 --hidden_dim 128 --num_blocks 2 --T 100

# 3. 训练（完整版）
python train.py --epochs 30

# 4. 从训练好的模型生成图像（DDPM，1000步）
python sample.py

# 5. 快速采样（DDIM，50步）
python sample.py --sampler ddim --ddim_steps 50

# 6. 绘制训练损失曲线
python visualize.py --mode loss
```

---

## 核心数学公式

### 前向加噪（一步到位）

$$
x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1-\bar\alpha_t}\, \varepsilon, \quad \varepsilon \sim \mathcal{N}(0, I)
$$

### 训练目标（预测噪声）

$$
\mathcal{L} = \mathbb{E}_{x_0, \varepsilon, t}\left[\|\varepsilon - \varepsilon_\theta(x_t, t)\|^2\right]
$$

### DDPM 反向一步

$$
x_{t-1} = \frac{1}{\sqrt{\alpha_t}}\left(x_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\varepsilon_\theta(x_t, t)\right) + \sigma_t z
$$

---

## 学习建议

| 阶段 | 文件                               | 重点                     |
| ---- | ---------------------------------- | ------------------------ |
| 1    | `noise_schedule.py`              | 理解 β、α、ᾱ 的关系   |
| 2    | `diffusion.py`                   | 重参数化技巧 & q_sample  |
| 3    | `layers.py` + `activations.py` | 手动推导每一层的反向传播 |
| 4    | `network.py`                     | 时间嵌入 & 残差块        |
| 5    | `optimizer.py`                   | Adam 的矩估计与偏差修正  |
| 6    | `trainer.py`                     | 完整训练循环             |
| 7    | `sampler.py`                     | DDPM vs DDIM 采样对比    |

---

## 参考文献

- Ho et al. (2020) *Denoising Diffusion Probabilistic Models* [DDPM]
- Nichol & Dhariwal (2021) *Improved DDPM* [Cosine Schedule]
- Song et al. (2020) *Denoising Diffusion Implicit Models* [DDIM]
