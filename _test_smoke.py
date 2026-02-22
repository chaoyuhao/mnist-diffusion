from src.noise_schedule import linear_schedule, cosine_schedule
from src.diffusion import GaussianDiffusion
from src.network import DenoiseMLP, sinusoidal_embedding
from src.optimizer import Adam
import numpy as np

# 测试噪声调度
d = GaussianDiffusion(T=100, schedule_type='cosine')
print('噪声调度 OK, betas shape:', d.betas.shape)

# 测试前向加噪
x0 = np.random.randn(4, 784).astype(np.float32)
t  = np.array([10, 30, 50, 80])
xt, noise = d.q_sample(x0, t)
print('前向加噪 OK, xt shape:', xt.shape)

# 测试网络前向 + 反向
model = DenoiseMLP(hidden_dim=64, num_blocks=2, T=100)
print('参数量:', model.num_params())
noise_pred = model.forward(xt, t)
print('前向传播 OK, noise_pred shape:', noise_pred.shape)

diff = noise_pred - noise
grad = 2.0 * diff / (4 * 784)
model.backward(grad)
print('反向传播 OK')

# 测试优化器
params, grads = model.get_params_and_grads()
opt = Adam(params, grads, lr=1e-3)
opt.step()
print('Adam 更新 OK')
print('全部基础测试通过!')
