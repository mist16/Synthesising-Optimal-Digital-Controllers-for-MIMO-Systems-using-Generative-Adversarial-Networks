"""
基于GAN实现MIMO的最优化数字控制器设计
Synthesising Optimal Digital Controllers for MIMO Systems using Generative Adversarial Networks

系统架构:
  - MIMO被控对象: 离散时间状态空间模型 (耦合弹簧-质量-阻尼器)
  - 生成器(Generator): 噪声向量 -> 状态反馈增益矩阵K
  - 判别器(Discriminator): (控制器参数, 性能指标) -> 高/低质量评分
  - 专家数据: 通过LQR在不同权重下生成的最优控制器
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from scipy import signal
from scipy.linalg import solve_discrete_are
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


# ============================================================
# 1. MIMO 被控对象 (离散时间状态空间模型)
# ============================================================
class MIMOPlant:
    """2输入2输出离散时间MIMO系统 (耦合弹簧-质量-阻尼器)"""

    def __init__(self, dt=0.05):
        m1, m2 = 1.0, 1.5
        k1, k2, k12 = 2.0, 3.0, 0.5
        c1, c2 = 0.3, 0.4

        # 连续时间状态空间: x = [x1, x1_dot, x2, x2_dot]
        Ac = np.array([
            [0, 1, 0, 0],
            [-(k1 + k12) / m1, -c1 / m1, k12 / m1, 0],
            [0, 0, 0, 1],
            [k12 / m2, 0, -(k2 + k12) / m2, -c2 / m2]
        ])
        Bc = np.array([
            [0, 0],
            [1 / m1, 0],
            [0, 0],
            [0, 1 / m2]
        ])
        Cc = np.array([
            [1, 0, 0, 0],
            [0, 0, 1, 0]
        ])
        Dc = np.zeros((2, 2))

        # ZOH离散化
        sys_c = signal.StateSpace(Ac, Bc, Cc, Dc)
        sys_d = sys_c.to_discrete(dt, method='zoh')

        self.A = sys_d.A
        self.B = sys_d.B
        self.C = sys_d.C
        self.D = sys_d.D
        self.dt = dt
        self.n_states = self.A.shape[0]   # 4
        self.n_inputs = self.B.shape[1]   # 2
        self.n_outputs = self.C.shape[0]  # 2

    def simulate(self, K, T=3.0, reference=None):
        """闭环仿真: u = -K @ x + K_r @ r"""
        steps = int(T / self.dt)
        n = self.n_states

        if reference is None:
            reference = np.ones((steps, self.n_outputs))

        try:
            A_cl = self.A - self.B @ K
            eigs = np.abs(np.linalg.eigvals(A_cl))
            if np.any(eigs >= 1.0):
                return None
            K_r = np.linalg.pinv(
                self.C @ np.linalg.inv(np.eye(n) - A_cl) @ self.B
            )
        except Exception:
            return None

        x = np.zeros(n)
        outputs = np.zeros((steps, self.n_outputs))
        inputs = np.zeros((steps, self.n_inputs))

        for k in range(steps):
            y = self.C @ x
            u = -K @ x + K_r @ reference[k]
            u = np.clip(u, -10, 10)
            outputs[k] = y
            inputs[k] = u
            x = self.A @ x + self.B @ u

        return {
            'time': np.arange(steps) * self.dt,
            'outputs': outputs,
            'inputs': inputs,
            'reference': reference,
        }

    def compute_metrics(self, K, T=3.0):
        """计算闭环性能指标: ISE, 超调量, 调节时间, 控制能量, 稳定裕度"""
        result = self.simulate(K, T)
        if result is None:
            return None

        ref = result['reference']
        y = result['outputs']
        u = result['inputs']
        t = result['time']
        dt = self.dt
        p = self.n_outputs

        error = ref - y
        ise = np.sum(error ** 2, axis=0) * dt

        overshoot = np.zeros(p)
        for i in range(p):
            fv = ref[-1, i]
            if abs(fv) > 1e-10:
                overshoot[i] = max(0, (np.max(y[:, i]) - fv) / abs(fv)) * 100

        settling_time = np.zeros(p)
        for i in range(p):
            fv = ref[-1, i]
            if abs(fv) > 1e-10:
                band = 0.02 * abs(fv)
                outside = np.where(np.abs(y[:, i] - fv) > band)[0]
                settling_time[i] = t[outside[-1]] if len(outside) > 0 else 0

        control_energy = np.sum(u ** 2, axis=0) * dt

        A_cl = self.A - self.B @ K
        stability_margin = 1.0 - np.max(np.abs(np.linalg.eigvals(A_cl)))

        metrics = np.concatenate([
            ise,
            overshoot / 100,
            settling_time / T,
            control_energy,
            [stability_margin],
        ])
        return metrics


# ============================================================
# 2. LQR 求解 (用于生成专家控制器数据)
# ============================================================
def compute_lqr_gain(plant, Q=None, R=None):
    if Q is None:
        Q = np.eye(plant.n_states)
    if R is None:
        R = np.eye(plant.n_inputs)
    P = solve_discrete_are(plant.A, plant.B, Q, R)
    K = np.linalg.inv(R + plant.B.T @ P @ plant.B) @ (plant.B.T @ P @ plant.A)
    return K


def generate_expert_controllers(plant, n_samples=500):
    """通过随机LQR权重生成多组专家控制器"""
    controllers = []
    metrics_list = []
    for _ in range(n_samples):
        q_diag = np.random.uniform(0.5, 15.0, plant.n_states)
        r_diag = np.random.uniform(0.1, 5.0, plant.n_inputs)
        try:
            K = compute_lqr_gain(plant, np.diag(q_diag), np.diag(r_diag))
            m = plant.compute_metrics(K)
            if m is not None:
                controllers.append(K.flatten())
                metrics_list.append(m)
        except Exception:
            continue
    return np.array(controllers), np.array(metrics_list)


# ============================================================
# 3. GAN 网络结构
# ============================================================
class Generator(nn.Module):
    """生成器: 噪声 z -> 控制器增益矩阵 K (展平)"""

    def __init__(self, noise_dim, output_dim, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(noise_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.BatchNorm1d(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.LeakyReLU(0.2),
            nn.BatchNorm1d(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.BatchNorm1d(hidden_dim),
            nn.Linear(hidden_dim, output_dim),
            nn.Tanh(),
        )

    def forward(self, z):
        return self.net(z)


class Discriminator(nn.Module):
    """判别器: (控制器参数, 性能指标) -> 质量评分"""

    def __init__(self, input_dim, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x)


# ============================================================
# 4. 训练流程
# ============================================================
def train_gan(plant, epochs=200, batch_size=32, noise_dim=32, lr=2e-4):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    K_dim = plant.n_inputs * plant.n_states  # 2x4 = 8

    # 生成专家数据
    print("正在生成专家 (LQR) 控制器数据...")
    expert_K, expert_metrics = generate_expert_controllers(plant, n_samples=500)
    n_metrics = expert_metrics.shape[1]
    print(f"  成功生成 {len(expert_K)} 组专家控制器, 指标维度 = {n_metrics}")

    # 归一化
    K_mean = expert_K.mean(axis=0)
    K_std = expert_K.std(axis=0) + 1e-8
    expert_K_norm = (expert_K - K_mean) / K_std

    m_mean = expert_metrics.mean(axis=0)
    m_std = expert_metrics.std(axis=0) + 1e-8
    expert_m_norm = (expert_metrics - m_mean) / m_std

    K_mean_t = torch.FloatTensor(K_mean).to(device)
    K_std_t = torch.FloatTensor(K_std).to(device)
    m_mean_t = torch.FloatTensor(m_mean).to(device)
    m_std_t = torch.FloatTensor(m_std).to(device)

    expert_K_tensor = torch.FloatTensor(expert_K_norm).to(device)
    expert_m_tensor = torch.FloatTensor(expert_m_norm).to(device)

    G = Generator(noise_dim, K_dim).to(device)
    D = Discriminator(K_dim + n_metrics).to(device)

    opt_G = optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.999))
    opt_D = optim.Adam(D.parameters(), lr=lr, betas=(0.5, 0.999))
    criterion = nn.BCELoss()

    g_losses, d_losses = [], []
    best_K = None
    best_score = float('inf')

    print(f"\n开始对抗训练 ({epochs} epochs, batch={batch_size})...")
    for epoch in range(epochs):
        # === 训练判别器 ===
        for _ in range(2):
            idx = np.random.choice(len(expert_K_norm), batch_size, replace=True)
            real_k = expert_K_tensor[idx]
            real_m = expert_m_tensor[idx]
            real_input = torch.cat([real_k, real_m], dim=1)
            real_labels = torch.ones(batch_size, 1, device=device) * 0.9

            z = torch.randn(batch_size, noise_dim, device=device)
            fake_k_norm = G(z)

            fake_k_actual = fake_k_norm * K_std_t + K_mean_t
            fake_metrics_list = []
            for i in range(batch_size):
                K_np = fake_k_actual[i].detach().cpu().numpy().reshape(
                    plant.n_inputs, plant.n_states
                )
                m = plant.compute_metrics(K_np)
                if m is not None:
                    fake_metrics_list.append((m - m_mean) / m_std)
                else:
                    fake_metrics_list.append(np.zeros(n_metrics))

            fake_m = torch.FloatTensor(np.array(fake_metrics_list)).to(device)
            fake_input = torch.cat([fake_k_norm.detach(), fake_m], dim=1)
            fake_labels = torch.zeros(batch_size, 1, device=device) + 0.1

            opt_D.zero_grad()
            loss_D = criterion(D(real_input), real_labels) + criterion(D(fake_input), fake_labels)
            loss_D.backward()
            opt_D.step()

        # === 训练生成器 ===
        z = torch.randn(batch_size, noise_dim, device=device)
        fake_k_norm = G(z)
        fake_k_actual = fake_k_norm * K_std_t + K_mean_t

        fake_metrics_g = []
        for i in range(batch_size):
            K_np = fake_k_actual[i].detach().cpu().numpy().reshape(
                plant.n_inputs, plant.n_states
            )
            m = plant.compute_metrics(K_np)
            if m is not None:
                fake_metrics_g.append((m - m_mean) / m_std)
            else:
                fake_metrics_g.append(np.zeros(n_metrics))

        fake_m_g = torch.FloatTensor(np.array(fake_metrics_g)).to(device)
        fake_input_g = torch.cat([fake_k_norm, fake_m_g], dim=1)

        opt_G.zero_grad()
        loss_G = criterion(D(fake_input_g), torch.ones(batch_size, 1, device=device))
        loss_G.backward()
        opt_G.step()

        g_losses.append(loss_G.item())
        d_losses.append(loss_D.item())

        # 追踪最优控制器
        for i in range(batch_size):
            K_np = fake_k_actual[i].detach().cpu().numpy().reshape(
                plant.n_inputs, plant.n_states
            )
            m = plant.compute_metrics(K_np)
            if m is not None:
                p = plant.n_outputs
                score = np.sum(m[:p]) + 0.5 * np.sum(m[p:2*p]) + 0.3 * np.sum(m[2*p:3*p])
                if score < best_score:
                    best_score = score
                    best_K = K_np.copy()

        if (epoch + 1) % 50 == 0:
            print(f"  Epoch [{epoch+1:>3d}/{epochs}] | D Loss: {loss_D.item():.4f} | G Loss: {loss_G.item():.4f}")

    print("训练完成!")
    return G, D, best_K, g_losses, d_losses, (K_mean, K_std, m_mean, m_std)


# ============================================================
# 5. 可视化
# ============================================================
def plot_results(plant, gan_K, lqr_K, g_losses, d_losses):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        '基于GAN的MIMO最优数字控制器设计结果\n'
        'Synthesising Optimal Digital Controllers for MIMO Systems using GAN',
        fontsize=13, fontweight='bold'
    )

    # (a) 训练损失
    ax = axes[0, 0]
    ax.plot(g_losses, label='Generator Loss', alpha=0.7, linewidth=0.8)
    ax.plot(d_losses, label='Discriminator Loss', alpha=0.7, linewidth=0.8)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('GAN Training Loss')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # (b) GAN 控制器阶跃响应
    ax = axes[0, 1]
    res_gan = plant.simulate(gan_K)
    if res_gan:
        t = res_gan['time']
        ax.plot(t, res_gan['outputs'][:, 0], 'b-', label='y1 (GAN)', linewidth=1.5)
        ax.plot(t, res_gan['outputs'][:, 1], 'r-', label='y2 (GAN)', linewidth=1.5)
        ax.plot(t, res_gan['reference'][:, 0], 'b--', alpha=0.4, label='ref')
        ax.plot(t, res_gan['reference'][:, 1], 'r--', alpha=0.4)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Output')
    ax.set_title('GAN Controller - Step Response')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # (c) LQR 控制器阶跃响应
    ax = axes[1, 0]
    res_lqr = plant.simulate(lqr_K)
    if res_lqr:
        t = res_lqr['time']
        ax.plot(t, res_lqr['outputs'][:, 0], 'b-', label='y1 (LQR)', linewidth=1.5)
        ax.plot(t, res_lqr['outputs'][:, 1], 'r-', label='y2 (LQR)', linewidth=1.5)
        ax.plot(t, res_lqr['reference'][:, 0], 'b--', alpha=0.4, label='ref')
        ax.plot(t, res_lqr['reference'][:, 1], 'r--', alpha=0.4)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Output')
    ax.set_title('LQR Controller - Step Response (Baseline)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # (d) 性能指标对比
    ax = axes[1, 1]
    gan_m = plant.compute_metrics(gan_K)
    lqr_m = plant.compute_metrics(lqr_K)
    labels = ['ISE_y1', 'ISE_y2', 'OS_y1(%)', 'OS_y2(%)',
              'Ts_y1', 'Ts_y2', 'CE_u1', 'CE_u2', 'Stab.Margin']
    x_pos = np.arange(len(labels))
    width = 0.35

    if gan_m is not None and lqr_m is not None:
        # 归一化显示
        max_vals = np.maximum(np.abs(gan_m), np.abs(lqr_m)) + 1e-8
        ax.bar(x_pos - width / 2, gan_m / max_vals, width, label='GAN', alpha=0.85, color='#2196F3')
        ax.bar(x_pos + width / 2, lqr_m / max_vals, width, label='LQR', alpha=0.85, color='#FF9800')

    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
    ax.set_ylabel('Normalized Value')
    ax.set_title('Performance Comparison: GAN vs LQR')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = r'G:\7\gan_mimo_results.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n图表已保存: {save_path}")


def plot_control_signals(plant, gan_K, lqr_K):
    """绘制控制信号对比"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Control Signals Comparison', fontsize=13, fontweight='bold')

    for idx, (K, name) in enumerate([(gan_K, 'GAN'), (lqr_K, 'LQR')]):
        res = plant.simulate(K)
        if res:
            t = res['time']
            axes[idx].plot(t, res['inputs'][:, 0], 'b-', label='u1', linewidth=1.2)
            axes[idx].plot(t, res['inputs'][:, 1], 'r-', label='u2', linewidth=1.2)
            axes[idx].set_xlabel('Time (s)')
            axes[idx].set_ylabel('Control Input')
            axes[idx].set_title(f'{name} Controller')
            axes[idx].legend()
            axes[idx].grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = r'G:\7\gan_mimo_control_signals.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"控制信号图已保存: {save_path}")


# ============================================================
# 6. 主程序
# ============================================================
def main():
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)

    plant = MIMOPlant(dt=0.01)
    print("=" * 60)
    print("  基于GAN实现MIMO的最优化数字控制器设计")
    print("  Synthesising Optimal Digital Controllers for MIMO")
    print("  Systems using Generative Adversarial Networks")
    print("=" * 60)
    print(f"\nMIMO系统: {plant.n_states} 状态, {plant.n_inputs} 输入, {plant.n_outputs} 输出")
    print(f"采样周期: {plant.dt}s")
    print(f"\n系统矩阵 A:\n{plant.A.round(6)}")
    print(f"\n输入矩阵 B:\n{plant.B.round(6)}")
    print(f"\n输出矩阵 C:\n{plant.C}")

    # LQR 基准控制器
    lqr_K = compute_lqr_gain(plant, Q=np.diag([5, 1, 5, 1]), R=np.eye(2))
    print(f"\n{'='*60}")
    print("LQR 基准控制器增益 K:")
    print(lqr_K.round(4))

    lqr_m = plant.compute_metrics(lqr_K)
    print(f"LQR 性能指标: ISE={lqr_m[:2].round(4)}, "
          f"OS%={lqr_m[2:4].round(4)}, "
          f"Ts={lqr_m[4:6].round(4)}")

    # GAN 训练
    print(f"\n{'='*60}")
    G, D, best_K, g_losses, d_losses, norms = train_gan(
        plant, epochs=200, batch_size=32, noise_dim=32, lr=2e-4
    )

    print(f"\n{'='*60}")
    print("GAN 最优控制器增益 K:")
    print(best_K.round(4))

    gan_m = plant.compute_metrics(best_K)
    print(f"GAN 性能指标: ISE={gan_m[:2].round(4)}, "
          f"OS%={gan_m[2:4].round(4)}, "
          f"Ts={gan_m[4:6].round(4)}")

    # 对比
    print(f"\n{'='*60}")
    print("性能对比 (GAN vs LQR):")
    print(f"{'指标':<20} {'GAN':>12} {'LQR':>12}")
    print("-" * 46)
    labels = ['ISE_y1', 'ISE_y2', 'Overshoot_y1(%)',
              'Overshoot_y2(%)', 'Ts_y1(s)', 'Ts_y2(s)',
              'CE_u1', 'CE_u2', 'Stability_Margin']
    for i, lbl in enumerate(labels):
        print(f"{lbl:<20} {gan_m[i]:>12.4f} {lqr_m[i]:>12.4f}")

    # 闭环极点
    A_cl_gan = plant.A - plant.B @ best_K
    A_cl_lqr = plant.A - plant.B @ lqr_K
    print(f"\nGAN 闭环极点: {np.linalg.eigvals(A_cl_gan).round(4)}")
    print(f"LQR 闭环极点: {np.linalg.eigvals(A_cl_lqr).round(4)}")

    # 绘图
    plot_results(plant, best_K, lqr_K, g_losses, d_losses)
    plot_control_signals(plant, best_K, lqr_K)

    # 保存模型
    torch.save({
        'generator': G.state_dict(),
        'discriminator': D.state_dict(),
        'best_K': best_K,
        'normalization': norms,
    }, r'G:\7\gan_mimo_model.pth')
    print(f"模型已保存: G:\\7\\gan_mimo_model.pth")

    print(f"\n{'='*60}")
    print("完成!")


if __name__ == '__main__':
    main()
