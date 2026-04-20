"""
论文图表生成脚本 -- 全中文标注
加载已训练模型, 生成多张适合论文使用的图表
"""

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from scipy import signal
from scipy.linalg import solve_discrete_are

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['legend.fontsize'] = 11
plt.rcParams['figure.dpi'] = 200

SAVE_DIR = r'G:\7\figures'


# ============================================================
# 复用: MIMO 被控对象
# ============================================================
class MIMOPlant:
    def __init__(self, dt=0.05):
        m1, m2 = 1.0, 1.5
        k1, k2, k12 = 2.0, 3.0, 0.5
        c1, c2 = 0.3, 0.4
        Ac = np.array([
            [0, 1, 0, 0],
            [-(k1+k12)/m1, -c1/m1, k12/m1, 0],
            [0, 0, 0, 1],
            [k12/m2, 0, -(k2+k12)/m2, -c2/m2]
        ])
        Bc = np.array([[0,0],[1/m1,0],[0,0],[0,1/m2]])
        Cc = np.array([[1,0,0,0],[0,0,1,0]])
        Dc = np.zeros((2,2))
        sys_c = signal.StateSpace(Ac, Bc, Cc, Dc)
        sys_d = sys_c.to_discrete(dt, method='zoh')
        self.A, self.B, self.C, self.D = sys_d.A, sys_d.B, sys_d.C, sys_d.D
        self.dt = dt
        self.n_states = 4
        self.n_inputs = 2
        self.n_outputs = 2

    def simulate(self, K, T=3.0, reference=None):
        steps = int(T / self.dt)
        n = self.n_states
        if reference is None:
            reference = np.ones((steps, self.n_outputs))
        try:
            A_cl = self.A - self.B @ K
            eigs = np.abs(np.linalg.eigvals(A_cl))
            if np.any(eigs >= 1.0):
                return None
            K_r = np.linalg.pinv(self.C @ np.linalg.inv(np.eye(n) - A_cl) @ self.B)
        except:
            return None
        x = np.zeros(n)
        outputs = np.zeros((steps, self.n_outputs))
        inputs = np.zeros((steps, self.n_inputs))
        states = np.zeros((steps, n))
        for k in range(steps):
            y = self.C @ x
            u = -K @ x + K_r @ reference[k]
            u = np.clip(u, -10, 10)
            outputs[k] = y
            inputs[k] = u
            states[k] = x
            x = self.A @ x + self.B @ u
        return {'time': np.arange(steps)*self.dt, 'outputs': outputs,
                'inputs': inputs, 'reference': reference, 'states': states}

    def compute_metrics(self, K, T=3.0):
        result = self.simulate(K, T)
        if result is None:
            return None
        ref, y, u, t = result['reference'], result['outputs'], result['inputs'], result['time']
        dt, p = self.dt, self.n_outputs
        error = ref - y
        ise = np.sum(error**2, axis=0) * dt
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
        control_energy = np.sum(u**2, axis=0) * dt
        A_cl = self.A - self.B @ K
        stability_margin = 1.0 - np.max(np.abs(np.linalg.eigvals(A_cl)))
        return np.concatenate([ise, overshoot/100, settling_time/T, control_energy, [stability_margin]])


def compute_lqr_gain(plant, Q=None, R=None):
    if Q is None: Q = np.eye(plant.n_states)
    if R is None: R = np.eye(plant.n_inputs)
    P = solve_discrete_are(plant.A, plant.B, Q, R)
    return np.linalg.inv(R + plant.B.T @ P @ plant.B) @ (plant.B.T @ P @ plant.A)


# ============================================================
# 图1: GAN训练损失曲线
# ============================================================
def fig1_training_loss(g_losses, d_losses):
    fig, ax = plt.subplots(figsize=(8, 5))
    epochs = np.arange(1, len(g_losses)+1)

    window = 15
    g_smooth = np.convolve(g_losses, np.ones(window)/window, mode='valid')
    d_smooth = np.convolve(d_losses, np.ones(window)/window, mode='valid')
    ep_smooth = np.arange(window//2+1, len(g_losses)-window//2+1)

    ax.plot(epochs, g_losses, alpha=0.2, color='#2196F3')
    ax.plot(epochs, d_losses, alpha=0.2, color='#FF5722')
    ax.plot(ep_smooth, g_smooth, color='#2196F3', linewidth=2.5, label='生成器损失')
    ax.plot(ep_smooth, d_smooth, color='#FF5722', linewidth=2.5, label='判别器损失')

    ax.set_xlabel('训练轮次 (Epoch)')
    ax.set_ylabel('损失值')
    ax.set_title('图1  GAN对抗训练损失曲线')
    ax.legend(loc='best', framealpha=0.9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(f'{SAVE_DIR}/fig1_训练损失曲线.png', bbox_inches='tight')
    plt.close()
    print('  [OK] 图1 训练损失曲线')


# ============================================================
# 图2: 阶跃响应对比 (GAN vs LQR, 同一张图)
# ============================================================
def fig2_step_response_comparison(plant, gan_K, lqr_K):
    res_gan = plant.simulate(gan_K)
    res_lqr = plant.simulate(lqr_K)

    fig, axes = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
    fig.suptitle('图2  阶跃响应对比 (GAN控制器 vs LQR控制器)', fontsize=14, fontweight='bold')

    for i, (ax, ch) in enumerate(zip(axes, ['通道1 ($y_1$)', '通道2 ($y_2$)'])):
        t = res_gan['time']
        ax.plot(t, res_gan['outputs'][:, i], 'b-', linewidth=2, label='GAN控制器')
        ax.plot(t, res_lqr['outputs'][:, i], 'r--', linewidth=2, label='LQR控制器')
        ax.axhline(y=1.0, color='gray', linestyle=':', linewidth=1, label='参考值')
        ax.fill_between(t, 0.98, 1.02, color='green', alpha=0.08, label='$\\pm 2\\%$误差带')
        ax.set_ylabel(f'输出 {ch}')
        ax.legend(loc='lower right', framealpha=0.9)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(-0.05, 1.35)

    axes[1].set_xlabel('时间 (s)')
    fig.tight_layout()
    fig.savefig(f'{SAVE_DIR}/fig2_阶跃响应对比.png', bbox_inches='tight')
    plt.close()
    print('  [OK] 图2 阶跃响应对比')


# ============================================================
# 图3: 控制信号对比
# ============================================================
def fig3_control_signals(plant, gan_K, lqr_K):
    res_gan = plant.simulate(gan_K)
    res_lqr = plant.simulate(lqr_K)

    fig, axes = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
    fig.suptitle('图3  控制输入信号对比', fontsize=14, fontweight='bold')

    for i, (ax, ch) in enumerate(zip(axes, ['控制通道 $u_1$', '控制通道 $u_2$'])):
        t = res_gan['time']
        ax.plot(t, res_gan['inputs'][:, i], 'b-', linewidth=2, label='GAN控制器')
        ax.plot(t, res_lqr['inputs'][:, i], 'r--', linewidth=2, label='LQR控制器')
        ax.set_ylabel(f'{ch}')
        ax.legend(loc='best', framealpha=0.9)
        ax.grid(True, alpha=0.3)

    axes[1].set_xlabel('时间 (s)')
    fig.tight_layout()
    fig.savefig(f'{SAVE_DIR}/fig3_控制信号对比.png', bbox_inches='tight')
    plt.close()
    print('  [OK] 图3 控制信号对比')


# ============================================================
# 图4: 跟踪误差曲线
# ============================================================
def fig4_tracking_error(plant, gan_K, lqr_K):
    res_gan = plant.simulate(gan_K)
    res_lqr = plant.simulate(lqr_K)

    fig, axes = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
    fig.suptitle('图4  跟踪误差曲线对比', fontsize=14, fontweight='bold')

    for i, (ax, ch) in enumerate(zip(axes, ['通道1 ($e_1 = r_1 - y_1$)', '通道2 ($e_2 = r_2 - y_2$)'])):
        t = res_gan['time']
        e_gan = res_gan['reference'][:, i] - res_gan['outputs'][:, i]
        e_lqr = res_lqr['reference'][:, i] - res_lqr['outputs'][:, i]
        ax.plot(t, e_gan, 'b-', linewidth=2, label='GAN控制器')
        ax.plot(t, e_lqr, 'r--', linewidth=2, label='LQR控制器')
        ax.axhline(y=0, color='gray', linestyle=':', linewidth=1)
        ax.fill_between(t, -0.02, 0.02, color='green', alpha=0.08, label='$\\pm 2\\%$误差带')
        ax.set_ylabel(f'误差 {ch}')
        ax.legend(loc='best', framealpha=0.9)
        ax.grid(True, alpha=0.3)

    axes[1].set_xlabel('时间 (s)')
    fig.tight_layout()
    fig.savefig(f'{SAVE_DIR}/fig4_跟踪误差对比.png', bbox_inches='tight')
    plt.close()
    print('  [OK] 图4 跟踪误差对比')


# ============================================================
# 图5: 闭环极点分布 (z平面)
# ============================================================
def fig5_pole_map(plant, gan_K, lqr_K):
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.set_title('图5  闭环极点分布 (z平面)', fontsize=14, fontweight='bold')

    theta = np.linspace(0, 2*np.pi, 200)
    ax.plot(np.cos(theta), np.sin(theta), 'k-', linewidth=1.2, label='单位圆')

    eig_open = np.linalg.eigvals(plant.A)
    eig_gan = np.linalg.eigvals(plant.A - plant.B @ gan_K)
    eig_lqr = np.linalg.eigvals(plant.A - plant.B @ lqr_K)

    ax.scatter(eig_open.real, eig_open.imag, marker='x', s=120, c='gray',
               linewidths=2.5, zorder=5, label=f'开环极点')
    ax.scatter(eig_gan.real, eig_gan.imag, marker='o', s=100, c='#2196F3',
               edgecolors='black', linewidths=1.2, zorder=5, label=f'GAN闭环极点')
    ax.scatter(eig_lqr.real, eig_lqr.imag, marker='s', s=100, c='#FF5722',
               edgecolors='black', linewidths=1.2, zorder=5, label=f'LQR闭环极点')

    ax.set_xlabel('实部 (Re)')
    ax.set_ylabel('虚部 (Im)')
    ax.set_aspect('equal')
    ax.legend(loc='upper left', framealpha=0.9)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0.9, 1.05)
    ax.set_ylim(-0.05, 0.05)

    fig.tight_layout()
    fig.savefig(f'{SAVE_DIR}/fig5_闭环极点分布.png', bbox_inches='tight')
    plt.close()
    print('  [OK] 图5 闭环极点分布')


# ============================================================
# 图6: 性能指标对比柱状图
# ============================================================
def fig6_metrics_bar(plant, gan_K, lqr_K):
    gan_m = plant.compute_metrics(gan_K)
    lqr_m = plant.compute_metrics(lqr_K)
    p = plant.n_outputs

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle('图6  性能指标对比 (GAN vs LQR)', fontsize=14, fontweight='bold')

    colors_gan = '#2196F3'
    colors_lqr = '#FF5722'

    # (a) ISE
    ax = axes[0, 0]
    labels_a = ['$y_1$通道', '$y_2$通道']
    x = np.arange(len(labels_a))
    w = 0.3
    ax.bar(x - w/2, gan_m[:2], w, label='GAN', color=colors_gan, alpha=0.85)
    ax.bar(x + w/2, lqr_m[:2], w, label='LQR', color=colors_lqr, alpha=0.85)
    for j in range(2):
        ax.text(x[j]-w/2, gan_m[j]+0.01, f'{gan_m[j]:.3f}', ha='center', fontsize=9)
        ax.text(x[j]+w/2, lqr_m[j]+0.01, f'{lqr_m[j]:.3f}', ha='center', fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(labels_a)
    ax.set_ylabel('ISE'); ax.set_title('(a) 积分平方误差 ISE')
    ax.legend(); ax.grid(True, alpha=0.3, axis='y')

    # (b) Overshoot
    ax = axes[0, 1]
    os_gan = gan_m[2:4] * 100
    os_lqr = lqr_m[2:4] * 100
    ax.bar(x - w/2, os_gan, w, label='GAN', color=colors_gan, alpha=0.85)
    ax.bar(x + w/2, os_lqr, w, label='LQR', color=colors_lqr, alpha=0.85)
    for j in range(2):
        ax.text(x[j]-w/2, os_gan[j]+0.5, f'{os_gan[j]:.1f}%', ha='center', fontsize=9)
        ax.text(x[j]+w/2, os_lqr[j]+0.5, f'{os_lqr[j]:.1f}%', ha='center', fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(labels_a)
    ax.set_ylabel('超调量 (%)'); ax.set_title('(b) 超调量')
    ax.legend(); ax.grid(True, alpha=0.3, axis='y')

    # (c) Settling time
    ax = axes[1, 0]
    ts_gan = gan_m[4:6] * 3.0
    ts_lqr = lqr_m[4:6] * 3.0
    ax.bar(x - w/2, ts_gan, w, label='GAN', color=colors_gan, alpha=0.85)
    ax.bar(x + w/2, ts_lqr, w, label='LQR', color=colors_lqr, alpha=0.85)
    for j in range(2):
        ax.text(x[j]-w/2, ts_gan[j]+0.02, f'{ts_gan[j]:.2f}s', ha='center', fontsize=9)
        ax.text(x[j]+w/2, ts_lqr[j]+0.02, f'{ts_lqr[j]:.2f}s', ha='center', fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(labels_a)
    ax.set_ylabel('调节时间 (s)'); ax.set_title('(c) 调节时间 (2%误差带)')
    ax.legend(); ax.grid(True, alpha=0.3, axis='y')

    # (d) Control energy + stability margin
    ax = axes[1, 1]
    labels_d = ['$u_1$能耗', '$u_2$能耗', '稳定裕度']
    xd = np.arange(3)
    vals_gan = [gan_m[6], gan_m[7], gan_m[8]]
    vals_lqr = [lqr_m[6], lqr_m[7], lqr_m[8]]
    ax.bar(xd - w/2, vals_gan, w, label='GAN', color=colors_gan, alpha=0.85)
    ax.bar(xd + w/2, vals_lqr, w, label='LQR', color=colors_lqr, alpha=0.85)
    for j in range(3):
        ax.text(xd[j]-w/2, vals_gan[j]+0.2, f'{vals_gan[j]:.3f}', ha='center', fontsize=9)
        ax.text(xd[j]+w/2, vals_lqr[j]+0.2, f'{vals_lqr[j]:.3f}', ha='center', fontsize=9)
    ax.set_xticks(xd); ax.set_xticklabels(labels_d)
    ax.set_title('(d) 控制能耗与稳定裕度')
    ax.legend(); ax.grid(True, alpha=0.3, axis='y')

    fig.tight_layout()
    fig.savefig(f'{SAVE_DIR}/fig6_性能指标对比.png', bbox_inches='tight')
    plt.close()
    print('  [OK] 图6 性能指标对比')


# ============================================================
# 图7: 状态变量轨迹
# ============================================================
def fig7_state_trajectories(plant, gan_K, lqr_K):
    res_gan = plant.simulate(gan_K)
    res_lqr = plant.simulate(lqr_K)

    state_names = ['位移 $x_1$', '速度 $\\dot{x}_1$', '位移 $x_2$', '速度 $\\dot{x}_2$']
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle('图7  状态变量轨迹对比', fontsize=14, fontweight='bold')

    for i, (ax, name) in enumerate(zip(axes.flat, state_names)):
        t = res_gan['time']
        ax.plot(t, res_gan['states'][:, i], 'b-', linewidth=2, label='GAN控制器')
        ax.plot(t, res_lqr['states'][:, i], 'r--', linewidth=2, label='LQR控制器')
        ax.set_ylabel(name)
        ax.legend(loc='best', fontsize=9, framealpha=0.9)
        ax.grid(True, alpha=0.3)

    axes[1, 0].set_xlabel('时间 (s)')
    axes[1, 1].set_xlabel('时间 (s)')
    fig.tight_layout()
    fig.savefig(f'{SAVE_DIR}/fig7_状态变量轨迹.png', bbox_inches='tight')
    plt.close()
    print('  [OK] 图7 状态变量轨迹')


# ============================================================
# 图8: 生成器输出控制器参数分布 (多次采样)
# ============================================================
def fig8_generator_distribution(plant, model_path):
    from gan_mimo_controller import Generator
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    K_dim = plant.n_inputs * plant.n_states
    G = Generator(32, K_dim).to(device)
    G.load_state_dict(ckpt['generator'])
    G.eval()

    K_mean, K_std = ckpt['normalization'][0], ckpt['normalization'][1]

    n_samples = 500
    with torch.no_grad():
        z = torch.randn(n_samples, 32, device=device)
        K_norm = G(z).cpu().numpy()
    K_actual = K_norm * K_std + K_mean

    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    fig.suptitle('图8  生成器采样的控制器参数分布 (500次采样)', fontsize=14, fontweight='bold')

    param_names = [
        '$K_{11}$', '$K_{12}$', '$K_{13}$', '$K_{14}$',
        '$K_{21}$', '$K_{22}$', '$K_{23}$', '$K_{24}$'
    ]
    best_K_flat = ckpt['best_K'].flatten()

    for i, (ax, name) in enumerate(zip(axes.flat, param_names)):
        ax.hist(K_actual[:, i], bins=30, color='#2196F3', alpha=0.7, edgecolor='white')
        ax.axvline(best_K_flat[i], color='red', linewidth=2, linestyle='--', label=f'最优值={best_K_flat[i]:.2f}')
        ax.set_xlabel(name)
        ax.set_ylabel('频次')
        ax.legend(fontsize=8, framealpha=0.9)
        ax.grid(True, alpha=0.3, axis='y')

    fig.tight_layout()
    fig.savefig(f'{SAVE_DIR}/fig8_生成器参数分布.png', bbox_inches='tight')
    plt.close()
    print('  [OK] 图8 生成器参数分布')


# ============================================================
# 图9: 网络结构示意图 (文字版)
# ============================================================
def fig9_architecture():
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 7)
    ax.axis('off')
    ax.set_title('图9  GAN-MIMO控制器设计系统架构图', fontsize=14, fontweight='bold', pad=20)

    box_style = dict(boxstyle='round,pad=0.5', facecolor='#E3F2FD', edgecolor='#1565C0', linewidth=2)
    box_style_d = dict(boxstyle='round,pad=0.5', facecolor='#FBE9E7', edgecolor='#BF360C', linewidth=2)
    box_style_p = dict(boxstyle='round,pad=0.5', facecolor='#E8F5E9', edgecolor='#2E7D32', linewidth=2)
    box_style_e = dict(boxstyle='round,pad=0.5', facecolor='#FFF3E0', edgecolor='#E65100', linewidth=2)

    # 噪声
    ax.text(1.2, 5.5, '噪声向量\n$z \\sim N(0,I)$\n维度: 32', ha='center', va='center',
            fontsize=11, bbox=box_style)

    # 生成器
    ax.text(4.5, 5.5, '生成器 G\n(3层MLP+BN)\n噪声 → 控制器参数 K', ha='center', va='center',
            fontsize=11, bbox=box_style)
    ax.annotate('', xy=(3.0, 5.5), xytext=(2.4, 5.5),
                arrowprops=dict(arrowstyle='->', lw=2, color='#1565C0'))

    # 控制器K
    ax.text(8.0, 5.5, '控制器参数\n$K \\in R^{2\\times4}$\n状态反馈增益', ha='center', va='center',
            fontsize=11, bbox=box_style)
    ax.annotate('', xy=(6.5, 5.5), xytext=(5.9, 5.5),
                arrowprops=dict(arrowstyle='->', lw=2, color='#1565C0'))

    # MIMO系统
    ax.text(11.5, 5.5, 'MIMO被控对象\n(弹簧-质量-阻尼器)\n4状态2入2出', ha='center', va='center',
            fontsize=11, bbox=box_style_p)
    ax.annotate('', xy=(9.8, 5.5), xytext=(9.3, 5.5),
                arrowprops=dict(arrowstyle='->', lw=2, color='#2E7D32'))

    # 性能评估
    ax.text(11.5, 3.0, '闭环性能指标\nISE/超调/调节时间\n控制能耗/稳定裕度', ha='center', va='center',
            fontsize=11, bbox=box_style_p)
    ax.annotate('', xy=(11.5, 4.2), xytext=(11.5, 4.8),
                arrowprops=dict(arrowstyle='->', lw=2, color='#2E7D32'))

    # 判别器
    ax.text(7.0, 1.5, '判别器 D\n(3层MLP+Dropout)\n(K, 性能指标) → 高/低质量评分', ha='center', va='center',
            fontsize=11, bbox=box_style_d)
    ax.annotate('', xy=(9.2, 2.2), xytext=(11.5, 2.4),
                arrowprops=dict(arrowstyle='->', lw=2, color='#BF360C'))
    ax.annotate('', xy=(8.0, 3.5), xytext=(8.0, 4.8),
                arrowprops=dict(arrowstyle='->', lw=2, color='#1565C0', linestyle='dashed'),)
    ax.text(8.5, 4.1, '反馈\n梯度', ha='center', va='center', fontsize=9, color='#1565C0')

    # 专家数据
    ax.text(2.5, 1.5, '专家数据\n(随机LQR生成)\n500组最优控制器', ha='center', va='center',
            fontsize=11, bbox=box_style_e)
    ax.annotate('', xy=(4.8, 1.5), xytext=(4.2, 1.5),
                arrowprops=dict(arrowstyle='->', lw=2, color='#E65100'))

    # 对抗训练说明
    ax.text(4.5, 3.5, '对抗训练\n生成器试图欺骗判别器\n判别器学会区分优劣', ha='center', va='center',
            fontsize=10, color='#555555', style='italic')

    fig.tight_layout()
    fig.savefig(f'{SAVE_DIR}/fig9_系统架构图.png', bbox_inches='tight')
    plt.close()
    print('  [OK] 图9 系统架构图')


# ============================================================
# 图10: 综合性能雷达图
# ============================================================
def fig10_radar(plant, gan_K, lqr_K):
    gan_m = plant.compute_metrics(gan_K)
    lqr_m = plant.compute_metrics(lqr_K)

    categories = ['ISE\n(越小越好)', '低超调\n(越大越好)', '快速响应\n(越大越好)',
                  '低能耗\n(越大越好)', '稳定裕度\n(越大越好)']

    # 归一化到 [0, 1], 方向: 越大越好
    ise_max = max(np.mean(gan_m[:2]), np.mean(lqr_m[:2]))
    os_max = max(np.mean(gan_m[2:4]*100), np.mean(lqr_m[2:4]*100), 1)
    ts_max = max(np.mean(gan_m[4:6]*3.0), np.mean(lqr_m[4:6]*3.0), 0.1)
    ce_max = max(np.mean(gan_m[6:8]), np.mean(lqr_m[6:8]))

    gan_vals = [
        1 - np.mean(gan_m[:2]) / ise_max,
        1 - np.mean(gan_m[2:4]*100) / os_max,
        1 - np.mean(gan_m[4:6]*3.0) / ts_max,
        1 - np.mean(gan_m[6:8]) / ce_max,
        min(gan_m[8] / 0.02, 1.0),
    ]
    lqr_vals = [
        1 - np.mean(lqr_m[:2]) / ise_max,
        1 - np.mean(lqr_m[2:4]*100) / os_max,
        1 - np.mean(lqr_m[4:6]*3.0) / ts_max,
        1 - np.mean(lqr_m[6:8]) / ce_max,
        min(lqr_m[8] / 0.02, 1.0),
    ]

    N = len(categories)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]
    gan_vals += gan_vals[:1]
    lqr_vals += lqr_vals[:1]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    ax.set_title('图10  综合性能雷达图', fontsize=14, fontweight='bold', pad=30)

    ax.plot(angles, gan_vals, 'b-', linewidth=2.5, label='GAN控制器')
    ax.fill(angles, gan_vals, 'b', alpha=0.15)
    ax.plot(angles, lqr_vals, 'r--', linewidth=2.5, label='LQR控制器')
    ax.fill(angles, lqr_vals, 'r', alpha=0.1)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=11)
    ax.set_ylim(0, 1)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), framealpha=0.9)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(f'{SAVE_DIR}/fig10_综合性能雷达图.png', bbox_inches='tight')
    plt.close()
    print('  [OK] 图10 综合性能雷达图')


# ============================================================
# 主程序
# ============================================================
def main():
    import os
    os.makedirs(SAVE_DIR, exist_ok=True)

    np.random.seed(42)
    torch.manual_seed(42)

    plant = MIMOPlant(dt=0.05)
    lqr_K = compute_lqr_gain(plant, Q=np.diag([5, 1, 5, 1]), R=np.eye(2))

    model_path = r'G:\7\gan_mimo_model.pth'
    ckpt = torch.load(model_path, map_location='cpu', weights_only=False)
    gan_K = ckpt['best_K']

    # 重新跑一次训练获取loss曲线 (或从保存数据中恢复)
    # 这里重新快速训练以获取loss
    import sys
    sys.path.insert(0, r'G:\7')
    from gan_mimo_controller import train_gan

    print("重新训练以获取损失曲线数据...")
    _, _, _, g_losses, d_losses, _ = train_gan(plant, epochs=200, batch_size=32, noise_dim=32)

    print(f"\n正在生成论文图表到 {SAVE_DIR}/")
    print("-" * 50)

    fig1_training_loss(g_losses, d_losses)
    fig2_step_response_comparison(plant, gan_K, lqr_K)
    fig3_control_signals(plant, gan_K, lqr_K)
    fig4_tracking_error(plant, gan_K, lqr_K)
    fig5_pole_map(plant, gan_K, lqr_K)
    fig6_metrics_bar(plant, gan_K, lqr_K)
    fig7_state_trajectories(plant, gan_K, lqr_K)
    fig8_generator_distribution(plant, model_path)
    fig9_architecture()
    fig10_radar(plant, gan_K, lqr_K)

    print("-" * 50)
    print(f"全部10张图表已保存到 {SAVE_DIR}/")


if __name__ == '__main__':
    main()
