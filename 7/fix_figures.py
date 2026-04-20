"""修复图5、图9、图10"""

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from scipy import signal
from scipy.linalg import solve_discrete_are

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 12
plt.rcParams['figure.dpi'] = 200

SAVE_DIR = r'G:\7\figures'


class MIMOPlant:
    def __init__(self, dt=0.05):
        m1, m2 = 1.0, 1.5
        k1, k2, k12 = 2.0, 3.0, 0.5
        c1, c2 = 0.3, 0.4
        Ac = np.array([[0,1,0,0],[-(k1+k12)/m1,-c1/m1,k12/m1,0],
                        [0,0,0,1],[k12/m2,0,-(k2+k12)/m2,-c2/m2]])
        Bc = np.array([[0,0],[1/m1,0],[0,0],[0,1/m2]])
        Cc = np.array([[1,0,0,0],[0,0,1,0]])
        sys_d = signal.StateSpace(Ac, Bc, Cc, np.zeros((2,2))).to_discrete(dt, method='zoh')
        self.A, self.B, self.C = sys_d.A, sys_d.B, sys_d.C
        self.dt, self.n_states, self.n_inputs, self.n_outputs = dt, 4, 2, 2

    def compute_metrics(self, K, T=3.0):
        steps = int(T / self.dt)
        ref = np.ones((steps, self.n_outputs))
        try:
            A_cl = self.A - self.B @ K
            eigs = np.abs(np.linalg.eigvals(A_cl))
            if np.any(eigs >= 1.0): return None
            K_r = np.linalg.pinv(self.C @ np.linalg.inv(np.eye(4) - A_cl) @ self.B)
        except: return None
        x = np.zeros(4)
        y_all, u_all = np.zeros((steps,2)), np.zeros((steps,2))
        for k in range(steps):
            y = self.C @ x; u = np.clip(-K @ x + K_r @ ref[k], -10, 10)
            y_all[k], u_all[k] = y, u; x = self.A @ x + self.B @ u
        t = np.arange(steps)*self.dt; error = ref - y_all; dt = self.dt
        ise = np.sum(error**2, axis=0)*dt
        os_pct = np.array([max(0,(np.max(y_all[:,i])-1.0))*100 for i in range(2)])
        ts = np.zeros(2)
        for i in range(2):
            outside = np.where(np.abs(y_all[:,i]-1.0)>0.02)[0]
            ts[i] = t[outside[-1]] if len(outside)>0 else 0
        ce = np.sum(u_all**2, axis=0)*dt
        sm = 1.0 - np.max(np.abs(np.linalg.eigvals(self.A - self.B @ K)))
        return np.concatenate([ise, os_pct/100, ts/T, ce, [sm]])


def compute_lqr_gain(plant, Q=None, R=None):
    if Q is None: Q = np.eye(4)
    if R is None: R = np.eye(2)
    P = solve_discrete_are(plant.A, plant.B, Q, R)
    return np.linalg.inv(R + plant.B.T @ P @ plant.B) @ (plant.B.T @ P @ plant.A)


# ============================================================
# 图5: 修复 -- 全局单位圆 + 局部放大
# ============================================================
def fix_fig5(plant, gan_K, lqr_K):
    eig_open = np.linalg.eigvals(plant.A)
    eig_gan = np.linalg.eigvals(plant.A - plant.B @ gan_K)
    eig_lqr = np.linalg.eigvals(plant.A - plant.B @ lqr_K)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6),
                                    gridspec_kw={'width_ratios': [1, 1.2]})
    fig.suptitle('图5  闭环极点分布 (z平面)', fontsize=14, fontweight='bold')

    theta = np.linspace(0, 2*np.pi, 300)

    # ---- 左图: 全局视图 ----
    ax1.plot(np.cos(theta), np.sin(theta), 'k-', linewidth=1.5, label='单位圆')
    ax1.scatter(eig_open.real, eig_open.imag, marker='x', s=150, c='gray',
                linewidths=3, zorder=5, label='开环极点')
    ax1.scatter(eig_gan.real, eig_gan.imag, marker='o', s=120, c='#2196F3',
                edgecolors='black', linewidths=1.5, zorder=5, label='GAN闭环极点')
    ax1.scatter(eig_lqr.real, eig_lqr.imag, marker='s', s=120, c='#FF5722',
                edgecolors='black', linewidths=1.5, zorder=5, label='LQR闭环极点')

    from matplotlib.patches import Rectangle
    rect = Rectangle((0.9, -0.09), 0.12, 0.18, linewidth=2,
                      edgecolor='green', facecolor='none', linestyle='--', alpha=0.8)
    ax1.add_patch(rect)
    ax1.annotate('放大区域 →', xy=(0.96, 0.09), fontsize=11, color='green',
                 fontweight='bold', ha='center')

    ax1.set_xlabel('实部 (Re)')
    ax1.set_ylabel('虚部 (Im)')
    ax1.set_title('(a) 全局视图')
    ax1.set_aspect('equal')
    ax1.legend(loc='upper left', fontsize=10, framealpha=0.9)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(-1.3, 1.3)
    ax1.set_ylim(-1.3, 1.3)

    # ---- 右图: 局部放大（不用equal aspect，充分利用空间）----
    ax2.plot(np.cos(theta), np.sin(theta), 'k-', linewidth=2, label='单位圆')
    ax2.scatter(eig_open.real, eig_open.imag, marker='x', s=250, c='gray',
                linewidths=3.5, zorder=5, label='开环极点')
    ax2.scatter(eig_gan.real, eig_gan.imag, marker='o', s=220, c='#2196F3',
                edgecolors='black', linewidths=2, zorder=5, label='GAN闭环极点')
    ax2.scatter(eig_lqr.real, eig_lqr.imag, marker='s', s=220, c='#FF5722',
                edgecolors='black', linewidths=2, zorder=5, label='LQR闭环极点')

    # 按虚部正/负分组标注，避免重叠
    gan_pos = sorted([e for e in eig_gan if e.imag >= 0], key=lambda e: e.imag, reverse=True)
    lqr_pos = sorted([e for e in eig_lqr if e.imag >= 0], key=lambda e: e.imag, reverse=True)
    open_pos = sorted([e for e in eig_open if e.imag >= 0], key=lambda e: e.imag, reverse=True)

    text_y = 0.07
    for e in gan_pos:
        ax2.annotate(f'GAN: {e.real:.4f}{e.imag:+.4f}j',
                     xy=(e.real, e.imag), xytext=(0.905, text_y),
                     fontsize=9, color='#1565C0', fontweight='bold',
                     arrowprops=dict(arrowstyle='->', color='#1565C0', lw=1.5))
        text_y -= 0.016

    for e in lqr_pos:
        ax2.annotate(f'LQR: {e.real:.4f}{e.imag:+.4f}j',
                     xy=(e.real, e.imag), xytext=(0.905, text_y),
                     fontsize=9, color='#BF360C', fontweight='bold',
                     arrowprops=dict(arrowstyle='->', color='#BF360C', lw=1.5))
        text_y -= 0.016

    for e in open_pos:
        ax2.annotate(f'开环: {e.real:.4f}{e.imag:+.4f}j',
                     xy=(e.real, e.imag), xytext=(0.905, text_y),
                     fontsize=9, color='gray', fontweight='bold',
                     arrowprops=dict(arrowstyle='->', color='gray', lw=1.5))
        text_y -= 0.016

    ax2.set_xlabel('实部 (Re)', fontsize=12)
    ax2.set_ylabel('虚部 (Im)', fontsize=12)
    ax2.set_title('(b) 局部放大')
    ax2.legend(loc='lower left', fontsize=9, framealpha=0.9)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(0.90, 1.01)
    ax2.set_ylim(-0.09, 0.09)

    fig.tight_layout()
    fig.savefig(f'{SAVE_DIR}/fig5_闭环极点分布.png', bbox_inches='tight')
    plt.close()
    print('  [OK] 图5 闭环极点分布 (已修复)')


# ============================================================
# 图9: 修复 -- 加大字号、改善布局
# ============================================================
def fix_fig9():
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis('off')
    ax.set_title('图9  GAN-MIMO控制器设计系统架构图', fontsize=16, fontweight='bold', pad=15)

    # 样式定义
    sty_g = dict(boxstyle='round,pad=0.6', facecolor='#E3F2FD', edgecolor='#1565C0', linewidth=2.5)
    sty_d = dict(boxstyle='round,pad=0.6', facecolor='#FBE9E7', edgecolor='#BF360C', linewidth=2.5)
    sty_p = dict(boxstyle='round,pad=0.6', facecolor='#E8F5E9', edgecolor='#2E7D32', linewidth=2.5)
    sty_e = dict(boxstyle='round,pad=0.6', facecolor='#FFF3E0', edgecolor='#E65100', linewidth=2.5)
    arr = dict(arrowstyle='->', lw=2.5)

    # 上层: 生成器通路
    ax.text(1.5, 7, '随机噪声\n$z \\sim \\mathcal{N}(0, I)$\n维度: 32',
            ha='center', va='center', fontsize=13, bbox=sty_g)

    ax.annotate('', xy=(3.5, 7), xytext=(2.8, 7), arrowprops={**arr, 'color': '#1565C0'})

    ax.text(5.5, 7, '生成器 G\n(3层全连接+BN)\n输出: 控制器参数 $K$',
            ha='center', va='center', fontsize=13, bbox=sty_g)

    ax.annotate('', xy=(7.8, 7), xytext=(7.2, 7), arrowprops={**arr, 'color': '#1565C0'})

    ax.text(9.8, 7, '状态反馈控制器\n$u = -Kx + K_r r$\n$K \\in \\mathbb{R}^{2 \\times 4}$',
            ha='center', va='center', fontsize=13, bbox=sty_g)

    ax.annotate('', xy=(12, 7), xytext=(11.5, 7), arrowprops={**arr, 'color': '#2E7D32'})

    ax.text(14, 7, 'MIMO被控对象\n弹簧-质量-阻尼器\n4状态/2输入/2输出',
            ha='center', va='center', fontsize=13, bbox=sty_p)

    # 右侧下: 性能评估
    ax.annotate('', xy=(14, 5.2), xytext=(14, 5.8), arrowprops={**arr, 'color': '#2E7D32'})

    ax.text(14, 4.2, '闭环仿真\n计算性能指标',
            ha='center', va='center', fontsize=13, bbox=sty_p)

    # 指标列表
    ax.text(14, 2.8, 'ISE (积分平方误差)\n超调量 / 调节时间\n控制能耗 / 稳定裕度',
            ha='center', va='center', fontsize=11, color='#2E7D32',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='#F1F8E9', edgecolor='#AED581', linewidth=1.5))

    ax.annotate('', xy=(14, 3.4), xytext=(14, 3.6), arrowprops={**arr, 'color': '#2E7D32'})

    # 中间: 判别器
    ax.annotate('', xy=(11.2, 2), xytext=(12.8, 2.8), arrowprops={**arr, 'color': '#BF360C'})

    ax.text(8, 2, '判别器 D (性能评估器)\n(3层全连接+Dropout)\n输入: ($K$, 性能指标) → 质量评分 [0,1]',
            ha='center', va='center', fontsize=13, bbox=sty_d)

    # 左下: 专家数据
    ax.text(2.5, 2, '专家控制器数据\n随机LQR生成\n500组高质量 $K$',
            ha='center', va='center', fontsize=13, bbox=sty_e)

    ax.annotate('', xy=(5.2, 2), xytext=(4.5, 2), arrowprops={**arr, 'color': '#E65100'})
    ax.text(4.85, 2.4, '"真实"样本', ha='center', fontsize=11, color='#E65100', fontweight='bold')

    # 反馈箭头: D -> G
    ax.annotate('', xy=(5.5, 5.8), xytext=(7, 3.0),
                arrowprops=dict(arrowstyle='->', lw=2.5, color='#7B1FA2', linestyle='dashed'))
    ax.text(5.2, 4.5, '反馈梯度\n(对抗信号)', ha='center', va='center',
            fontsize=12, color='#7B1FA2', fontweight='bold')

    # K到D的连线
    ax.annotate('', xy=(9.8, 3.0), xytext=(9.8, 5.8),
                arrowprops=dict(arrowstyle='->', lw=2, color='#1565C0', linestyle='dotted'))
    ax.text(10.3, 4.4, '$K$参数', ha='center', fontsize=10, color='#1565C0')

    fig.tight_layout()
    fig.savefig(f'{SAVE_DIR}/fig9_系统架构图.png', bbox_inches='tight')
    plt.close()
    print('  [OK] 图9 系统架构图 (已修复)')


# ============================================================
# 图10: 修复 -- 改善归一化，让各维度都有区分度
# ============================================================
def fix_fig10(plant, gan_K, lqr_K):
    gan_m = plant.compute_metrics(gan_K)
    lqr_m = plant.compute_metrics(lqr_K)

    categories = ['跟踪精度\n(ISE)', '低超调', '快速响应\n(调节时间)', '低能耗', '稳定裕度']

    # 用百分制打分 [0, 100], 基于实际工程经验范围
    def score_ise(v):
        # ISE范围约0~2, 越小越好
        return max(0, min(100, (1 - v/2.0) * 100))

    def score_os(v_pct):
        # 超调0%=100分, 30%=0分
        return max(0, min(100, (1 - v_pct/30) * 100))

    def score_ts(v_s):
        # 调节时间0s=100分, 3s=0分
        return max(0, min(100, (1 - v_s/3.0) * 100))

    def score_ce(v):
        # 能耗0=100, 30=0
        return max(0, min(100, (1 - v/30) * 100))

    def score_sm(v):
        # 裕度0=0, 0.05=100
        return max(0, min(100, v/0.05 * 100))

    gan_scores = [
        score_ise(np.mean(gan_m[:2])),
        score_os(np.mean(gan_m[2:4]) * 100),
        score_ts(np.mean(gan_m[4:6]) * 3.0),
        score_ce(np.mean(gan_m[6:8])),
        score_sm(gan_m[8]),
    ]
    lqr_scores = [
        score_ise(np.mean(lqr_m[:2])),
        score_os(np.mean(lqr_m[2:4]) * 100),
        score_ts(np.mean(lqr_m[4:6]) * 3.0),
        score_ce(np.mean(lqr_m[6:8])),
        score_sm(lqr_m[8]),
    ]

    N = len(categories)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]
    gan_scores += gan_scores[:1]
    lqr_scores += lqr_scores[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    ax.set_title('图10  综合性能评分雷达图 (百分制)', fontsize=14, fontweight='bold', pad=30)

    ax.plot(angles, gan_scores, 'b-o', linewidth=2.5, markersize=8, label='GAN控制器')
    ax.fill(angles, gan_scores, 'b', alpha=0.15)
    ax.plot(angles, lqr_scores, 'r--s', linewidth=2.5, markersize=8, label='LQR控制器')
    ax.fill(angles, lqr_scores, 'r', alpha=0.1)

    # 标注分数值
    for i in range(N):
        angle = angles[i]
        r_offset = 8
        ax.text(angle, gan_scores[i]+r_offset, f'{gan_scores[i]:.0f}',
                ha='center', va='bottom', fontsize=10, color='blue', fontweight='bold')
        ax.text(angle, lqr_scores[i]-r_offset, f'{lqr_scores[i]:.0f}',
                ha='center', va='top', fontsize=10, color='red', fontweight='bold')

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=12)
    ax.set_ylim(0, 100)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_yticklabels(['20', '40', '60', '80', '100'], fontsize=9)
    ax.legend(loc='upper right', bbox_to_anchor=(1.35, 1.1), fontsize=12, framealpha=0.9)
    ax.grid(True, alpha=0.4)

    fig.tight_layout()
    fig.savefig(f'{SAVE_DIR}/fig10_综合性能雷达图.png', bbox_inches='tight')
    plt.close()
    print('  [OK] 图10 综合性能雷达图 (已修复)')


if __name__ == '__main__':
    plant = MIMOPlant(dt=0.05)
    lqr_K = compute_lqr_gain(plant, Q=np.diag([5,1,5,1]), R=np.eye(2))
    ckpt = torch.load(r'G:\7\gan_mimo_model.pth', map_location='cpu', weights_only=False)
    gan_K = ckpt['best_K']

    print("修复问题图表...")
    fix_fig5(plant, gan_K, lqr_K)
    fix_fig9()
    fix_fig10(plant, gan_K, lqr_K)
    print("修复完成!")
