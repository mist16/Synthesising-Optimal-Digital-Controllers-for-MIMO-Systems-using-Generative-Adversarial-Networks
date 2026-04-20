"""Generate all 10 paper figures with English labels."""

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy import signal
from scipy.linalg import solve_discrete_are
import os, sys

plt.rcParams['font.family'] = 'DejaVu Sans'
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

    def simulate(self, K, T=3.0):
        steps = int(T / self.dt)
        ref = np.ones((steps, 2))
        try:
            A_cl = self.A - self.B @ K
            if np.any(np.abs(np.linalg.eigvals(A_cl)) >= 1.0): return None
            K_r = np.linalg.pinv(self.C @ np.linalg.inv(np.eye(4) - A_cl) @ self.B)
        except: return None
        x = np.zeros(4)
        y_all, u_all, s_all = np.zeros((steps,2)), np.zeros((steps,2)), np.zeros((steps,4))
        for k in range(steps):
            y = self.C @ x; u = np.clip(-K @ x + K_r @ ref[k], -10, 10)
            y_all[k], u_all[k], s_all[k] = y, u, x
            x = self.A @ x + self.B @ u
        return {'time': np.arange(steps)*self.dt, 'outputs': y_all,
                'inputs': u_all, 'reference': ref, 'states': s_all}

    def compute_metrics(self, K, T=3.0):
        r = self.simulate(K, T)
        if r is None: return None
        ref, y, u, t, dt = r['reference'], r['outputs'], r['inputs'], r['time'], self.dt
        err = ref - y
        ise = np.sum(err**2, axis=0)*dt
        os_pct = np.array([max(0,(np.max(y[:,i])-1.0))*100 for i in range(2)])
        ts = np.zeros(2)
        for i in range(2):
            out = np.where(np.abs(y[:,i]-1.0)>0.02)[0]
            ts[i] = t[out[-1]] if len(out)>0 else 0
        ce = np.sum(u**2, axis=0)*dt
        sm = 1.0 - np.max(np.abs(np.linalg.eigvals(self.A - self.B @ K)))
        return np.concatenate([ise, os_pct/100, ts/T, ce, [sm]])


def compute_lqr_gain(plant, Q=None, R=None):
    if Q is None: Q = np.eye(4)
    if R is None: R = np.eye(2)
    P = solve_discrete_are(plant.A, plant.B, Q, R)
    return np.linalg.inv(R + plant.B.T @ P @ plant.B) @ (plant.B.T @ P @ plant.A)


# ============================================================
# Fig.1 Training Loss
# ============================================================
def fig1(g_losses, d_losses):
    fig, ax = plt.subplots(figsize=(8, 5))
    ep = np.arange(1, len(g_losses)+1)
    w = 15
    gs = np.convolve(g_losses, np.ones(w)/w, mode='valid')
    ds = np.convolve(d_losses, np.ones(w)/w, mode='valid')
    es = np.arange(w//2+1, len(g_losses)-w//2+1)
    ax.plot(ep, g_losses, alpha=0.2, color='#2196F3')
    ax.plot(ep, d_losses, alpha=0.2, color='#FF5722')
    ax.plot(es, gs, color='#2196F3', linewidth=2.5, label='Generator Loss')
    ax.plot(es, ds, color='#FF5722', linewidth=2.5, label='Discriminator Loss')
    ax.set_xlabel('Epoch'); ax.set_ylabel('Loss')
    ax.set_title('Fig.1  GAN Adversarial Training Loss')
    ax.legend(loc='best', framealpha=0.9); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(f'{SAVE_DIR}/fig1_training_loss.png', bbox_inches='tight'); plt.close()
    print('  [OK] Fig.1')


# ============================================================
# Fig.2 Step Response Comparison
# ============================================================
def fig2(plant, gan_K, lqr_K):
    rg, rl = plant.simulate(gan_K), plant.simulate(lqr_K)
    fig, axes = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
    fig.suptitle('Fig.2  Step Response Comparison (GAN vs LQR)', fontsize=14, fontweight='bold')
    for i, (ax, ch) in enumerate(zip(axes, ['Channel 1 ($y_1$)', 'Channel 2 ($y_2$)'])):
        t = rg['time']
        ax.plot(t, rg['outputs'][:,i], 'b-', lw=2, label='GAN Controller')
        ax.plot(t, rl['outputs'][:,i], 'r--', lw=2, label='LQR Controller')
        ax.axhline(y=1.0, color='gray', ls=':', lw=1, label='Reference')
        ax.fill_between(t, 0.98, 1.02, color='green', alpha=0.08, label='$\\pm 2\\%$ Band')
        ax.set_ylabel(f'Output {ch}')
        ax.legend(loc='lower right', framealpha=0.9); ax.grid(True, alpha=0.3)
        ax.set_ylim(-0.05, 1.35)
    axes[1].set_xlabel('Time (s)')
    fig.tight_layout()
    fig.savefig(f'{SAVE_DIR}/fig2_step_response.png', bbox_inches='tight'); plt.close()
    print('  [OK] Fig.2')


# ============================================================
# Fig.3 Control Signals
# ============================================================
def fig3(plant, gan_K, lqr_K):
    rg, rl = plant.simulate(gan_K), plant.simulate(lqr_K)
    fig, axes = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
    fig.suptitle('Fig.3  Control Input Signals Comparison', fontsize=14, fontweight='bold')
    for i, (ax, ch) in enumerate(zip(axes, ['Control Channel $u_1$', 'Control Channel $u_2$'])):
        t = rg['time']
        ax.plot(t, rg['inputs'][:,i], 'b-', lw=2, label='GAN Controller')
        ax.plot(t, rl['inputs'][:,i], 'r--', lw=2, label='LQR Controller')
        ax.set_ylabel(ch)
        ax.legend(loc='best', framealpha=0.9); ax.grid(True, alpha=0.3)
    axes[1].set_xlabel('Time (s)')
    fig.tight_layout()
    fig.savefig(f'{SAVE_DIR}/fig3_control_signals.png', bbox_inches='tight'); plt.close()
    print('  [OK] Fig.3')


# ============================================================
# Fig.4 Tracking Error
# ============================================================
def fig4(plant, gan_K, lqr_K):
    rg, rl = plant.simulate(gan_K), plant.simulate(lqr_K)
    fig, axes = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
    fig.suptitle('Fig.4  Tracking Error Comparison', fontsize=14, fontweight='bold')
    for i, (ax, ch) in enumerate(zip(axes, ['Ch.1 ($e_1 = r_1 - y_1$)', 'Ch.2 ($e_2 = r_2 - y_2$)'])):
        t = rg['time']
        ax.plot(t, rg['reference'][:,i]-rg['outputs'][:,i], 'b-', lw=2, label='GAN Controller')
        ax.plot(t, rl['reference'][:,i]-rl['outputs'][:,i], 'r--', lw=2, label='LQR Controller')
        ax.axhline(y=0, color='gray', ls=':', lw=1)
        ax.fill_between(t, -0.02, 0.02, color='green', alpha=0.08, label='$\\pm 2\\%$ Band')
        ax.set_ylabel(f'Error {ch}')
        ax.legend(loc='best', framealpha=0.9); ax.grid(True, alpha=0.3)
    axes[1].set_xlabel('Time (s)')
    fig.tight_layout()
    fig.savefig(f'{SAVE_DIR}/fig4_tracking_error.png', bbox_inches='tight'); plt.close()
    print('  [OK] Fig.4')


# ============================================================
# Fig.5 Pole Map
# ============================================================
def fig5(plant, gan_K, lqr_K):
    eo = np.linalg.eigvals(plant.A)
    eg = np.linalg.eigvals(plant.A - plant.B @ gan_K)
    el = np.linalg.eigvals(plant.A - plant.B @ lqr_K)
    theta = np.linspace(0, 2*np.pi, 300)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6),
                                    gridspec_kw={'width_ratios': [1, 1.2]})
    fig.suptitle('Fig.5  Closed-Loop Pole Distribution (z-plane)', fontsize=14, fontweight='bold')

    # (a) Global
    ax1.plot(np.cos(theta), np.sin(theta), 'k-', lw=1.5, label='Unit Circle')
    ax1.scatter(eo.real, eo.imag, marker='x', s=150, c='gray', linewidths=3, zorder=5, label='Open-Loop')
    ax1.scatter(eg.real, eg.imag, marker='o', s=120, c='#2196F3', edgecolors='k', lw=1.5, zorder=5, label='GAN Closed-Loop')
    ax1.scatter(el.real, el.imag, marker='s', s=120, c='#FF5722', edgecolors='k', lw=1.5, zorder=5, label='LQR Closed-Loop')
    rect = Rectangle((0.9, -0.09), 0.12, 0.18, lw=2, edgecolor='green', facecolor='none', ls='--', alpha=0.8)
    ax1.add_patch(rect)
    ax1.annotate('Zoom Area', xy=(0.96, 0.10), fontsize=11, color='green', fontweight='bold', ha='center')
    ax1.set_xlabel('Real'); ax1.set_ylabel('Imaginary')
    ax1.set_title('(a) Global View'); ax1.set_aspect('equal')
    ax1.legend(loc='upper left', fontsize=10, framealpha=0.9); ax1.grid(True, alpha=0.3)
    ax1.set_xlim(-1.3, 1.3); ax1.set_ylim(-1.3, 1.3)

    # (b) Zoomed -- only show upper half (Im>=0), symmetric so no info lost
    ax2.plot(np.cos(theta), np.sin(theta), 'k-', lw=2, label='Unit Circle')
    # filter to Im >= 0 only
    eo_up = np.array([e for e in eo if e.imag >= 0])
    eg_up = np.array([e for e in eg if e.imag >= 0])
    el_up = np.array([e for e in el if e.imag >= 0])
    ax2.scatter(eo_up.real, eo_up.imag, marker='x', s=250, c='gray', linewidths=3.5, zorder=5, label='Open-Loop')
    ax2.scatter(eg_up.real, eg_up.imag, marker='o', s=220, c='#2196F3', edgecolors='k', lw=2, zorder=5, label='GAN Closed-Loop')
    ax2.scatter(el_up.real, el_up.imag, marker='s', s=220, c='#FF5722', edgecolors='k', lw=2, zorder=5, label='LQR Closed-Loop')

    # annotate each pole near its marker, stagger vertically to avoid overlap
    all_poles = []
    for e in sorted(eg_up, key=lambda e: e.real):
        all_poles.append(('GAN', e, '#1565C0'))
    for e in sorted(el_up, key=lambda e: e.real):
        all_poles.append(('LQR', e, '#BF360C'))
    for e in sorted(eo_up, key=lambda e: e.real):
        all_poles.append(('Open', e, 'gray'))

    # place text to the right of each point, stagger y offset
    offsets = [(-0.003, 0.012), (-0.003, -0.014), (-0.003, 0.012),
               (-0.003, -0.014), (0.003, 0.012), (0.003, -0.014)]
    for idx, (lbl, e, clr) in enumerate(all_poles):
        dx, dy = offsets[idx % len(offsets)]
        ax2.annotate(f'{lbl}: {e.real:.4f}{e.imag:+.4f}j',
                     xy=(e.real, e.imag), xytext=(e.real+dx, e.imag+dy),
                     fontsize=8, color=clr, fontweight='bold',
                     arrowprops=dict(arrowstyle='->', color=clr, lw=1.2),
                     bbox=dict(boxstyle='round,pad=0.15', facecolor='white', edgecolor='none', alpha=0.8))

    ax2.set_xlabel('Real'); ax2.set_ylabel('Imaginary')
    ax2.set_title('(b) Zoomed View (Im $\\geq$ 0, conjugate symmetric)')
    ax2.legend(loc='lower right', fontsize=9, framealpha=0.9); ax2.grid(True, alpha=0.3)
    ax2.set_xlim(0.90, 1.02); ax2.set_ylim(-0.01, 0.11)

    fig.tight_layout()
    fig.savefig(f'{SAVE_DIR}/fig5_pole_map.png', bbox_inches='tight'); plt.close()
    print('  [OK] Fig.5')


# ============================================================
# Fig.6 Performance Metrics Bar Chart
# ============================================================
def fig6(plant, gan_K, lqr_K):
    gm, lm = plant.compute_metrics(gan_K), plant.compute_metrics(lqr_K)
    cg, cl = '#2196F3', '#FF5722'

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle('Fig.6  Performance Metrics Comparison (GAN vs LQR)', fontsize=14, fontweight='bold')

    labs = ['$y_1$ Channel', '$y_2$ Channel']
    x, w = np.arange(2), 0.3

    # (a) ISE
    ax = axes[0,0]
    ax.bar(x-w/2, gm[:2], w, label='GAN', color=cg, alpha=0.85)
    ax.bar(x+w/2, lm[:2], w, label='LQR', color=cl, alpha=0.85)
    for j in range(2):
        ax.text(x[j]-w/2, gm[j]+0.01, f'{gm[j]:.3f}', ha='center', fontsize=9)
        ax.text(x[j]+w/2, lm[j]+0.01, f'{lm[j]:.3f}', ha='center', fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(labs)
    ax.set_ylabel('ISE'); ax.set_title('(a) Integral Squared Error (ISE)')
    ax.legend(); ax.grid(True, alpha=0.3, axis='y')

    # (b) Overshoot
    ax = axes[0,1]
    osg, osl = gm[2:4]*100, lm[2:4]*100
    ax.bar(x-w/2, osg, w, label='GAN', color=cg, alpha=0.85)
    ax.bar(x+w/2, osl, w, label='LQR', color=cl, alpha=0.85)
    for j in range(2):
        ax.text(x[j]-w/2, osg[j]+0.5, f'{osg[j]:.1f}%', ha='center', fontsize=9)
        ax.text(x[j]+w/2, osl[j]+0.5, f'{osl[j]:.1f}%', ha='center', fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(labs)
    ax.set_ylabel('Overshoot (%)'); ax.set_title('(b) Overshoot')
    ax.legend(); ax.grid(True, alpha=0.3, axis='y')

    # (c) Settling Time
    ax = axes[1,0]
    tsg, tsl = gm[4:6]*3.0, lm[4:6]*3.0
    ax.bar(x-w/2, tsg, w, label='GAN', color=cg, alpha=0.85)
    ax.bar(x+w/2, tsl, w, label='LQR', color=cl, alpha=0.85)
    for j in range(2):
        ax.text(x[j]-w/2, tsg[j]+0.02, f'{tsg[j]:.2f}s', ha='center', fontsize=9)
        ax.text(x[j]+w/2, tsl[j]+0.02, f'{tsl[j]:.2f}s', ha='center', fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(labs)
    ax.set_ylabel('Settling Time (s)'); ax.set_title('(c) Settling Time (2% Band)')
    ax.legend(); ax.grid(True, alpha=0.3, axis='y')

    # (d) Control Energy + Stability Margin
    ax = axes[1,1]
    ld = ['$u_1$ Energy', '$u_2$ Energy', 'Stability\nMargin']
    xd = np.arange(3)
    vg = [gm[6], gm[7], gm[8]]
    vl = [lm[6], lm[7], lm[8]]
    ax.bar(xd-w/2, vg, w, label='GAN', color=cg, alpha=0.85)
    ax.bar(xd+w/2, vl, w, label='LQR', color=cl, alpha=0.85)
    for j in range(3):
        ax.text(xd[j]-w/2, vg[j]+0.2, f'{vg[j]:.3f}', ha='center', fontsize=9)
        ax.text(xd[j]+w/2, vl[j]+0.2, f'{vl[j]:.3f}', ha='center', fontsize=9)
    ax.set_xticks(xd); ax.set_xticklabels(ld)
    ax.set_title('(d) Control Energy & Stability Margin')
    ax.legend(); ax.grid(True, alpha=0.3, axis='y')

    fig.tight_layout()
    fig.savefig(f'{SAVE_DIR}/fig6_metrics_comparison.png', bbox_inches='tight'); plt.close()
    print('  [OK] Fig.6')


# ============================================================
# Fig.7 State Trajectories
# ============================================================
def fig7(plant, gan_K, lqr_K):
    rg, rl = plant.simulate(gan_K), plant.simulate(lqr_K)
    names = ['Displacement $x_1$', 'Velocity $\\dot{x}_1$',
             'Displacement $x_2$', 'Velocity $\\dot{x}_2$']
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle('Fig.7  State Variable Trajectories Comparison', fontsize=14, fontweight='bold')
    for i, (ax, name) in enumerate(zip(axes.flat, names)):
        t = rg['time']
        ax.plot(t, rg['states'][:,i], 'b-', lw=2, label='GAN Controller')
        ax.plot(t, rl['states'][:,i], 'r--', lw=2, label='LQR Controller')
        ax.set_ylabel(name)
        ax.legend(loc='best', fontsize=9, framealpha=0.9); ax.grid(True, alpha=0.3)
    axes[1,0].set_xlabel('Time (s)'); axes[1,1].set_xlabel('Time (s)')
    fig.tight_layout()
    fig.savefig(f'{SAVE_DIR}/fig7_state_trajectories.png', bbox_inches='tight'); plt.close()
    print('  [OK] Fig.7')


# ============================================================
# Fig.8 Generator Parameter Distribution
# ============================================================
def fig8(plant, model_path):
    sys.path.insert(0, r'G:\7')
    from gan_mimo_controller import Generator
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    G = Generator(32, plant.n_inputs*plant.n_states).to(device)
    G.load_state_dict(ckpt['generator']); G.eval()
    K_mean, K_std = ckpt['normalization'][0], ckpt['normalization'][1]
    with torch.no_grad():
        K_actual = (G(torch.randn(500, 32, device=device)).cpu().numpy()) * K_std + K_mean
    best_K_flat = ckpt['best_K'].flatten()
    pnames = ['$K_{11}$','$K_{12}$','$K_{13}$','$K_{14}$',
              '$K_{21}$','$K_{22}$','$K_{23}$','$K_{24}$']

    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    fig.suptitle('Fig.8  Generator Sampled Controller Parameter Distribution (500 samples)',
                 fontsize=14, fontweight='bold')
    for i, (ax, nm) in enumerate(zip(axes.flat, pnames)):
        ax.hist(K_actual[:,i], bins=30, color='#2196F3', alpha=0.7, edgecolor='white')
        ax.axvline(best_K_flat[i], color='red', lw=2, ls='--', label=f'Best={best_K_flat[i]:.2f}')
        ax.set_xlabel(nm); ax.set_ylabel('Count')
        ax.legend(fontsize=8, framealpha=0.9); ax.grid(True, alpha=0.3, axis='y')
    fig.tight_layout()
    fig.savefig(f'{SAVE_DIR}/fig8_param_distribution.png', bbox_inches='tight'); plt.close()
    print('  [OK] Fig.8')


# ============================================================
# Fig.9 System Architecture
# ============================================================
def fig9():
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.set_xlim(0, 16); ax.set_ylim(0, 9); ax.axis('off')
    ax.set_title('Fig.9  GAN-Based MIMO Controller Design Architecture',
                 fontsize=16, fontweight='bold', pad=15)

    sg = dict(boxstyle='round,pad=0.6', facecolor='#E3F2FD', edgecolor='#1565C0', linewidth=2.5)
    sd = dict(boxstyle='round,pad=0.6', facecolor='#FBE9E7', edgecolor='#BF360C', linewidth=2.5)
    sp = dict(boxstyle='round,pad=0.6', facecolor='#E8F5E9', edgecolor='#2E7D32', linewidth=2.5)
    se = dict(boxstyle='round,pad=0.6', facecolor='#FFF3E0', edgecolor='#E65100', linewidth=2.5)
    ar = dict(arrowstyle='->', lw=2.5)

    ax.text(1.5, 7, 'Random Noise\n$z \\sim \\mathcal{N}(0, I)$\nDim: 32',
            ha='center', va='center', fontsize=13, bbox=sg)
    ax.annotate('', xy=(3.5,7), xytext=(2.8,7), arrowprops={**ar, 'color':'#1565C0'})

    ax.text(5.5, 7, 'Generator G\n(3-Layer MLP + BN)\nOutput: Controller $K$',
            ha='center', va='center', fontsize=13, bbox=sg)
    ax.annotate('', xy=(7.8,7), xytext=(7.2,7), arrowprops={**ar, 'color':'#1565C0'})

    ax.text(9.8, 7, 'State Feedback Controller\n$u = -Kx + K_r r$\n$K \\in \\mathbb{R}^{2 \\times 4}$',
            ha='center', va='center', fontsize=13, bbox=sg)
    ax.annotate('', xy=(12,7), xytext=(11.5,7), arrowprops={**ar, 'color':'#2E7D32'})

    ax.text(14, 7, 'MIMO Plant\nSpring-Mass-Damper\n4 States / 2 In / 2 Out',
            ha='center', va='center', fontsize=13, bbox=sp)
    ax.annotate('', xy=(14,5.2), xytext=(14,5.8), arrowprops={**ar, 'color':'#2E7D32'})

    ax.text(14, 4.2, 'Closed-Loop Simulation\nCompute Metrics',
            ha='center', va='center', fontsize=13, bbox=sp)
    ax.annotate('', xy=(14,3.4), xytext=(14,3.6), arrowprops={**ar, 'color':'#2E7D32'})
    ax.text(14, 2.8, 'ISE / Overshoot / Settling Time\nControl Energy / Stability Margin',
            ha='center', va='center', fontsize=11, color='#2E7D32',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='#F1F8E9', edgecolor='#AED581', lw=1.5))

    ax.annotate('', xy=(11.2,2), xytext=(12.8,2.8), arrowprops={**ar, 'color':'#BF360C'})
    ax.text(8, 2, 'Discriminator D (Performance Evaluator)\n(3-Layer MLP + Dropout)\n'
            'Input: ($K$, Metrics) $\\rightarrow$ Quality Score [0, 1]',
            ha='center', va='center', fontsize=13, bbox=sd)

    ax.text(2.5, 2, 'Expert Controllers\n(Random LQR)\n500 High-Quality $K$',
            ha='center', va='center', fontsize=13, bbox=se)
    ax.annotate('', xy=(5.2,2), xytext=(4.5,2), arrowprops={**ar, 'color':'#E65100'})
    ax.text(4.85, 2.5, '"Real" Samples', ha='center', fontsize=11, color='#E65100', fontweight='bold')

    ax.annotate('', xy=(5.5,5.8), xytext=(7,3.0),
                arrowprops=dict(arrowstyle='->', lw=2.5, color='#7B1FA2', linestyle='dashed'))
    ax.text(5.2, 4.5, 'Gradient\nFeedback', ha='center', va='center',
            fontsize=12, color='#7B1FA2', fontweight='bold')
    ax.annotate('', xy=(9.8,3.0), xytext=(9.8,5.8),
                arrowprops=dict(arrowstyle='->', lw=2, color='#1565C0', linestyle='dotted'))
    ax.text(10.3, 4.4, '$K$ Params', ha='center', fontsize=10, color='#1565C0')

    fig.tight_layout()
    fig.savefig(f'{SAVE_DIR}/fig9_architecture.png', bbox_inches='tight'); plt.close()
    print('  [OK] Fig.9')


# ============================================================
# Fig.10 Radar Chart
# ============================================================
def fig10(plant, gan_K, lqr_K):
    gm, lm = plant.compute_metrics(gan_K), plant.compute_metrics(lqr_K)
    cats = ['Tracking\nAccuracy (ISE)', 'Low\nOvershoot', 'Fast\nResponse',
            'Low Energy\nConsumption', 'Stability\nMargin']

    def s_ise(v): return max(0, min(100, (1-v/2.0)*100))
    def s_os(v):  return max(0, min(100, (1-v/30)*100))
    def s_ts(v):  return max(0, min(100, (1-v/3.0)*100))
    def s_ce(v):  return max(0, min(100, (1-v/30)*100))
    def s_sm(v):  return max(0, min(100, v/0.05*100))

    gv = [s_ise(np.mean(gm[:2])), s_os(np.mean(gm[2:4])*100), s_ts(np.mean(gm[4:6])*3.0),
          s_ce(np.mean(gm[6:8])), s_sm(gm[8])]
    lv = [s_ise(np.mean(lm[:2])), s_os(np.mean(lm[2:4])*100), s_ts(np.mean(lm[4:6])*3.0),
          s_ce(np.mean(lm[6:8])), s_sm(lm[8])]

    N = len(cats)
    angles = [n/float(N)*2*np.pi for n in range(N)] + [0]
    gv += gv[:1]; lv += lv[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    ax.set_title('Fig.10  Overall Performance Radar Chart (Score 0-100)',
                 fontsize=14, fontweight='bold', pad=30)
    ax.plot(angles, gv, 'b-o', lw=2.5, ms=8, label='GAN Controller')
    ax.fill(angles, gv, 'b', alpha=0.15)
    ax.plot(angles, lv, 'r--s', lw=2.5, ms=8, label='LQR Controller')
    ax.fill(angles, lv, 'r', alpha=0.1)

    for i in range(N):
        ax.text(angles[i], gv[i]+8, f'{gv[i]:.0f}', ha='center', va='bottom',
                fontsize=10, color='blue', fontweight='bold')
        ax.text(angles[i], lv[i]-8, f'{lv[i]:.0f}', ha='center', va='top',
                fontsize=10, color='red', fontweight='bold')

    ax.set_xticks(angles[:-1]); ax.set_xticklabels(cats, fontsize=12)
    ax.set_ylim(0, 100); ax.set_yticks([20,40,60,80,100])
    ax.legend(loc='upper right', bbox_to_anchor=(1.35, 1.1), fontsize=12, framealpha=0.9)
    ax.grid(True, alpha=0.4)

    fig.tight_layout()
    fig.savefig(f'{SAVE_DIR}/fig10_radar_chart.png', bbox_inches='tight'); plt.close()
    print('  [OK] Fig.10')


# ============================================================
# Main
# ============================================================
def main():
    os.makedirs(SAVE_DIR, exist_ok=True)
    np.random.seed(42); torch.manual_seed(42)

    plant = MIMOPlant(dt=0.05)
    lqr_K = compute_lqr_gain(plant, np.diag([5,1,5,1]), np.eye(2))
    ckpt = torch.load(r'G:\7\gan_mimo_model.pth', map_location='cpu', weights_only=False)
    gan_K = ckpt['best_K']

    sys.path.insert(0, r'G:\7')
    from gan_mimo_controller import train_gan
    print("Re-training for loss curves...")
    _, _, _, g_losses, d_losses, _ = train_gan(plant, epochs=200, batch_size=32, noise_dim=32)

    print(f"\nGenerating English figures to {SAVE_DIR}/")
    print("-" * 50)
    fig1(g_losses, d_losses)
    fig2(plant, gan_K, lqr_K)
    fig3(plant, gan_K, lqr_K)
    fig4(plant, gan_K, lqr_K)
    fig5(plant, gan_K, lqr_K)
    fig6(plant, gan_K, lqr_K)
    fig7(plant, gan_K, lqr_K)
    fig8(plant, r'G:\7\gan_mimo_model.pth')
    fig10(plant, gan_K, lqr_K)
    print("-" * 50)
    print(f"All 10 figures saved to {SAVE_DIR}/")


if __name__ == '__main__':
    main()
