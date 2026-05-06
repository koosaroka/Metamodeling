"""
henon_animation_full.py
에농-헤일스 5개 항목 종합 비교 애니메이션 렌더링 (GT vs V2 BL/PR vs V3 BL/PR)
"""
import os, numpy as np, torch, joblib
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import pandas as pd
import torch.nn as nn
import warnings
warnings.filterwarnings('ignore')

dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class DNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(5, 256), nn.ReLU(), nn.Linear(256, 512), nn.ReLU(),
                                 nn.Linear(512, 1024), nn.ReLU(), nn.Linear(1024, 1002))
    def forward(self, x): return self.net(x)

WORK_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(WORK_DIR)

ti = np.load("data_henon_test/test_inputs.npy")
to = np.load("data_henon_test/test_xy.npy").reshape(-1, 501, 2)

model_configs = [
    ("V2_BL", "best_henon_baseline_v2.pth", "results_henon_heiles_v2"),
    ("V2_PR", "best_henon_proposed_v2.pth", "results_henon_heiles_v2"),
    ("V3_BL", "best_bl_v3.pth", "results_henon_heiles_v3"),
    ("V3_PR", "best_pr_v3.pth", "results_henon_heiles_v3"),
]

models = {}
for name, pth, ddir in model_configs:
    m = DNN().to(dev)
    m.load_state_dict(torch.load(os.path.join(ddir, pth), map_location=dev, weights_only=True))
    m.eval()
    models[name] = m

sc_v2 = joblib.load("results_henon_heiles_v2/scalers_henon_v2.pkl")
sc_v3 = joblib.load("results_henon_heiles_v3/scalers_v3.pkl")

err_df = pd.read_csv("results_henon_heiles_v2/Test_errors_henon_baseline_v2.csv")
errors_v2_bl = err_df['prediction_error'].values

valid_mask = (np.ptp(to[:, :, 0], axis=1) > 0.1) & (np.ptp(to[:, :, 1], axis=1) > 0.1)
valid_idx = np.where(valid_mask)[0]

easy_idx = valid_idx[np.argmin(np.abs(errors_v2_bl[valid_idx] - np.percentile(errors_v2_bl[valid_idx], 30)))]
hard_idx = valid_idx[np.argmin(np.abs(errors_v2_bl[valid_idx] - np.percentile(errors_v2_bl[valid_idx], 95)))]

preds = {}
with torch.no_grad():
    for idx_name, t_idx in [("easy", easy_idx), ("hard", hard_idx)]:
        preds[idx_name] = {"GT": to[t_idx]}
        for k in ["V2_BL", "V2_PR"]:
            preds[idx_name][k] = sc_v2['y'].inverse_transform(models[k](torch.tensor(sc_v2['x'].transform(ti[t_idx:t_idx+1]), dtype=torch.float32).to(dev)).cpu().numpy()).reshape(501, 2)
        for k in ["V3_BL", "V3_PR"]:
            preds[idx_name][k] = sc_v3['y'].inverse_transform(models[k](torch.tensor(sc_v3['x'].transform(ti[t_idx:t_idx+1]), dtype=torch.float32).to(dev)).cpu().numpy()).reshape(501, 2)

plt.style.use('dark_background')
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

def setup_ax(ax, title):
    ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel('q1', fontsize=12)
    ax.set_ylabel('q2', fontsize=12)
    ax.grid(True, alpha=0.2)
    ax.set_xlim(-0.6, 0.6)
    ax.set_ylim(-0.6, 0.6)
    ax.set_aspect('equal')

setup_ax(ax1, f"Easy Case (Top 30% Error)")
setup_ax(ax2, f"Hard Case (Top 95% Error)")

keys = ["GT", "V2_BL", "V2_PR", "V3_BL", "V3_PR"]
colors = ['#ffffff', '#ff7f0e', '#ffbb78', '#1f77b4', '#aec7e8']
labels = ['Ground Truth', 'V2 Baseline', 'V2 Proposed', 'V3 Baseline', 'V3 Proposed']
styles = ['-', '--', ':', '--', '-']
alphas = [0.4, 0.8, 0.8, 0.8, 1.0]
lws = [3, 2, 2, 2, 2.5]

lines_ax1 = [ax1.plot([], [], c=colors[i], ls=styles[i], alpha=alphas[i], lw=lws[i], label=labels[i])[0] for i in range(5)]
dots_ax1 = [ax1.plot([], [], 'o', c=colors[i], ms=8, markeredgecolor='black', markeredgewidth=1)[0] for i in range(5)]
ax1.legend(loc='upper left', fontsize=9)

lines_ax2 = [ax2.plot([], [], c=colors[i], ls=styles[i], alpha=alphas[i], lw=lws[i], label=labels[i])[0] for i in range(5)]
dots_ax2 = [ax2.plot([], [], 'o', c=colors[i], ms=8, markeredgecolor='black', markeredgewidth=1)[0] for i in range(5)]
ax2.legend(loc='upper left', fontsize=9)

time_text = fig.text(0.5, 0.02, '', ha='center', color='#aaa', fontsize=14, fontweight='bold')
plt.tight_layout(rect=[0, 0.05, 1, 0.95])

trail_len = 100
skip = 2
total_frames = 501 // skip

def init():
    for l, d in zip(lines_ax1 + lines_ax2, dots_ax1 + dots_ax2):
        l.set_data([], [])
        d.set_data([], [])
    time_text.set_text('')
    return lines_ax1 + dots_ax1 + lines_ax2 + dots_ax2 + [time_text]

def animate(frame):
    idx = frame * skip
    start = max(0, idx - trail_len)
    
    for i, k in enumerate(keys):
        # ax1 (Easy)
        data_easy = preds["easy"][k]
        lines_ax1[i].set_data(data_easy[start:idx+1, 0], data_easy[start:idx+1, 1])
        dots_ax1[i].set_data([data_easy[idx, 0]], [data_easy[idx, 1]])
        
        # ax2 (Hard)
        data_hard = preds["hard"][k]
        lines_ax2[i].set_data(data_hard[start:idx+1, 0], data_hard[start:idx+1, 1])
        dots_ax2[i].set_data([data_hard[idx, 0]], [data_hard[idx, 1]])
        
    t_now = idx * 0.1
    time_text.set_text(f'Time = {t_now:.1f} s / 50.0 s')
    
    return lines_ax1 + dots_ax1 + lines_ax2 + dots_ax2 + [time_text]

ani = animation.FuncAnimation(fig, animate, init_func=init, frames=total_frames, interval=30, blit=False)

print("애니메이션 렌더링 시작...")
os.makedirs('results_henon_heiles_v3', exist_ok=True)
ani.save('results_henon_heiles_v3/henon_animation_full.gif', writer='pillow', fps=15)
print("-> results_henon_heiles_v3/henon_animation_full.gif 저장 완료")
