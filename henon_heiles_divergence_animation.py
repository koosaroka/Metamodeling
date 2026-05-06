import os, numpy as np, torch, joblib
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import torch.nn as nn
import warnings
warnings.filterwarnings('ignore')

dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class MetaModelHH(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(5, 256), nn.ReLU(), nn.Linear(256, 512), nn.ReLU(),
                                 nn.Linear(512, 1024), nn.ReLU(), nn.Linear(1024, 1002))
    def forward(self, x): return self.net(x)

WORK = r'c:\Users\user\Desktop\메타모델링\메타모델링 실습\CDE학회\좌표로 예측'
os.chdir(WORK)

# 1. 모델 및 데이터 로드
hh_base = MetaModelHH().to(dev); hh_base.load_state_dict(torch.load('results_henon_heiles/best_henon_baseline.pth', map_location=dev)); hh_base.eval()
hh_prop = MetaModelHH().to(dev); hh_prop.load_state_dict(torch.load('results_henon_heiles/best_henon_proposed.pth', map_location=dev)); hh_prop.eval()
sc_hh = joblib.load('results_henon_heiles/scalers_henon.pkl')

X_hh = np.load('data_henon_test/test_inputs.npy')
Y_hh = np.load('data_henon_test/test_xy.npy').reshape(-1, 501, 2)

with torch.no_grad():
    P_hh_b = sc_hh['y'].inverse_transform(hh_base(torch.tensor(sc_hh['x'].transform(X_hh), dtype=torch.float32).to(dev)).cpu().numpy()).reshape(-1, 501, 2)
    P_hh_p = sc_hh['y'].inverse_transform(hh_prop(torch.tensor(sc_hh['x'].transform(X_hh), dtype=torch.float32).to(dev)).cpu().numpy()).reshape(-1, 501, 2)

err_b = np.mean((Y_hh - P_hh_b)**2, axis=(1,2))
err_p = np.mean((Y_hh - P_hh_p)**2, axis=(1,2))

valid_shape_mask = (np.ptp(Y_hh[:, :, 0], axis=1) > 0.1) & (np.ptp(Y_hh[:, :, 1], axis=1) > 0.1)
valid_indices_all = np.where(valid_shape_mask)[0]

# 상위 5% (난이도: 극상), 가장 편차가 컸던 극한 발산 샘플 (Idx 587)
target_err_05 = np.percentile(err_b[valid_indices_all], 95)
idx_05 = valid_indices_all[np.argmin(np.abs(err_b[valid_indices_all] - target_err_05))]
idx_hero = 587 # 이전에 발산 방어용으로 찾은 최악의 오차 샘플

# 3. 애니메이션 설정
plt.style.use('dark_background')
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 7))

def setup_ax(ax, title):
    ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel('X', fontsize=12)
    ax.set_ylabel('Y', fontsize=12)
    ax.grid(True, alpha=0.2)
    ax.set_xlim(-0.6, 0.6)
    ax.set_ylim(-0.6, 0.6)

setup_ax(ax1, f"상위 5% 치명적 발산 (난이도: 극상)\nBase Err: {err_b[idx_05]:.4f} | Prop: {err_p[idx_05]:.4f}")
setup_ax(ax2, f"상위 1% 극한의 발산 (난이도: 지옥)\nBase Err: {err_b[idx_hero]:.4f} | Prop: {err_p[idx_hero]:.4f}")

colors = ['#ffffff', '#ff7f0e', '#1f77b4'] # GT, Base, Prop
labels = ['Ground Truth', 'Baseline', 'Proposed']
styles = ['-', '--', ':']
alphas = [0.5, 0.9, 0.9]

lines_ax1 = [ax1.plot([], [], c=colors[i], ls=styles[i], alpha=alphas[i], lw=2.5, label=labels[i])[0] for i in range(3)]
dots_ax1 = [ax1.plot([], [], 'o', c=colors[i], ms=8, markeredgecolor='black', markeredgewidth=1)[0] for i in range(3)]
ax1.legend(loc='upper left', fontsize=10)

lines_ax2 = [ax2.plot([], [], c=colors[i], ls=styles[i], alpha=alphas[i], lw=2.5, label=labels[i])[0] for i in range(3)]
dots_ax2 = [ax2.plot([], [], 'o', c=colors[i], ms=8, markeredgecolor='black', markeredgewidth=1)[0] for i in range(3)]
ax2.legend(loc='upper left', fontsize=10)

lines = lines_ax1 + lines_ax2
dots = dots_ax1 + dots_ax2

time_text = fig.text(0.5, 0.02, '', ha='center', color='#aaa', fontsize=14, fontweight='bold')
plt.tight_layout(rect=[0, 0.05, 1, 0.95])

trail_len = 100
skip = 2
total_frames = 501 // skip

def init():
    for l, d in zip(lines, dots):
        l.set_data([], [])
        d.set_data([], [])
    time_text.set_text('')
    return lines + dots + [time_text]

def animate(frame):
    idx = frame * skip
    start = max(0, idx - trail_len)
    
    data_05 = [Y_hh[idx_05], P_hh_b[idx_05], P_hh_p[idx_05]]
    for i in range(3):
        lines_ax1[i].set_data(data_05[i][start:idx+1, 0], data_05[i][start:idx+1, 1])
        dots_ax1[i].set_data([data_05[i][idx, 0]], [data_05[i][idx, 1]])
        
    data_hero = [Y_hh[idx_hero], P_hh_b[idx_hero], P_hh_p[idx_hero]]
    for i in range(3):
        lines_ax2[i].set_data(data_hero[i][start:idx+1, 0], data_hero[i][start:idx+1, 1])
        dots_ax2[i].set_data([data_hero[i][idx, 0]], [data_hero[i][idx, 1]])
        
    t_now = idx * 0.01
    time_text.set_text(f'Time = {t_now:.2f} s / 5.00 s')
    
    return lines + dots + [time_text]

ani = animation.FuncAnimation(fig, animate, init_func=init, frames=total_frames, interval=20, blit=False)
plt.show()
