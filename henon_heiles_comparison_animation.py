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

# 2. 1D 직선 궤도 필터링
valid_shape_mask = (np.ptp(Y_hh[:, :, 0], axis=1) > 0.1) & (np.ptp(Y_hh[:, :, 1], axis=1) > 0.1)
valid_indices_all = np.where(valid_shape_mask)[0]

# 상위 30% (70th percentile), 상위 10% (90th percentile) 타겟 선정
target_err_30 = np.percentile(err_b[valid_indices_all], 70)
idx_30 = valid_indices_all[np.argmin(np.abs(err_b[valid_indices_all] - target_err_30))]

target_err_10 = np.percentile(err_b[valid_indices_all], 90)
idx_10 = valid_indices_all[np.argmin(np.abs(err_b[valid_indices_all] - target_err_10))]

# 3. 애니메이션 설정
plt.style.use('dark_background')
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 7))

# 좌우 설정 함수
def setup_ax(ax, title):
    ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel('X', fontsize=12)
    ax.set_ylabel('Y', fontsize=12)
    ax.grid(True, alpha=0.2)
    ax.set_xlim(-0.6, 0.6)
    ax.set_ylim(-0.6, 0.6)

setup_ax(ax1, f"상위 30% 오차 궤적 (난이도: 보통)\nBase Err: {err_b[idx_30]:.4f} | Prop: {err_p[idx_30]:.4f}")
setup_ax(ax2, f"상위 10% 오차 궤적 (난이도: 상)\nBase Err: {err_b[idx_10]:.4f} | Prop: {err_p[idx_10]:.4f}")

# 각 subplot별 (GT, Base, Prop) 라인과 공 객체 생성
colors = ['#ffffff', '#ff7f0e', '#1f77b4'] # GT(흰색), Base(주황), Prop(파랑)
labels = ['Ground Truth', 'Baseline', 'Proposed']
styles = ['-', '--', ':']
alphas = [0.5, 0.9, 0.9]

# ax1 (30%)
lines_ax1 = [ax1.plot([], [], c=colors[i], ls=styles[i], alpha=alphas[i], lw=2.5, label=labels[i])[0] for i in range(3)]
dots_ax1 = [ax1.plot([], [], 'o', c=colors[i], ms=8, markeredgecolor='black', markeredgewidth=1)[0] for i in range(3)]
ax1.legend(loc='upper left', fontsize=10)

# ax2 (10%)
lines_ax2 = [ax2.plot([], [], c=colors[i], ls=styles[i], alpha=alphas[i], lw=2.5, label=labels[i])[0] for i in range(3)]
dots_ax2 = [ax2.plot([], [], 'o', c=colors[i], ms=8, markeredgecolor='black', markeredgewidth=1)[0] for i in range(3)]
ax2.legend(loc='upper left', fontsize=10)

lines = lines_ax1 + lines_ax2
dots = dots_ax1 + dots_ax2

time_text = fig.text(0.5, 0.02, '', ha='center', color='#aaa', fontsize=14, fontweight='bold')
plt.tight_layout(rect=[0, 0.05, 1, 0.95])

trail_len = 100 # 꼬리 길이
skip = 2        # 배속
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
    
    # 30% (ax1) 데이터
    data_30 = [Y_hh[idx_30], P_hh_b[idx_30], P_hh_p[idx_30]]
    for i in range(3):
        lines_ax1[i].set_data(data_30[i][start:idx+1, 0], data_30[i][start:idx+1, 1])
        dots_ax1[i].set_data([data_30[i][idx, 0]], [data_30[i][idx, 1]])
        
    # 10% (ax2) 데이터
    data_10 = [Y_hh[idx_10], P_hh_b[idx_10], P_hh_p[idx_10]]
    for i in range(3):
        lines_ax2[i].set_data(data_10[i][start:idx+1, 0], data_10[i][start:idx+1, 1])
        dots_ax2[i].set_data([data_10[i][idx, 0]], [data_10[i][idx, 1]])
        
    t_now = idx * 0.01
    time_text.set_text(f'Time = {t_now:.2f} s / 5.00 s')
    
    return lines + dots + [time_text]

ani = animation.FuncAnimation(fig, animate, init_func=init, frames=total_frames, interval=20, blit=False)
plt.show()
