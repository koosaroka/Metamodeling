"""이중진자 히어로 케이스 시간축 궤적 비교 (Time vs X, Time vs Y)"""
import os
import matplotlib
matplotlib.use('Agg')
import torch, numpy as np, joblib, matplotlib.pyplot as plt
import torch.nn as nn, pandas as pd
from scipy.integrate import solve_ivp

plt.rcParams['font.size'] = 11
plt.rcParams['figure.dpi'] = 150
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

WORK_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(WORK_DIR)

class DNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(6, 256), nn.ReLU(),
            nn.Linear(256, 512), nn.ReLU(),
            nn.Linear(512, 1024), nn.ReLU(),
            nn.Linear(1024, 2004)
        )
    def forward(self, x): return self.net(x)

g = 9.81
theta1_0_fixed, theta2_0_fixed = 1.6, 1.6
t_start, t_end, dt = 0.0, 5.0, 0.01
t_eval = np.arange(t_start, t_end + dt, dt)

def double_pendulum_ode(t, y, L1, L2, m1, m2, g):
    theta1, theta2, omega1, omega2 = y
    delta = theta1 - theta2
    s_delta, c_delta = np.sin(delta), np.cos(delta)
    den = (m1 + m2 * s_delta**2)
    domega1 = (m2*g*np.sin(theta2)*c_delta - m2*s_delta*(L1*omega1**2*c_delta + L2*omega2**2)
               - (m1+m2)*g*np.sin(theta1)) / (L1*den)
    domega2 = ((m1+m2)*(L1*omega1**2*s_delta - g*np.sin(theta2) + g*np.sin(theta1)*c_delta)
               + m2*L2*omega2**2*s_delta*c_delta) / (L2*den)
    return [omega1, omega2, domega1, domega2]

def simulate(L1, L2, m1, m2, w1, w2):
    y0 = [theta1_0_fixed, theta2_0_fixed, w1, w2]
    sol = solve_ivp(double_pendulum_ode, [t_start, t_end], y0,
                    t_eval=t_eval, args=(L1, L2, m1, m2, g))
    th1, th2 = sol.y[0], sol.y[1]
    x1 =  L1*np.sin(th1); y1 = -L1*np.cos(th1)
    x2 = x1 + L2*np.sin(th2); y2 = y1 - L2*np.cos(th2)
    return np.stack([x1, y1, x2, y2], axis=-1)

def predict(model, params, xsc, ysc, dev):
    x = xsc.transform(np.array(params).reshape(1, -1))
    with torch.no_grad():
        pred_s = model(torch.tensor(x, dtype=torch.float32).to(dev))
    pred = ysc.inverse_transform(pred_s.cpu().numpy())
    return pred.reshape(501, 4)

dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
scalers = joblib.load("results_double_pendulum/scalers_baseline.pkl")
xsc, ysc = scalers['x'], scalers['y']

baseline = DNN().to(dev)
baseline.load_state_dict(torch.load("results_double_pendulum/best_xy_scaled_baseline.pth", map_location=dev, weights_only=True))
baseline.eval()

proposed = DNN().to(dev)
proposed.load_state_dict(torch.load("results_double_pendulum/best_ftle_time_focal_no_rod.pth", map_location=dev, weights_only=True))
proposed.eval()

# 히어로 케이스 찾기: Baseline 발산 + Proposed 방어
df_base = pd.read_csv("results_double_pendulum/Test_errors_xy_baseline.csv")
df_prop = pd.read_csv("results_double_pendulum/Test_errors_xy_ftle_time_focal_no_rod.csv")
err_base = df_base['prediction_error'].values
err_prop = df_prop['prediction_error'].values
input_cols = ['L1', 'L2', 'm1', 'm2', 'omega1_0', 'omega2_0']

hard_mask = (err_base > 0.5) & (err_prop < err_base)
hard_idx = np.where(hard_mask)[0]
diff = err_base[hard_idx] - err_prop[hard_idx]
hero_pick = hard_idx[np.argmax(diff)]

params = df_base.iloc[hero_pick][input_cols].values.astype(float)
L1, L2, m1, m2, w1, w2 = params
print(f"이중진자 히어로 케이스: idx={hero_pick}")
print(f"  BL Err: {err_base[hero_pick]:.6f}, PR Err: {err_prop[hero_pick]:.6f}")

gt = simulate(L1, L2, m1, m2, w1, w2)
pred_b = predict(baseline, params, xsc, ysc, dev)
pred_p = predict(proposed, params, xsc, ysc, dev)
time = t_eval[:501]

# 2번째 진자 끝점(x2, y2)의 시간축 비교
fig, axes = plt.subplots(1, 2, figsize=(16, 5))

for col, (coord_name, coord_idx) in enumerate([('X2 (2번째 진자 끝점)', 2), ('Y2 (2번째 진자 끝점)', 3)]):
    ax = axes[col]
    ax.plot(time, gt[:, coord_idx], 'k--', linewidth=2.5, alpha=0.6, label='Ground Truth (정답)')
    ax.plot(time, pred_b[:, coord_idx], color='#ff7f0e', linewidth=1.8, alpha=0.8, label='Baseline (발산 이탈)')
    ax.plot(time, pred_p[:, coord_idx], color='#1f77b4', linewidth=1.8, alpha=0.8, label='Proposed (궤도 유지)')
    
    ax.set_xlabel('Time (s)', fontsize=11)
    ax.set_ylabel(coord_name, fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)
    
    if col == 0:
        ax.set_title(f"이중진자 히어로 케이스 - Time vs {coord_name}\n(BL Err: {err_base[hero_pick]:.4f} → PR Err: {err_prop[hero_pick]:.4f}, 개선: {(1-err_prop[hero_pick]/err_base[hero_pick])*100:.0f}%)", fontsize=12, fontweight='bold')
    else:
        ax.set_title(f"이중진자 히어로 케이스 - Time vs {coord_name}", fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig('results_double_pendulum/dp_hero_timeseries.png', dpi=200, bbox_inches='tight')
plt.close()
print("-> results_double_pendulum/dp_hero_timeseries.png 저장 완료")
