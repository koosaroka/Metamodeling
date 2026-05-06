"""idx=374 케이스를 줄 제약 없는 모델로 XY 궤적 그리기"""
import os
import matplotlib
matplotlib.use('Agg')
import torch, numpy as np, joblib, matplotlib.pyplot as plt
import torch.nn as nn, pandas as pd
from scipy.integrate import solve_ivp

plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

WORK_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(WORK_DIR)

# --- 모델 정의 (체크포인트 구조: 6→256→512→1024→2004) ---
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

# --- ODE ---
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
    x1 =  L1*np.sin(th1);  y1 = -L1*np.cos(th1)
    x2 = x1 + L2*np.sin(th2); y2 = y1 - L2*np.cos(th2)
    return np.stack([x1, y1, x2, y2], axis=-1)

def predict(model, params, xsc, ysc, dev):
    x = xsc.transform(np.array(params).reshape(1, -1))
    with torch.no_grad():
        pred_s = model(torch.tensor(x, dtype=torch.float32).to(dev))
    pred = ysc.inverse_transform(pred_s.cpu().numpy())
    return pred.reshape(501, 4)

# --- 모델 로드 ---
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
scalers = joblib.load("results_double_pendulum/scalers_baseline.pkl")
xsc, ysc = scalers['x'], scalers['y']

baseline = DNN().to(dev)
baseline.load_state_dict(torch.load("results_double_pendulum/best_xy_scaled_baseline.pth", map_location=dev, weights_only=True))
baseline.eval()

proposed = DNN().to(dev)
proposed.load_state_dict(torch.load("results_double_pendulum/best_ftle_time_focal_no_rod.pth", map_location=dev, weights_only=True))
proposed.eval()

# --- 에러 파일 ---
df_bl = pd.read_csv("results_double_pendulum/Test_errors_xy_baseline.csv")
df_pr = pd.read_csv("results_double_pendulum/Test_errors_xy_ftle_time_focal_no_rod.csv")

# --- idx=374 케이스 ---
idx = 381
input_cols = ['L1', 'L2', 'm1', 'm2', 'omega1_0', 'omega2_0']
params = df_bl.iloc[idx][input_cols].values.astype(float)
L1, L2, m1, m2, w1, w2 = params

err_b = df_bl.loc[idx, 'prediction_error']
err_p = df_pr.loc[idx, 'prediction_error']
print(f"idx={idx}: Base Err={err_b:.4f}, Prop Err(no_rod)={err_p:.4f}")

gt = simulate(L1, L2, m1, m2, w1, w2)
pred_b = predict(baseline, params, xsc, ysc, dev)
pred_p = predict(proposed, params, xsc, ysc, dev)

# --- 그리기 ---
fig, ax = plt.subplots(figsize=(8, 6))
ax.plot(gt[:, 2], gt[:, 3], '--', color='#7f7f7f', linewidth=2, label='Ground Truth (정답)')
ax.plot(pred_b[:, 2], pred_b[:, 3], '-', color='#ff7f0e', linewidth=1.8, alpha=0.8, label='Baseline (발산 이탈)')
ax.plot(pred_p[:, 2], pred_p[:, 3], '-', color='#1f77b4', linewidth=1.8, alpha=0.8, label='Proposed (궤도 유지)')
ax.set_xlabel('X 위치')
ax.set_ylabel('Y 위치')
ax.set_title(f'이중 진자 궤적 발산 지연 방어\n(Base Err: {err_b:.3f} vs Prop: {err_p:.3f})', fontsize=14)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('dp_381_hero.png', dpi=300, bbox_inches='tight')
print(f"Saved dp_381_hero.png")
