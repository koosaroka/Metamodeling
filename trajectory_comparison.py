"""
궤적 비교 시각화 스크립트
- Baseline vs Proposed 모델의 궤적을 시각적으로 비교
- 쉬운 케이스 (둘 다 잘 맞는 것) + 어려운 케이스 (Baseline 발산, Proposed 방어)
Usage: python trajectory_comparison.py
"""
import torch, numpy as np, joblib, os, matplotlib.pyplot as plt
import torch.nn as nn
from scipy.integrate import solve_ivp

plt.rcParams['font.size'] = 11
plt.rcParams['figure.dpi'] = 150

WORK_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(WORK_DIR)

# ─── 1. 모델 정의 ───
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

# ─── 2. ODE & 좌표 변환 ───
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

# ─── 3. 모델 로딩 ───
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
scalers = joblib.load("scalers_baseline.pkl")
xsc, ysc = scalers['x'], scalers['y']

baseline = DNN().to(dev)
baseline.load_state_dict(torch.load("best_xy_scaled_baseline.pth", map_location=dev, weights_only=True))
baseline.eval()

proposed = DNN().to(dev)
proposed.load_state_dict(torch.load("best_weighted_ftle_phys_v4_focal.pth", map_location=dev, weights_only=True))
proposed.eval()

print("Models loaded.")

# ─── 4. 테스트 케이스 후보 탐색 ───
# 기존 테스트 에러 파일에서 쉬운/어려운 케이스 식별
import pandas as pd
df_base = pd.read_csv("Test_errors_xy_baseline.csv")
df_prop = pd.read_csv("Test_errors_with_FTLE.csv")  # ftle_phys_v4_focal과 동일 에러

err_base = df_base['prediction_error'].values
err_prop = df_prop['prediction_error'].values

# 쉬운 케이스: 둘 다 오차 < 0.005 인 것 중 하나
easy_mask = (err_base < 0.005) & (err_prop < 0.005)
easy_idx = np.where(easy_mask)[0]
easy_pick = easy_idx[len(easy_idx)//2]  # 중간 하나 선택

# 어려운 케이스: Baseline은 > 0.5 이고, Proposed는 < Baseline인 것
hard_mask = (err_base > 0.5) & (err_prop < err_base)
hard_idx = np.where(hard_mask)[0]
if len(hard_idx) > 0:
    # 가장 Baseline-Proposed 차이가 큰 것
    diff = err_base[hard_idx] - err_prop[hard_idx]
    hard_pick = hard_idx[np.argmax(diff)]
else:
    # fallback: Baseline 최악
    hard_pick = np.argmax(err_base)

# 입력 파라미터 복원 (테스트 데이터에서)
input_cols = ['L1', 'L2', 'm1', 'm2', 'omega1_0', 'omega2_0']
for case_name, pick_idx in [("easy", easy_pick), ("hard", hard_pick)]:
    params = df_base.iloc[pick_idx][input_cols].values.astype(float)
    print(f"\n[{case_name.upper()} case] idx={pick_idx}")
    print(f"  Params: L1={params[0]:.2f}, L2={params[1]:.2f}, m1={params[2]:.2f}, m2={params[3]:.2f}, w1={params[4]:.3f}, w2={params[5]:.3f}")
    print(f"  Baseline error: {err_base[pick_idx]:.6f}")
    print(f"  Proposed error: {err_prop[pick_idx]:.6f}")

# ─── 5. 궤적 시각화 ───
fig, axes = plt.subplots(2, 3, figsize=(18, 11))

for row, (case_name, pick_idx) in enumerate([("Easy Case", easy_pick), ("Hard Case", hard_pick)]):
    params = df_base.iloc[pick_idx][input_cols].values.astype(float)
    L1, L2, m1, m2, w1, w2 = params
    
    gt = simulate(L1, L2, m1, m2, w1, w2)           # (501, 4) ground truth
    pred_b = predict(baseline, params, xsc, ysc, dev) # baseline prediction
    pred_p = predict(proposed, params, xsc, ysc, dev)  # proposed prediction
    
    time = t_eval[:501]
    
    # (a) XY 궤적 (2번째 진자 팁)
    ax = axes[row, 0]
    ax.plot(gt[:, 2], gt[:, 3], 'k-', linewidth=1.5, label='Reference', alpha=0.8)
    ax.plot(pred_b[:, 2], pred_b[:, 3], 'b--', linewidth=1.2, label='Baseline', alpha=0.7)
    ax.plot(pred_p[:, 2], pred_p[:, 3], 'r-.', linewidth=1.2, label='Proposed', alpha=0.7)
    ax.set_xlabel("x2 (m)")
    ax.set_ylabel("y2 (m)")
    ax.set_title(f"{case_name} - Trajectory (Pendulum 2 tip)", fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')
    
    # (b) x2 시계열
    ax = axes[row, 1]
    ax.plot(time, gt[:, 2], 'k-', linewidth=1.5, label='Reference', alpha=0.8)
    ax.plot(time, pred_b[:, 2], 'b--', linewidth=1.2, label='Baseline', alpha=0.7)
    ax.plot(time, pred_p[:, 2], 'r-.', linewidth=1.2, label='Proposed', alpha=0.7)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("x2 (m)")
    ax.set_title(f"{case_name} - x2 coordinate", fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.axvline(x=3.0, color='gray', linestyle=':', alpha=0.4)
    ax.text(3.05, ax.get_ylim()[1]*0.9, 't=3s', color='gray', fontsize=9)
    
    # (c) 순간 오차
    ax = axes[row, 2]
    err_b = np.sqrt(((pred_b - gt)**2).mean(axis=1))
    err_p = np.sqrt(((pred_p - gt)**2).mean(axis=1))
    ax.plot(time, err_b, 'b-', linewidth=1.2, label='Baseline', alpha=0.8)
    ax.plot(time, err_p, 'r-', linewidth=1.2, label='Proposed', alpha=0.8)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Instantaneous RMSE (m)")
    ax.set_title(f"{case_name} - Error over time", fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.axvline(x=3.0, color='gray', linestyle=':', alpha=0.4)
    
    # 서브타이틀
    subtitle = (f"L1={L1:.1f}, L2={L2:.1f}, m1={m1:.1f}, m2={m2:.1f}, "
                f"ω1={w1:.3f}, ω2={w2:.3f} | "
                f"Base err={err_base[pick_idx]:.4f}, Prop err={err_prop[pick_idx]:.4f}")
    axes[row, 0].text(-0.1, -0.15, subtitle, transform=axes[row, 0].transAxes,
                      fontsize=9, color='gray', ha='left')

plt.suptitle("Trajectory Comparison: Baseline vs Proposed Model", 
             fontsize=15, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig("trajectory_comparison.png", dpi=200, bbox_inches='tight')
print("\n-> trajectory_comparison.png 저장 완료")
plt.close()
print("Done!")
