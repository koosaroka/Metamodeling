import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from scipy.integrate import solve_ivp
import joblib

plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

class DNN(nn.Module):
    def __init__(self, input_dim=6, output_dim=2004):
        super(DNN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256), nn.ReLU(),
            nn.Linear(256, 512), nn.ReLU(),
            nn.Linear(512, 1024), nn.ReLU(),
            nn.Linear(1024, output_dim)
        )
    def forward(self, x):
        return self.net(x)

dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
bl = DNN().to(dev); bl.load_state_dict(torch.load('results_double_pendulum/best_xy_scaled_baseline.pth',map_location=dev,weights_only=True)); bl.eval()
pr = DNN().to(dev); pr.load_state_dict(torch.load('results_double_pendulum/best_ftle_time_focal_no_rod.pth',map_location=dev,weights_only=True)); pr.eval()

scalers = joblib.load('results_double_pendulum/scalers_baseline.pkl')
xsc, ysc = scalers['x'], scalers['y']

def double_pendulum_ode(t, y, L1, L2, m1, m2, g):
    theta1, theta2, omega1, omega2 = y
    delta = theta2 - theta1
    c_delta = np.cos(delta)
    s_delta = np.sin(delta)
    den = m1 + m2 * s_delta**2
    domega1 = (m2*L1*omega1**2*s_delta*c_delta + m2*g*np.sin(theta2)*c_delta + m2*L2*omega2**2*s_delta - (m1+m2)*g*np.sin(theta1)) / (L1*den)
    domega2 = ((m1+m2)*(L1*omega1**2*s_delta - g*np.sin(theta2) + g*np.sin(theta1)*c_delta) + m2*L2*omega2**2*s_delta*c_delta) / (L2*den)
    return [omega1, omega2, domega1, domega2]

df_bl = pd.read_csv('results_double_pendulum/Test_errors_xy_baseline.csv')
df_pr = pd.read_csv('results_double_pendulum/Test_errors_xy_ftle_time_focal_no_rod.csv')
idx = 0
input_cols = ['L1','L2','m1','m2','omega1_0','omega2_0']
params = df_bl.iloc[idx][input_cols].values.astype(float)
L1, L2, m1, m2, w1, w2 = params

t_eval = np.linspace(0, 5, 501)
sol = solve_ivp(double_pendulum_ode, [0, 5], [1.6, 1.6, w1, w2], t_eval=t_eval, args=(L1,L2,m1,m2,9.81))
th1, th2 = sol.y[0], sol.y[1]
gt_x = L1*np.sin(th1) + L2*np.sin(th2)
gt_y = -L1*np.cos(th1) - L2*np.cos(th2)

xin = torch.tensor(params, dtype=torch.float32).unsqueeze(0).to(dev)
with torch.no_grad():
    out_b = bl(xin).cpu().numpy()[0].reshape(-1, 4)
    out_p = pr(xin).cpu().numpy()[0].reshape(-1, 4)

pred_bx = out_b[:,2]*xsc.scale_[2] + xsc.mean_[2]
pred_by = out_b[:,3]*xsc.scale_[3] + xsc.mean_[3]
pred_px = out_p[:,2]*xsc.scale_[2] + xsc.mean_[2]
pred_py = out_p[:,3]*xsc.scale_[3] + xsc.mean_[3]

plt.figure(figsize=(8,6))
plt.plot(gt_x, gt_y, '--', color='#7f7f7f', label='Ground Truth', linewidth=2)
plt.plot(pred_bx, pred_by, '-', color='#ff7f0e', label='Baseline', linewidth=2)
plt.plot(pred_px, pred_py, '-', color='#1f77b4', label='Proposed (No Rod)', linewidth=2)
plt.title(f'이중 진자 Case 0 (Base Err: {df_bl.loc[idx, "prediction_error"]:.3f} vs Prop Err: {df_pr.loc[idx, "prediction_error"]:.3f})', fontsize=14)
plt.xlabel('X 위치')
plt.ylabel('Y 위치')
plt.legend()
plt.tight_layout()
plt.savefig('results_double_pendulum/dp_case0_single.png')
