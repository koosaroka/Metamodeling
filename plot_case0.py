import os
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from scipy.integrate import solve_ivp
import matplotlib.font_manager as fm

# 한글 폰트 설정
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class DNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(6, 256), nn.ReLU(),
            nn.Linear(256, 512), nn.ReLU(),
            nn.Linear(512, 1024), nn.ReLU(),
            nn.Linear(1024, 2004)
        )
    def forward(self, x):
        return self.net(x)

g = 9.81; th1_0, th2_0 = 1.6, 1.6
t_eval = np.arange(0.0, 5.01, 0.01)

def dp_ode(t, y, L1, L2, m1, m2, g):
    th1, th2, w1, w2 = y
    d=th1-th2; sd,cd=np.sin(d),np.cos(d); den=m1+m2*sd**2
    dw1=(m2*g*np.sin(th2)*cd-m2*sd*(L1*w1**2*cd+L2*w2**2)-(m1+m2)*g*np.sin(th1))/(L1*den)
    dw2=((m1+m2)*(L1*w1**2*sd-g*np.sin(th2)+g*np.sin(th1)*cd)+m2*L2*w2**2*sd*cd)/(L2*den)
    return [w1,w2,dw1,dw2]

def simulate(L1,L2,m1,m2,w1,w2):
    sol=solve_ivp(dp_ode,[0,5],[th1_0,th2_0,w1,w2],t_eval=t_eval,args=(L1,L2,m1,m2,g))
    th1,th2=sol.y[0],sol.y[1]
    x1=L1*np.sin(th1);y1=-L1*np.cos(th1)
    x2=x1+L2*np.sin(th2);y2=y1-L2*np.cos(th2)
    return np.stack([x1,y1,x2,y2],axis=-1)

def predict(model, params, xsc, ysc):
    x = xsc.transform(np.array(params).reshape(1, -1))
    with torch.no_grad():
        pred_s = model(torch.tensor(x, dtype=torch.float32).to(dev))
    pred = ysc.inverse_transform(pred_s.cpu().numpy())
    return pred.reshape(501, 4)

scalers = joblib.load("results_double_pendulum/scalers_baseline.pkl")
xsc, ysc = scalers['x'], scalers['y']

# 4. 비교할 히어로 케이스 (사용자가 지정한 인덱스 포함)
# idx=0이 사용자가 업로드했던 스파이더 플롯 궤적과 정확히 일치함.
hero_indices = [0, 1, 2]

# 5. 모델 로드 (줄 제약 없는 FTLE + focal loss 모델)
print("Loading models...")
bl = DNN().to(dev); bl.load_state_dict(torch.load("results_double_pendulum/best_xy_scaled_baseline.pth",map_location=dev,weights_only=True)); bl.eval()
pr = DNN().to(dev); pr.load_state_dict(torch.load("results_double_pendulum/best_ftle_time_focal_no_rod.pth",map_location=dev,weights_only=True)); pr.eval()

df_bl = pd.read_csv("results_double_pendulum/Test_errors_xy_baseline.csv")
df_pr = pd.read_csv("results_double_pendulum/Test_errors_xy_ftle_time_focal_no_rod.csv")
err_bl = df_bl['prediction_error'].values
err_pr = df_pr['prediction_error'].values

idx = 0
input_cols = ['L1','L2','m1','m2','omega1_0','omega2_0']
params = df_bl.iloc[idx][input_cols].values.astype(float)
L1, L2, m1, m2, w1, w2 = params
t_eval = np.linspace(0, 5, 501)
sol = solve_ivp(double_pendulum_ode, [0, 5], [1.6, 1.6, w1, w2], t_eval=t_eval, args=(L1, L2, m1, m2, 9.81))
th1, th2 = sol.y[0], sol.y[1]
gt_x1 = L1*np.sin(th1); gt_y1 = -L1*np.cos(th1)
gt_x = gt_x1 + L2*np.sin(th2); gt_y = gt_y1 - L2*np.cos(th2)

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
plt.title(f'Case 0 (Base Err: {err_bl[idx]:.3f} vs Prop: {err_pr[idx]:.3f})', fontsize=14)
plt.xlabel('X 위치')
plt.ylabel('Y 위치')
plt.legend()
plt.tight_layout()
plt.savefig('results_double_pendulum/dp_case0_single.png')
print("Saved dp_case0_single.png")
