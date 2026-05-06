import os
import matplotlib
matplotlib.use('Agg')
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
hero_indices = [381, 26, 41]

# 5. 모델 로드 (줄 제약 없는 FTLE + focal loss 모델)
print("Loading models...")
bl = DNN().to(dev); bl.load_state_dict(torch.load("results_double_pendulum/best_xy_scaled_baseline.pth",map_location=dev,weights_only=True)); bl.eval()
pr = DNN().to(dev); pr.load_state_dict(torch.load("results_double_pendulum/best_ftle_time_focal_no_rod.pth",map_location=dev,weights_only=True)); pr.eval()

df_bl = pd.read_csv("results_double_pendulum/Test_errors_xy_baseline.csv")
df_pr = pd.read_csv("results_double_pendulum/Test_errors_xy_ftle_time_focal_no_rod.csv")
err_bl = df_bl['prediction_error'].values
err_pr = df_pr['prediction_error'].values
input_cols = ['L1','L2','m1','m2','omega1_0','omega2_0']

# 3개 히어로 케이스 (spider plot case + 2 others)

fig, axes = plt.subplots(3, 3, figsize=(20, 16))
colors = {'gt':'#7f7f7f', 'bl':'#ff7f0e', 'pr':'#1f77b4'}

for row, idx in enumerate(hero_indices):
    params = df_bl.iloc[idx][input_cols].values.astype(float)
    L1, L2, m1, m2, w1, w2 = params
    
    gt = simulate(L1, L2, m1, m2, w1, w2)
    p_bl = predict(bl, params, xsc, ysc)
    p_pr = predict(pr, params, xsc, ysc)
    
    improve_pct = (1-err_pr[idx]/err_bl[idx])*100
    
    # (row, 0) XY 궤적
    ax = axes[row, 0]
    ax.plot(gt[:,2], gt[:,3], '--', color=colors['gt'], lw=2.5, alpha=0.8, label='Ground Truth (정답)')
    ax.plot(p_bl[:,2], p_bl[:,3], color=colors['bl'], lw=1.8, alpha=0.8, label='Baseline (발산 이탈)')
    ax.plot(p_pr[:,2], p_pr[:,3], color=colors['pr'], lw=1.8, alpha=0.8, label='Proposed (궤도 유지)')
    ax.set_xlabel('X2 (m)')
    ax.set_ylabel('Y2 (m)')
    ax.set_title(f"Case #{idx} - XY 궤적\n(BL Err: {err_bl[idx]:.4f} → PR Err: {err_pr[idx]:.4f}, 개선: {improve_pct:.0f}%)", fontsize=12, fontweight='bold')
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3); ax.set_aspect('equal')
    
    # (row, 1) Time vs X
    ax = axes[row, 1]
    ax.plot(t_eval, gt[:,2], '--', color=colors['gt'], lw=2.5, alpha=0.8, label='Ground Truth')
    ax.plot(t_eval, p_bl[:,2], color=colors['bl'], lw=1.8, alpha=0.8, label='Baseline')
    ax.plot(t_eval, p_pr[:,2], color=colors['pr'], lw=1.8, alpha=0.8, label='Proposed')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('X2 (m)')
    ax.set_title(f"Case #{idx} - Time vs X", fontsize=12, fontweight='bold')
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
    
    # (row, 2) Time vs Y
    ax = axes[row, 2]
    ax.plot(t_eval, gt[:,3], '--', color=colors['gt'], lw=2.5, alpha=0.8, label='Ground Truth')
    ax.plot(t_eval, p_bl[:,3], color=colors['bl'], lw=1.8, alpha=0.8, label='Baseline')
    ax.plot(t_eval, p_pr[:,3], color=colors['pr'], lw=1.8, alpha=0.8, label='Proposed')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Y2 (m)')
    ax.set_title(f"Case #{idx} - Time vs Y", fontsize=12, fontweight='bold')
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('results_double_pendulum/dp_hero_3cases.png', dpi=300, bbox_inches='tight')
print("Saved dp_hero_3cases.png")
