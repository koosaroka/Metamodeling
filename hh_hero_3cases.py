"""
에농-헤일스 히어로 3케이스: XY 궤적 + Time vs X + Time vs Y
케이스: 14013, 171, 951
"""
import torch, numpy as np, joblib, os, matplotlib.pyplot as plt
import torch.nn as nn, pandas as pd

plt.rcParams['font.size'] = 11
plt.rcParams['figure.dpi'] = 150
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

WORK_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(WORK_DIR)
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class DNN_HH(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(5,256),nn.ReLU(),nn.Linear(256,512),nn.ReLU(),
                                 nn.Linear(512,1024),nn.ReLU(),nn.Linear(1024,1002))
    def forward(self, x): return self.net(x)

ti_hh = np.load('data_henon_test/test_inputs.npy')
to_hh = np.load('data_henon_test/test_xy.npy').reshape(-1, 501, 2)
t_hh = np.linspace(0, 50, 501)

sc_v2 = joblib.load('results_henon_heiles_v2/scalers_henon_v2.pkl')
sc_v3 = joblib.load('results_henon_heiles_v3/scalers_v3.pkl')
hh_bl = DNN_HH().to(dev); hh_bl.load_state_dict(torch.load('results_henon_heiles_v2/best_henon_baseline_v2.pth', map_location=dev, weights_only=True)); hh_bl.eval()
hh_pr = DNN_HH().to(dev); hh_pr.load_state_dict(torch.load('results_henon_heiles_v3/best_pr_v3.pth', map_location=dev, weights_only=True)); hh_pr.eval()

err_hh_bl = pd.read_csv('results_henon_heiles_v2/Test_errors_henon_baseline_v2.csv')['prediction_error'].values
err_hh_pr = pd.read_csv('results_henon_heiles_v3/Test_pr_v3.csv')['prediction_error'].values

# 3개 히어로 케이스
hero_indices = [14013, 171, 951]

fig, axes = plt.subplots(3, 3, figsize=(20, 16))
colors = {'gt':'#333333', 'bl':'#ff7f0e', 'pr':'#1f77b4'}

for row, idx in enumerate(hero_indices):
    gt = to_hh[idx]
    with torch.no_grad():
        p_bl = sc_v2['y'].inverse_transform(hh_bl(torch.tensor(sc_v2['x'].transform(ti_hh[idx:idx+1]),dtype=torch.float32).to(dev)).cpu().numpy()).reshape(501,2)
        p_pr = sc_v3['y'].inverse_transform(hh_pr(torch.tensor(sc_v3['x'].transform(ti_hh[idx:idx+1]),dtype=torch.float32).to(dev)).cpu().numpy()).reshape(501,2)

    improve_pct = (1-err_hh_pr[idx]/err_hh_bl[idx])*100

    # (row, 0) XY 궤적
    ax = axes[row, 0]
    ax.plot(gt[:,0], gt[:,1], '--', color=colors['gt'], lw=2.5, alpha=0.6, label='Ground Truth (정답)')
    ax.plot(p_bl[:,0], p_bl[:,1], color=colors['bl'], lw=1.8, alpha=0.8, label='Baseline (발산 이탈)')
    ax.plot(p_pr[:,0], p_pr[:,1], color=colors['pr'], lw=1.8, alpha=0.8, label='Proposed (궤도 유지)')
    ax.set_xlabel('X (q1)'); ax.set_ylabel('Y (q2)')
    ax.set_title(f"Case #{idx} - XY 궤적\n(BL Err: {err_hh_bl[idx]:.4f} → PR Err: {err_hh_pr[idx]:.4f}, 개선: {improve_pct:.0f}%)", fontsize=12, fontweight='bold')
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3); ax.set_aspect('equal')

    # (row, 1) Time vs X
    ax = axes[row, 1]
    ax.plot(t_hh, gt[:,0], '--', color=colors['gt'], lw=2.5, alpha=0.6, label='Ground Truth')
    ax.plot(t_hh, p_bl[:,0], color=colors['bl'], lw=1.8, alpha=0.8, label='Baseline')
    ax.plot(t_hh, p_pr[:,0], color=colors['pr'], lw=1.8, alpha=0.8, label='Proposed')
    ax.set_xlabel('Time (s)'); ax.set_ylabel('X (q1)')
    ax.set_title(f"Case #{idx} - Time vs X", fontsize=12, fontweight='bold')
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3)

    # (row, 2) Time vs Y
    ax = axes[row, 2]
    ax.plot(t_hh, gt[:,1], '--', color=colors['gt'], lw=2.5, alpha=0.6, label='Ground Truth')
    ax.plot(t_hh, p_bl[:,1], color=colors['bl'], lw=1.8, alpha=0.8, label='Baseline')
    ax.plot(t_hh, p_pr[:,1], color=colors['pr'], lw=1.8, alpha=0.8, label='Proposed')
    ax.set_xlabel('Time (s)'); ax.set_ylabel('Y (q2)')
    ax.set_title(f"Case #{idx} - Time vs Y", fontsize=12, fontweight='bold')
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('results_henon_heiles_v3/hh_hero_3cases.png', dpi=200, bbox_inches='tight')
plt.close()
print("-> results_henon_heiles_v3/hh_hero_3cases.png 저장 완료")
