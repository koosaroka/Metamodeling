"""히어로 케이스 시간축 궤적 비교 (Time vs X, Time vs Y)"""
import numpy as np, pandas as pd, torch, torch.nn as nn, joblib
import matplotlib.pyplot as plt

dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class DNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(5,256),nn.ReLU(),nn.Linear(256,512),nn.ReLU(),
                                 nn.Linear(512,1024),nn.ReLU(),nn.Linear(1024,1002))
    def forward(self, x): return self.net(x)

ti = np.load('data_henon_test/test_inputs.npy')
to = np.load('data_henon_test/test_xy.npy').reshape(-1, 501, 2)
t_eval = np.linspace(0, 50, 501)

sc_v2 = joblib.load('results_henon_heiles_v2/scalers_henon_v2.pkl')
sc_v3 = joblib.load('results_henon_heiles_v3/scalers_v3.pkl')

m_v2bl = DNN().to(dev); m_v2bl.load_state_dict(torch.load('results_henon_heiles_v2/best_henon_baseline_v2.pth', map_location=dev, weights_only=True)); m_v2bl.eval()
m_v3pr = DNN().to(dev); m_v3pr.load_state_dict(torch.load('results_henon_heiles_v3/best_pr_v3.pth', map_location=dev, weights_only=True)); m_v3pr.eval()

v2_bl = pd.read_csv('results_henon_heiles_v2/Test_errors_henon_baseline_v2.csv')['prediction_error'].values
v3_pr = pd.read_csv('results_henon_heiles_v3/Test_pr_v3.csv')['prediction_error'].values

# 이전에 찾은 히어로 케이스 상위 3개
hero_indices = [14013, 171, 951]

plt.style.use('default')
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

fig, axes = plt.subplots(len(hero_indices), 2, figsize=(16, 5*len(hero_indices)))

for row, idx in enumerate(hero_indices):
    gt = to[idx]
    with torch.no_grad():
        p_bl = sc_v2['y'].inverse_transform(m_v2bl(torch.tensor(sc_v2['x'].transform(ti[idx:idx+1]), dtype=torch.float32).to(dev)).cpu().numpy()).reshape(501, 2)
        p_pr = sc_v3['y'].inverse_transform(m_v3pr(torch.tensor(sc_v3['x'].transform(ti[idx:idx+1]), dtype=torch.float32).to(dev)).cpu().numpy()).reshape(501, 2)

    for col, (coord_name, coord_idx) in enumerate([('X (q1)', 0), ('Y (q2)', 1)]):
        ax = axes[row, col]
        ax.plot(t_eval, gt[:, coord_idx], 'k--', linewidth=2.5, alpha=0.6, label='Ground Truth (정답)')
        ax.plot(t_eval, p_bl[:, coord_idx], color='#ff7f0e', linewidth=1.8, alpha=0.8, label='Baseline (V2, 10만)')
        ax.plot(t_eval, p_pr[:, coord_idx], color='#1f77b4', linewidth=1.8, alpha=0.8, label='Proposed (V3, 100만)')
        
        ax.set_xlabel('Time (s)', fontsize=11)
        ax.set_ylabel(coord_name, fontsize=11)
        ax.grid(True, alpha=0.3)
        if row == 0:
            ax.legend(fontsize=9, loc='upper right')
        
        if col == 0:
            ax.set_title(f"Case #{idx} - Time vs {coord_name}\n(BL Err: {v2_bl[idx]:.4f} → PR Err: {v3_pr[idx]:.4f}, 개선: {(1-v3_pr[idx]/v2_bl[idx])*100:.0f}%)", fontsize=12, fontweight='bold')
        else:
            ax.set_title(f"Case #{idx} - Time vs {coord_name}", fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig('results_henon_heiles_v3/henon_hero_timeseries.png', dpi=200, bbox_inches='tight')
plt.close()
print("-> results_henon_heiles_v3/henon_hero_timeseries.png 저장 완료")
