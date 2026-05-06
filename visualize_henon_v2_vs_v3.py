"""
visualize_henon_v2_vs_v3.py
에농-헤일스 5개 항목 종합 비교 (GT vs V2 BL vs V2 PR vs V3 BL vs V3 PR)
쉬운 케이스(Easy Case)와 어려운 케이스(Hard Case) 모두 포함
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import torch
import torch.nn as nn
import joblib

plt.style.use('dark_background')
plt.rcParams['font.size'] = 11
plt.rcParams['figure.dpi'] = 150
plt.rcParams['axes.unicode_minus'] = False

WORK_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(WORK_DIR)

class DNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(5, 256), nn.ReLU(),
            nn.Linear(256, 512), nn.ReLU(),
            nn.Linear(512, 1024), nn.ReLU(),
            nn.Linear(1024, 1002)
        )
    def forward(self, x): return self.net(x)

dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
ti = np.load("data_henon_test/test_inputs.npy")
to = np.load("data_henon_test/test_xy.npy").reshape(-1, 501, 2)
t_eval = np.linspace(0, 50, 501)

model_configs = [
    ("V2_BL", "best_henon_baseline_v2.pth", "results_henon_heiles_v2"),
    ("V2_PR", "best_henon_proposed_v2.pth", "results_henon_heiles_v2"),
    ("V3_BL", "best_bl_v3.pth", "results_henon_heiles_v3"),
    ("V3_PR", "best_pr_v3.pth", "results_henon_heiles_v3"),
]

models = {}
for name, pth, ddir in model_configs:
    m = DNN().to(dev)
    m.load_state_dict(torch.load(os.path.join(ddir, pth), map_location=dev, weights_only=True))
    m.eval()
    models[name] = m

sc_v2 = joblib.load("results_henon_heiles_v2/scalers_henon_v2.pkl")
sc_v3 = joblib.load("results_henon_heiles_v3/scalers_v3.pkl")

err_files = {
    "V2_BL": "results_henon_heiles_v2/Test_errors_henon_baseline_v2.csv",
    "V2_PR": "results_henon_heiles_v2/Test_errors_henon_proposed_v2.csv",
    "V3_BL": "results_henon_heiles_v3/Test_bl_v3.csv",
    "V3_PR": "results_henon_heiles_v3/Test_pr_v3.csv"
}
errors = {k: pd.read_csv(v)['prediction_error'].values for k, v in err_files.items()}

# 유효 궤적 마스크
valid_mask = (np.ptp(to[:, :, 0], axis=1) > 0.1) & (np.ptp(to[:, :, 1], axis=1) > 0.1)
valid_idx = np.where(valid_mask)[0]

# 케이스 선정
easy_idx = valid_idx[np.argmin(np.abs(errors["V2_BL"][valid_idx] - np.percentile(errors["V2_BL"][valid_idx], 30)))]
hard_idx = valid_idx[np.argmin(np.abs(errors["V2_BL"][valid_idx] - np.percentile(errors["V2_BL"][valid_idx], 95)))]

print(f"궤적 비교 생성 중... (Easy={easy_idx}, Hard={hard_idx})")
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

for row, (case_name, idx) in enumerate([("Easy Case (Normal)", easy_idx), ("Hard Case (Difficult)", hard_idx)]):
    gt = to[idx]
    preds = {}
    with torch.no_grad():
        for k in ["V2_BL", "V2_PR"]:
            preds[k] = sc_v2['y'].inverse_transform(models[k](torch.tensor(sc_v2['x'].transform(ti[idx:idx+1]), dtype=torch.float32).to(dev)).cpu().numpy()).reshape(501, 2)
        for k in ["V3_BL", "V3_PR"]:
            preds[k] = sc_v3['y'].inverse_transform(models[k](torch.tensor(sc_v3['x'].transform(ti[idx:idx+1]), dtype=torch.float32).to(dev)).cpu().numpy()).reshape(501, 2)

    # (a) Phase Space
    ax = axes[row, 0]
    ax.plot(gt[:, 0], gt[:, 1], color='white', label='Ground Truth', linewidth=3, alpha=0.4)
    ax.plot(preds["V2_BL"][:, 0], preds["V2_BL"][:, 1], color='#ff7f0e', linestyle='--', label='V2 Baseline', alpha=0.8)
    ax.plot(preds["V2_PR"][:, 0], preds["V2_PR"][:, 1], color='#ffbb78', linestyle=':', label='V2 Proposed', alpha=0.8)
    ax.plot(preds["V3_BL"][:, 0], preds["V3_BL"][:, 1], color='#1f77b4', linestyle='--', label='V3 Baseline', alpha=0.8)
    ax.plot(preds["V3_PR"][:, 0], preds["V3_PR"][:, 1], color='#aec7e8', linestyle='-', label='V3 Proposed', linewidth=2)

    ax.set_xlim(-0.6, 0.6); ax.set_ylim(-0.6, 0.6)
    ax.set_title(f"{case_name} - Phase Space", fontweight='bold')
    if row == 0: ax.legend(fontsize=8, loc='upper left')
    ax.grid(True, alpha=0.2)
    ax.set_aspect('equal')

    # (b) q1 time series
    ax = axes[row, 1]
    ax.plot(t_eval, gt[:, 0], color='white', label='GT', linewidth=3, alpha=0.4)
    ax.plot(t_eval, preds["V2_BL"][:, 0], color='#ff7f0e', linestyle='--', label='V2 BL')
    ax.plot(t_eval, preds["V2_PR"][:, 0], color='#ffbb78', linestyle=':', label='V2 PR')
    ax.plot(t_eval, preds["V3_BL"][:, 0], color='#1f77b4', linestyle='--', label='V3 BL')
    ax.plot(t_eval, preds["V3_PR"][:, 0], color='#aec7e8', linestyle='-', label='V3 PR', linewidth=2)
    ax.set_title(f"{case_name} - Coordinate Tracking", fontweight='bold')
    if row == 0: ax.legend(fontsize=8, loc='upper left')
    ax.grid(True, alpha=0.2)
    
    info = f"V2_BL Err: {errors['V2_BL'][idx]:.4f} | V3_PR Err: {errors['V3_PR'][idx]:.4f}"
    axes[row, 0].text(0.02, -0.1, info, transform=axes[row, 0].transAxes, color='#aaa', fontsize=10)

plt.tight_layout()
plt.savefig("results_henon_heiles_v3/henon_trajectory_comparison_full.png", dpi=200)
plt.close()
print("Done!")
