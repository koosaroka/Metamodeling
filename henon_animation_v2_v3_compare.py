"""
henon_animation_v2_v3_compare.py
에농-헤일스 10만(V2) vs 100만(V3) 성능 비교 애니메이션
- Easy Case, Hard Case 모두 렌더링 (q1 vs q2 평면)
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import os
import torch
import torch.nn as nn
import joblib
from scipy.integrate import solve_ivp

plt.rcParams['font.size'] = 11
plt.rcParams['figure.dpi'] = 150

WORK_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(WORK_DIR)

# ─── 1. 모델 설정 ───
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

def henon_heiles_ode(t, y):
    q1, q2, p1, p2 = y
    return [p1, p2, -q1 - 2*q1*q2, -q2 - (q1**2 - q2**2)]

t_eval = np.arange(0, 5.01, 0.01)

def simulate_gt(q1, q2, p1, p2):
    sol = solve_ivp(henon_heiles_ode, [0, 5], [q1, q2, p1, p2], t_eval=t_eval)
    return np.stack([sol.y[0], sol.y[1]], axis=-1)

def predict_traj(model, params, xsc, ysc, dev):
    inp = xsc.transform(np.array(params).reshape(1, -1))
    with torch.no_grad():
        pred_s = model(torch.tensor(inp, dtype=torch.float32).to(dev))
    return ysc.inverse_transform(pred_s.cpu().numpy()).reshape(501, 2)

# ─── 2. 모델 및 데이터 로드 ───
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
models = {}
for name, pth_name, dir_name in [
    ("V2_BL", "best_henon_baseline_v2.pth", "results_henon_heiles_v2"),
    ("V3_PR", "best_pr_v3.pth", "results_henon_heiles_v3"),
]:
    m = DNN().to(dev)
    m.load_state_dict(torch.load(os.path.join(dir_name, pth_name), map_location=dev, weights_only=True))
    m.eval()
    models[name] = m

scalers_v2 = joblib.load("results_henon_heiles_v2/scalers_henon_v2.pkl")
scalers_v3 = joblib.load("results_henon_heiles_v3/scalers_v3.pkl")

err_v2_bl = pd.read_csv("results_henon_heiles_v2/Test_errors_henon_baseline_v2.csv")['prediction_error'].values
err_v3_pr = pd.read_csv("results_henon_heiles_v3/Test_pr_v3.csv")['prediction_error'].values
ti = np.load("data_henon_test/test_inputs.npy")

# 케이스 탐색
easy_mask = (err_v2_bl < 0.0001) & (err_v3_pr < 0.0001)
easy_idx = np.where(easy_mask)[0][0]

hard_mask = (err_v2_bl > 0.1) & (err_v3_pr < err_v2_bl * 0.5)
hard_idx = np.where(hard_mask)[0][0] if np.sum(hard_mask) > 0 else np.argmax(err_v2_bl)

# ─── 3. 애니메이션 생성 ───
def make_animation(case_name, idx):
    print(f"Rendering {case_name} (idx={idx})...")
    params = ti[idx]
    gt = simulate_gt(*params[:4])
    pred_v2 = predict_traj(models["V2_BL"], params, scalers_v2['x'], scalers_v2['y'], dev)
    pred_v3 = predict_traj(models["V3_PR"], params, scalers_v3['x'], scalers_v3['y'], dev)
    
    gt_len = len(gt)
    
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-1.2, 1.2)
    ax.set_title(f"Hénon-Heiles Phase Space: {case_name}", fontweight='bold')
    ax.set_xlabel("q1")
    ax.set_ylabel("q2")
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')
    
    # 궤적 잔상
    line_gt, = ax.plot([], [], 'k-', alpha=0.3, label='Ground Truth')
    line_v2, = ax.plot([], [], color='#1f77b4', linestyle='--', alpha=0.5, label='V2 Baseline (100k)')
    line_v3, = ax.plot([], [], color='#d62728', linestyle='-', alpha=0.8, label='V3 Proposed (1M)')
    
    # 현재 포인트
    dot_gt, = ax.plot([], [], 'ko', markersize=8)
    dot_v2, = ax.plot([], [], 'o', color='#1f77b4', markersize=8)
    dot_v3, = ax.plot([], [], 'o', color='#d62728', markersize=8)
    
    # 오차 텍스트
    text_err = ax.text(0.02, 0.95, '', transform=ax.transAxes, fontsize=10, 
                       verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    ax.legend(loc='lower right')
    
    def init():
        line_gt.set_data([], []); line_v2.set_data([], []); line_v3.set_data([], [])
        dot_gt.set_data([], []); dot_v2.set_data([], []); dot_v3.set_data([], [])
        text_err.set_text('')
        return line_gt, line_v2, line_v3, dot_gt, dot_v2, dot_v3, text_err
        
    def update(frame):
        # 꼬리는 최근 30 프레임 (잔상)
        tail = max(0, frame - 30)
        
        # Ground Truth는 gt_len 보다 클 수 있으므로 예외처리
        f_gt = min(frame, gt_len - 1)
        
        line_gt.set_data(gt[:f_gt+1, 0], gt[:f_gt+1, 1])
        line_v2.set_data(pred_v2[:frame+1, 0], pred_v2[:frame+1, 1])
        line_v3.set_data(pred_v3[:frame+1, 0], pred_v3[:frame+1, 1])
        
        dot_gt.set_data([gt[f_gt, 0]], [gt[f_gt, 1]])
        dot_v2.set_data([pred_v2[frame, 0]], [pred_v2[frame, 1]])
        dot_v3.set_data([pred_v3[frame, 0]], [pred_v3[frame, 1]])
        
        # 현재 프레임 오차 (gt가 끝났으면 가장 마지막 오차로 유지)
        err2 = np.sqrt(np.sum((pred_v2[frame] - gt[f_gt])**2))
        err3 = np.sqrt(np.sum((pred_v3[frame] - gt[f_gt])**2))
        text_err.set_text(f"Time: {t_eval[frame]:.2f}s\nV2 Err: {err2:.4f}\nV3 Err: {err3:.4f}")
        
        return line_gt, line_v2, line_v3, dot_gt, dot_v2, dot_v3, text_err
        
    ani = animation.FuncAnimation(fig, update, frames=500, init_func=init, blit=True, interval=20)
    save_path = f"results_henon_heiles_v3/henon_animation_{case_name.replace(' ', '_').lower()}.mp4"
    ani.save(save_path, fps=30, extra_args=['-vcodec', 'libx264'])
    plt.close()
    print(f" -> {save_path} 저장 완료")

make_animation("Easy Case", easy_idx)
make_animation("Hard Case", hard_idx)
print("모든 애니메이션 렌더링 완료!")
