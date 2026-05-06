import torch
import torch.nn as nn
import numpy as np
import os
import joblib
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# --- 1. 학습/평가에 필요한 모델과 물리 함수 정의 ---
# (사용자 제공 코드와 동일)
def double_pendulum_ode(t, y, L1, L2, m1, m2, g):
    """이중 진자의 미분방정식"""
    theta1, theta2, omega1, omega2 = y
    delta = theta1 - theta2
    s_delta, c_delta = np.sin(delta), np.cos(delta)
    den = (m1 + m2 * s_delta**2)
    domega1_dt = (m2 * g * np.sin(theta2) * c_delta -
                  m2 * s_delta * (L1 * omega1**2 * c_delta + L2 * omega2**2) -
                  (m1 + m2) * g * np.sin(theta1)) / (L1 * den)
    domega2_dt = ((m1 + m2) * (L1 * omega1**2 * s_delta - g * np.sin(theta2) + g * np.sin(theta1) * c_delta) +
                  m2 * L2 * omega2**2 * s_delta * c_delta) / (L2 * den)
    return [omega1, omega2, domega1_dt, domega2_dt]

def theta_to_xy(theta1, theta2, L1, L2):
    """각도를 XY 좌표로 변환하는 함수"""
    x1 =  L1 * np.sin(theta1)
    y1 = -L1 * np.cos(theta1)
    x2 = x1 + L2 * np.sin(theta2)
    y2 = y1 - L2 * np.cos(theta2)
    return np.stack([x1, y1, x2, y2], axis=-1)

class DNN(nn.Module):
    """XY 좌표 예측 모델 아키텍처"""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(6, 256), nn.ReLU(),
            nn.Linear(256, 512), nn.ReLU(),
            nn.Linear(512, 1024), nn.ReLU(),
            nn.Linear(1024, 2004) # 501 timesteps * 4 coordinates
        )
    def forward(self, x):
        return self.net(x)

# --- 2. 설정 및 테스트할 설계 변수 입력 ---
MODEL_PATH = 'best_weighted_ftle_phys_v4_focal.pth'
SCALER_PATH = 'scalers_baseline.pkl'

test_params = {
    'L1': 1.1,
    'L2': 3.6,
    'm1': 1.85,
    'm2': 3.1,
    'omega1_0': 0.11,
    'omega2_0': 0.36
}

# 이미지 저장 폴더 설정
OUTPUT_DIR = 'easy_pendulum_frames'
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)
    print(f"'{OUTPUT_DIR}' 폴더를 생성했습니다.")

# --- 3. 실제 정답값 계산 (물리 시뮬레이션) ---
print("1. 물리 시뮬레이션으로 실제 정답값을 계산합니다...")
g = 9.81
theta1_0_fixed, theta2_0_fixed = 1.6, 1.6
t_start, t_end, dt = 0.0, 5.0, 0.01
t_eval = np.arange(t_start, t_end + dt, dt)

y0 = [theta1_0_fixed, theta2_0_fixed, test_params['omega1_0'], test_params['omega2_0']]
sol = solve_ivp(
    double_pendulum_ode, [t_start, t_end], y0, t_eval=t_eval,
    args=(test_params['L1'], test_params['L2'], test_params['m1'], test_params['m2'], g),
    method='RK45'
)
ground_truth_xy = theta_to_xy(sol.y[0], sol.y[1], test_params['L1'], test_params['L2'])
print("-> 계산 완료.")

# --- 4. 모델 예측값 계산 (딥러닝) ---
print("2. 딥러닝 모델로 예측값을 계산합니다...")
prediction_xy = None
try:
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    scalers = joblib.load(SCALER_PATH)
    x_scaler, y_scaler = scalers['x'], scalers['y']
    
    model = DNN().to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    input_vector = np.array(list(test_params.values())).reshape(1, -1)
    input_scaled = x_scaler.transform(input_vector)
    input_tensor = torch.from_numpy(input_scaled).float().to(device)

    with torch.no_grad():
        predicted_scaled_flat = model(input_tensor)

    prediction_xy = y_scaler.inverse_transform(predicted_scaled_flat.cpu().numpy()).reshape(501, 4)
    print("-> 예측 완료.")
except FileNotFoundError as e:
    print(f"오류: '{e.filename}' 파일을 찾을 수 없습니다. 모델과 스케일러 파일 경로를 확인하세요.")
except Exception as e:
    print(f"오류 발생: {e}")

# --- 5. 프레임별 이미지 생성 및 저장 ---
if prediction_xy is not None:
    print(f"\n3. '{OUTPUT_DIR}' 폴더에 프레임별 이미지를 저장합니다...")
    
    # 발표 자료에 포함할 프레임 간격 설정 (예: 10 프레임마다 한 장씩 저장)
    frame_interval = 10 
    
    L_total = test_params['L1'] + test_params['L2']
    m1, m2 = test_params['m1'], test_params['m2']
    
    # 질량에 비례한 마커 크기 계산 (값은 시각적 효과를 위해 조절 가능)
    marker_scale_factor = 10
    ms1 = np.sqrt(m1) * marker_scale_factor
    ms2 = np.sqrt(m2) * marker_scale_factor

    for i in range(0, len(t_eval), frame_interval):
        fig, ax = plt.subplots(figsize=(8, 8))
        
        # 축, 눈금, 테두리 모두 제거하여 '누끼' 효과
        ax.set_xlim(-L_total * 1.1, L_total * 1.1)
        ax.set_ylim(-L_total * 1.1, L_total * 1.1)
        ax.set_aspect('equal')
        ax.axis('off')

        # --- Ground Truth (파란색, 실선) ---
        gt_x1, gt_y1, gt_x2, gt_y2 = ground_truth_xy[i]
        
        # 궤적 그리기 (2번째 추)
        ax.plot(ground_truth_xy[:i+1, 2], ground_truth_xy[:i+1, 3], color='blue', alpha=0.3, lw=1.5)
        # 막대 그리기
        ax.plot([0, gt_x1], [0, gt_y1], color='blue', lw=2.5)
        ax.plot([gt_x1, gt_x2], [gt_y1, gt_y2], color='blue', lw=2.5)
        # 진자(추) 그리기 (질량 비례)
        ax.plot(gt_x1, gt_y1, 'o', markersize=ms1, color='blue', markeredgecolor='k')
        ax.plot(gt_x2, gt_y2, 'o', markersize=ms2, color='blue', markeredgecolor='k')
        
        # --- Model Prediction (빨간색, 점선) ---
        pred_x1, pred_y1, pred_x2, pred_y2 = prediction_xy[i]

        # 궤적 그리기 (2번째 추)
        ax.plot(prediction_xy[:i+1, 2], prediction_xy[:i+1, 3], color='red', alpha=0.3, lw=1.5, linestyle='--')
        # 막대 그리기
        ax.plot([0, pred_x1], [0, pred_y1], color='red', lw=2.5, linestyle='--')
        ax.plot([pred_x1, pred_x2], [pred_y1, pred_y2], color='red', lw=2.5, linestyle='--')
        # 진자(추) 그리기 (질량 비례)
        ax.plot(pred_x1, pred_y1, 'o', markersize=ms1, color='red', markeredgecolor='k')
        ax.plot(pred_x2, pred_y2, 'o', markersize=ms2, color='red', markeredgecolor='k')

        # 시간 텍스트 추가
        ax.text(0.02, 0.95, f'Time: {t_eval[i]:.2f}s', transform=ax.transAxes, fontsize=14,
                bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', boxstyle='round,pad=0.2'))

        # 이미지 저장 (배경 투명)
        save_path = os.path.join(OUTPUT_DIR, f'frame_{i//frame_interval:03d}.png')
        plt.savefig(save_path, dpi=150, transparent=True, bbox_inches='tight', pad_inches=0)
        plt.close(fig)

    print(f"-> 총 {len(range(0, len(t_eval), frame_interval))}개의 이미지를 저장 완료했습니다.")
    
    mse = np.mean((ground_truth_xy - prediction_xy)**2)
    print(f"\n--- 📈 최종 비교 결과 ---")
    print(f"해당 케이스의 평균 제곱 오차(MSE): {mse:.6f}")