import torch
import torch.nn as nn
import numpy as np
import os
import joblib
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import matplotlib.animation as animation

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
            nn.Linear(1024, 2004)
        )
    def forward(self, x):
        return self.net(x)

# --- 2. 설정 및 테스트할 설계 변수 입력 ---
MODEL_PATH = 'best_weighted_ftle_phys_v4_focal.pth'
SCALER_PATH = 'scalers_baseline.pkl'

test_params = {
    'L1': 2.1,
    'L2': 4.1,
    'm1': 1.85,
    'm2': 3.1,
    'omega1_0': 0.085,
    'omega2_0': 0.31
}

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

# --- 5. 결과 비교 및 애니메이션 시각화 (수정된 부분) ---
if prediction_xy is not None:
    mse = np.mean((ground_truth_xy - prediction_xy)**2)
    print(f"\n--- 📈 최종 비교 결과 ---")
    print(f"해당 케이스의 평균 제곱 오차(MSE): {mse:.6f}")

    fig, ax = plt.subplots(figsize=(10, 10))
    
    # 축 범위 설정 (진자가 화면을 벗어나지 않도록)
    L_total = test_params['L1'] + test_params['L2']
    ax.set_xlim(-L_total * 1.1, L_total * 1.1)
    ax.set_ylim(-L_total * 1.1, L_total * 1.1)
    ax.set_aspect('equal')
    ax.grid()

    # Ground Truth 진자 객체 초기화
    line_gt, = ax.plot([], [], 'o-', lw=2, c='blue', label='Ground Truth (Simulation)')
    # Prediction 진자 객체 초기화
    line_pred, = ax.plot([], [], 'o--', lw=2, c='red', label='Model Prediction (Baseline)')
    
    # 시간 텍스트 초기화
    time_template = 'Time = %.2fs'
    time_text = ax.text(0.05, 0.9, '', transform=ax.transAxes)
    
    ax.legend(loc='upper right')
    param_title = ", ".join([f"{k}={v}" for k, v in test_params.items()])
    ax.set_title(f'Double Pendulum Comparison\n{param_title}')

    # 애니메이션 초기화 함수
    def init():
        line_gt.set_data([], [])
        line_pred.set_data([], [])
        time_text.set_text('')
        return line_gt, line_pred, time_text

    # 애니메이션 업데이트 함수
    def update(i):
        # Ground Truth 데이터
        x_gt = [0, ground_truth_xy[i, 0], ground_truth_xy[i, 2]]
        y_gt = [0, ground_truth_xy[i, 1], ground_truth_xy[i, 3]]
        line_gt.set_data(x_gt, y_gt)
        
        # Prediction 데이터
        x_pred = [0, prediction_xy[i, 0], prediction_xy[i, 2]]
        y_pred = [0, prediction_xy[i, 1], prediction_xy[i, 3]]
        line_pred.set_data(x_pred, y_pred)
        
        time_text.set_text(time_template % (i * dt))
        return line_gt, line_pred, time_text

    # 애니메이션 생성
    ani = animation.FuncAnimation(
        fig, 
        update, 
        frames=len(t_eval),
        init_func=init, 
        interval=dt*1000, # 실제 시간과 유사하게 설정 (dt=0.01s -> 10ms)
        blit=True
    )

    plt.show()