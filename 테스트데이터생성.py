import numpy as np
import os
from scipy.integrate import solve_ivp
from itertools import product
from tqdm import tqdm
from joblib import Parallel, delayed

# -------------------------------------------------------------------
# 1. 시뮬레이션 관련 함수들
# -------------------------------------------------------------------

# 전역 변수에서 t_eval 제거!
g = 9.81
theta1_0_fixed = 1.6
theta2_0_fixed = 1.6
# t_start, t_end, dt는 작으므로 그냥 둬도 괜찮습니다.
t_start, t_end, dt = 0.0, 5.0, 0.01 

def double_pendulum_ode(t, y, L1, L2, m1, m2, g):
    # 이 함수는 변경 없음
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
    x1 =  L1 * np.sin(theta1)
    y1 = -L1 * np.cos(theta1)
    x2 = x1 + L2 * np.sin(theta2)
    y2 = y1 - L2 * np.cos(theta2)
    return np.stack([x1, y1, x2, y2], axis=-1)   # (T,4)

def run_simulation_worker(params):
    # ★★ t_eval 정의는 그대로 ★★
    t_eval = np.arange(t_start, t_end + dt, dt)

    L1, L2, m1, m2, omega1_0, omega2_0 = params
    y0 = [theta1_0_fixed, theta2_0_fixed, omega1_0, omega2_0]

    sol = solve_ivp(double_pendulum_ode, [t_start, t_end], y0,
                    t_eval=t_eval, args=(L1, L2, m1, m2, g))

    # ───────── θ → (x,y) 변환만 추가 ─────────
    theta1, theta2 = sol.y[0], sol.y[1]            # (501,)
    xy = theta_to_xy(theta1, theta2, L1, L2)       # (501,4)  x1,y1,x2,y2
    return (params, xy.astype(np.float32))

# -------------------------------------------------------------------
# 2. 데이터 생성 및 저장 메인 로직 (이 부분은 변경 없음)
# -------------------------------------------------------------------
if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir   = os.path.join(script_dir, "TEST_data_joblib3_xy")
    os.makedirs(data_dir, exist_ok=True)

    # L1_values      = np.linspace(1.1, 3.1, 5)
    # L2_values      = np.linspace(3.1, 5.1, 5)
    # m1_values      = np.linspace(1.1, 4.1, 5)
    # m2_values      = np.linspace(0.6, 3.1, 5)
    # omega1_values  = np.linspace(0.01, 0.11, 5)
    # omega2_values  = np.linspace(0.31, 0.51, 5)
    
    
    # L1_values      = np.linspace(1.05, 3.05, 5)   # 1.05, 1.55, 2.05, 2.55, 3.05
    # L2_values      = np.linspace(3.05, 5.05, 5)   # 3.05, 3.55, 4.05, 4.55, 5.05
    # m1_values      = np.linspace(1.15, 4.15, 5)   # 1.15, 1.90, 2.65, 3.40, 4.15
    # m2_values      = np.linspace(0.55, 3.05, 5)   # 0.55, 1.175, 1.80, 2.425, 3.05
    # omega1_values  = np.linspace(0.005, 0.105, 5) # 0.005, 0.03, 0.055, 0.08, 0.105
    # omega2_values  = np.linspace(0.305, 0.505, 5) # 0.305, 0.355, 0.405, 0.455, 0.505


    L1_values      = np.linspace(1.20, 3.20, 5)   # 1.20, 1.70, 2.20, 2.70, 3.20
    L2_values      = np.linspace(3.20, 5.20, 5)   # 3.20, 3.70, 4.20, 4.70, 5.20
    m1_values      = np.linspace(1.20, 4.20, 5)   # 1.20, 1.95, 2.70, 3.45, 4.20
    m2_values      = np.linspace(0.65, 3.15, 5)   # 0.65, 1.275, 1.90, 2.525, 3.15
    omega1_values  = np.linspace(0.020, 0.120, 5) # 0.02, 0.045, 0.07, 0.095, 0.12
    omega2_values  = np.linspace(0.320, 0.520, 5) # 0.32, 0.37, 0.42, 0.47, 0.52

    combos = list(product(L1_values, L2_values,
                          m1_values, m2_values,
                          omega1_values, omega2_values))
    print(f"총 시뮬레이션: {len(combos):,} 회")

    results = Parallel(n_jobs=-1)(
        delayed(run_simulation_worker)(p)
        for p in tqdm(combos, desc="Cartesian 데이터 생성")
    )

    batch_size = 1_000
    for i in range(0, len(combos), batch_size):
        chunk     = results[i:i+batch_size]
        inputs    = [r[0] for r in chunk]
        outputs   = [r[1] for r in chunk]
        idx       = i // batch_size
        np.save(f"{data_dir}/inputs_batch_{idx}.npy",
                np.array(inputs,  dtype=np.float32))
        np.save(f"{data_dir}/xy_batch_{idx}.npy",
                np.array(outputs, dtype=np.float32))

    print("Cartesian 데이터셋 저장 완료!")