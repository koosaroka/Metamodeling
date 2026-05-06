"""
Henon-Heiles 학습 데이터 생성
- 위치 고정 (x0=0, y0=0), 초기 속도 및 파라미터 변동 (5개 변수)
- 탈출 케이스 필터링 적용
- 출력: x(t), y(t) 시계열
"""
import numpy as np
import os
from scipy.integrate import solve_ivp
from itertools import product
from tqdm import tqdm
from joblib import Parallel, delayed

# -------------------------------------------------------------------
# 1. 시뮬레이션 설정
# -------------------------------------------------------------------
X0_FIXED = 0.0
Y0_FIXED = 0.0
t_start, t_end, dt = 0.0, 50.0, 0.1   # T=50, 501 timesteps

def henon_heiles_ode(t, state, wx, wy, lam):
    x, y, vx, vy = state
    ax = -wx**2 * x - 2 * lam * x * y
    ay = -wy**2 * y - lam * (x**2 - y**2)
    return [vx, vy, ax, ay]

def escape_energy(wx, wy, lam):
    V1 = wy**6 / (6*lam**2)
    V2 = wx**4 * (3*wy**2 + wx**2) / (24*lam**2)
    return min(V1, V2)

def run_simulation_worker(params):
    wx, wy, lam, vx0, vy0 = params
    
    # 0속도 케이스 제외 (아무 움직임 없음)
    if vx0 == 0 and vy0 == 0:
        return None
        
    # 사전 에너지 필터링: 에너지가 탈출 에너지 이상이면 바로 제외
    E = 0.5*(vx0**2 + vy0**2)  # 위치 에너지가 0이므로
    Ee = escape_energy(wx, wy, lam)
    if E >= Ee:
        return None

    t_eval = np.arange(t_start, t_end + dt, dt)
    state0 = [X0_FIXED, Y0_FIXED, vx0, vy0]

    sol = solve_ivp(henon_heiles_ode, [t_start, t_end], state0,
                    t_eval=t_eval, args=(wx, wy, lam),
                    method='DOP853', rtol=1e-10, atol=1e-12)

    if sol.status != 0 or len(sol.t) < len(t_eval):
        return None  # 실패 케이스

    x_traj = sol.y[0]  # (501,)
    y_traj = sol.y[1]  # (501,)

    # 사후 탈출 체크: max displacement > 10 이면 탈출로 간주
    max_disp = np.max(np.sqrt(x_traj**2 + y_traj**2))
    if max_disp > 10.0:
        return None

    xy = np.stack([x_traj, y_traj], axis=-1)  # (501, 2)
    return (params, xy.astype(np.float32))

# -------------------------------------------------------------------
# 2. 데이터 생성 및 저장
# -------------------------------------------------------------------
if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir   = os.path.join(script_dir, "data_henon")
    os.makedirs(data_dir, exist_ok=True)

    # 입력 변수 범위 (5차원)
    wx_values  = np.linspace(0.9, 1.3, 10)
    wy_values  = np.linspace(0.9, 1.3, 10)
    lam_values = np.linspace(0.5, 1.1, 10)
    vx_values  = np.linspace(-0.40, 0.40, 10)
    vy_values  = np.linspace(-0.40, 0.40, 10)

    combos = list(product(wx_values, wy_values, lam_values,
                          vx_values, vy_values))
    print(f"Total combos: {len(combos):,}")
    print(f"Fixed: x0={X0_FIXED}, y0={Y0_FIXED}")
    print(f"Time: [{t_start}, {t_end}], dt={dt}")

    # 병렬 시뮬레이션
    results_raw = Parallel(n_jobs=-1)(
        delayed(run_simulation_worker)(p)
        for p in tqdm(combos, desc="HH data generation")
    )

    # 탈출/실패 케이스 필터링
    results = [r for r in results_raw if r is not None]
    n_filtered = len(results_raw) - len(results)
    print(f"\nFiltered (escape/fail/zero-v): {n_filtered} ({n_filtered/len(results_raw)*100:.1f}%)")
    print(f"Valid samples: {len(results)}")

    # 배치 저장
    batch_size = 1_000
    for i in range(0, len(results), batch_size):
        chunk   = results[i:i+batch_size]
        inputs  = [r[0] for r in chunk]
        outputs = [r[1] for r in chunk]
        idx     = i // batch_size
        np.save(f"{data_dir}/inputs_batch_{idx}.npy",
                np.array(inputs,  dtype=np.float32))
        np.save(f"{data_dir}/xy_batch_{idx}.npy",
                np.array(outputs, dtype=np.float32))

    print(f"Saved to {data_dir}/")
    print("Done!")
