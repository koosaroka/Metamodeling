"""
step1_henon_ftle_calc.py
========================
Henon-Heiles 학습 데이터 97,728개에 대해 FTLE(Finite-Time Lyapunov Exponent)를 계산.
초기 속도 vx0에 epsilon 섭동을 가해 위상 공간(x,y,vx,vy) 전체의 발산 속도를 측정.

출력: henon_ftle_values.npy  (shape: [N,])
"""
import numpy as np
import glob, os
from scipy.integrate import solve_ivp
from joblib import Parallel, delayed
from tqdm import tqdm

WORK_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(WORK_DIR, "data_henon")
SAVE_PATH = os.path.join(WORK_DIR, "henon_ftle_values.npy")

T = 50.0
DT = 0.1
EPSILON = 1e-5   # float32 안전 + 수치 정밀도 확보


def henon_heiles_ode(t, state, wx, wy, lam):
    x, y, vx, vy = state
    ax = -wx**2 * x - 2 * lam * x * y
    ay = -wy**2 * y - lam * (x**2 - y**2)
    return [vx, vy, ax, ay]


def compute_ftle_single(params):
    """단일 초기조건에 대해 FTLE를 계산 (위상 공간 전체 거리 사용)"""
    wx, wy, lam, vx0, vy0 = [float(v) for v in params]  # float32->float64
    t_eval = np.arange(0, T + DT, DT)

    state0 = [0.0, 0.0, vx0, vy0]
    state_p = [0.0, 0.0, vx0 + EPSILON, vy0]

    sol0 = solve_ivp(henon_heiles_ode, [0, T], state0,
                     t_eval=t_eval, args=(wx, wy, lam),
                     method='DOP853', rtol=1e-10, atol=1e-12)
    sol_p = solve_ivp(henon_heiles_ode, [0, T], state_p,
                      t_eval=t_eval, args=(wx, wy, lam),
                      method='DOP853', rtol=1e-10, atol=1e-12)

    if sol0.status != 0 or sol_p.status != 0:
        return 0.0

    n = min(len(sol0.t), len(sol_p.t))
    # 위상 공간 전체 거리 (x, y, vx, vy)
    d = np.zeros(n)
    for k in range(4):
        d += (sol_p.y[k, :n] - sol0.y[k, :n])**2
    dist = np.sqrt(d)
    max_dist = np.max(dist)

    if max_dist <= EPSILON:
        return 0.0

    ftle = (1.0 / T) * np.log(max_dist / EPSILON)
    return max(0.0, ftle)


if __name__ == "__main__":
    # 학습 데이터 입력 로드
    input_files = sorted(glob.glob(os.path.join(DATA_DIR, "inputs_batch_*.npy")))
    all_inputs = np.concatenate([np.load(f) for f in input_files], axis=0)

    print(f"Total training samples: {len(all_inputs):,}")
    print(f"Epsilon: {EPSILON}")

    # 디버그: 첫 5개 샘플 단독 테스트
    print("\n--- Debug: first 5 samples ---")
    for i in range(5):
        val = compute_ftle_single(all_inputs[i])
        print(f"  [{i}] params={all_inputs[i]} -> FTLE={val:.6f}")
    print("--- end debug ---\n")

    print("Computing FTLE values (parallel)...")
    ftle_values = Parallel(n_jobs=-1)(
        delayed(compute_ftle_single)(params)
        for params in tqdm(all_inputs, desc="FTLE calc")
    )

    ftle_arr = np.array(ftle_values, dtype=np.float32)
    np.save(SAVE_PATH, ftle_arr)

    print(f"\nFTLE saved: {SAVE_PATH}")
    print(f"  Shape   : {ftle_arr.shape}")
    print(f"  Mean    : {ftle_arr.mean():.6f}")
    print(f"  Max     : {ftle_arr.max():.6f}")
    print(f"  Nonzero : {(ftle_arr > 0).sum():,} ({(ftle_arr > 0).mean()*100:.2f}%)")
    print(f"  >0.01   : {(ftle_arr > 0.01).sum():,} ({(ftle_arr > 0.01).mean()*100:.2f}%)")
    print("Step 1 Complete!")
