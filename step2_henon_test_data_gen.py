"""
step2_henon_test_data_gen.py
============================
Henon-Heiles 테스트 데이터셋 생성.
학습 격자와 겹치지 않는 offset된 7^5=16,807개 조합에서
탈출/실패 필터링 후 유효 케이스만 저장.

출력: data_henon_test/test_inputs.npy, test_xy.npy
"""
import numpy as np
import os
from scipy.integrate import solve_ivp
from itertools import product
from joblib import Parallel, delayed
from tqdm import tqdm

WORK_DIR = os.path.dirname(os.path.abspath(__file__))
TEST_DIR = os.path.join(WORK_DIR, "data_henon_test")
os.makedirs(TEST_DIR, exist_ok=True)

T = 50.0
DT = 0.1


def henon_heiles_ode(t, state, wx, wy, lam):
    x, y, vx, vy = state
    ax = -wx**2 * x - 2 * lam * x * y
    ay = -wy**2 * y - lam * (x**2 - y**2)
    return [vx, vy, ax, ay]


def escape_energy(wx, wy, lam):
    V1 = wy**6 / (6 * lam**2)
    V2 = wx**4 * (3 * wy**2 + wx**2) / (24 * lam**2)
    return min(V1, V2)


def run_test_case(params):
    wx, wy, lam, vx0, vy0 = params

    if abs(vx0) < 1e-12 and abs(vy0) < 1e-12:
        return None

    E = 0.5 * (vx0**2 + vy0**2)
    Ee = escape_energy(wx, wy, lam)
    if E >= Ee:
        return None

    t_eval = np.arange(0, T + DT, DT)
    state0 = [0.0, 0.0, vx0, vy0]

    sol = solve_ivp(henon_heiles_ode, [0, T], state0,
                    t_eval=t_eval, args=(wx, wy, lam),
                    method='DOP853', rtol=1e-10, atol=1e-12)

    if sol.status != 0 or len(sol.t) < len(t_eval):
        return None

    max_disp = np.max(np.sqrt(sol.y[0]**2 + sol.y[1]**2))
    if max_disp > 10.0:
        return None

    xy = np.stack([sol.y[0], sol.y[1]], axis=-1)  # (501, 2)
    return (np.array(params, dtype=np.float32), xy.astype(np.float32))


if __name__ == "__main__":
    # 학습 격자(linspace 10): [0.9, 1.3], offset으로 겹치지 않게
    wx_test  = np.linspace(0.92, 1.28, 7)
    wy_test  = np.linspace(0.92, 1.28, 7)
    lam_test = np.linspace(0.52, 1.08, 7)
    vx_test  = np.linspace(-0.38, 0.38, 7)
    vy_test  = np.linspace(-0.38, 0.38, 7)

    combos = list(product(wx_test, wy_test, lam_test, vx_test, vy_test))
    print(f"Total test combos: {len(combos):,}")

    results_raw = Parallel(n_jobs=-1)(
        delayed(run_test_case)(p) for p in tqdm(combos, desc="Test data gen")
    )

    results = [r for r in results_raw if r is not None]
    n_filtered = len(combos) - len(results)
    print(f"Filtered (escape/fail/zero): {n_filtered} ({n_filtered/len(combos)*100:.1f}%)")
    print(f"Valid test samples: {len(results):,}")

    inputs  = np.array([r[0] for r in results], dtype=np.float32)
    outputs = np.array([r[1] for r in results], dtype=np.float32)

    np.save(os.path.join(TEST_DIR, "test_inputs.npy"), inputs)
    np.save(os.path.join(TEST_DIR, "test_xy.npy"), outputs)

    print(f"Saved to {TEST_DIR}/")
    print(f"  test_inputs.npy : {inputs.shape}")
    print(f"  test_xy.npy     : {outputs.shape}")
    print("Step 2 Complete!")
