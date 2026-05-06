"""
henon_data_gen_v2.py - 대규모 학습 데이터 생성 (필터링 후 ~300K 목표)
13^5 = 371,293 조합 → 필터링 후 약 300K+ 유효 샘플
"""
import numpy as np, os
from scipy.integrate import solve_ivp
from itertools import product
from tqdm import tqdm
from joblib import Parallel, delayed

X0_FIXED, Y0_FIXED = 0.0, 0.0
t_start, t_end, dt = 0.0, 50.0, 0.1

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
    if vx0 == 0 and vy0 == 0:
        return None
    E = 0.5*(vx0**2 + vy0**2)
    Ee = escape_energy(wx, wy, lam)
    if E >= Ee:
        return None
    t_eval = np.arange(t_start, t_end + dt, dt)
    state0 = [X0_FIXED, Y0_FIXED, vx0, vy0]
    sol = solve_ivp(henon_heiles_ode, [t_start, t_end], state0,
                    t_eval=t_eval, args=(wx, wy, lam),
                    method='DOP853', rtol=1e-10, atol=1e-12)
    if sol.status != 0 or len(sol.t) < len(t_eval):
        return None
    x_traj, y_traj = sol.y[0], sol.y[1]
    if np.max(np.sqrt(x_traj**2 + y_traj**2)) > 10.0:
        return None
    xy = np.stack([x_traj, y_traj], axis=-1)
    return (params, xy.astype(np.float32))

if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(script_dir, "data_henon_v2")
    os.makedirs(data_dir, exist_ok=True)

    # 13^5 = 371,293 조합
    wx_values  = np.linspace(0.9, 1.3, 13)
    wy_values  = np.linspace(0.9, 1.3, 13)
    lam_values = np.linspace(0.5, 1.1, 13)
    vx_values  = np.linspace(-0.40, 0.40, 13)
    vy_values  = np.linspace(-0.40, 0.40, 13)

    combos = list(product(wx_values, wy_values, lam_values, vx_values, vy_values))
    print(f"Total combos: {len(combos):,}")

    results_raw = Parallel(n_jobs=-1)(
        delayed(run_simulation_worker)(p) for p in tqdm(combos, desc="HH v2 data gen")
    )
    results = [r for r in results_raw if r is not None]
    n_filtered = len(results_raw) - len(results)
    print(f"\nFiltered: {n_filtered} ({n_filtered/len(results_raw)*100:.1f}%)")
    print(f"Valid samples: {len(results):,}")

    batch_size = 1_000
    for i in range(0, len(results), batch_size):
        chunk = results[i:i+batch_size]
        inputs  = [r[0] for r in chunk]
        outputs = [r[1] for r in chunk]
        idx = i // batch_size
        np.save(f"{data_dir}/inputs_batch_{idx}.npy", np.array(inputs, dtype=np.float32))
        np.save(f"{data_dir}/xy_batch_{idx}.npy", np.array(outputs, dtype=np.float32))

    print(f"Saved to {data_dir}/")
    print("Done!")
