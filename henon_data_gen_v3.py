"""
henon_data_gen_v3.py - 100만 학습 데이터 생성 (16^5 = 1,048,576 조합)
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
    return [vx, vy, -wx**2*x - 2*lam*x*y, -wy**2*y - lam*(x**2 - y**2)]

def escape_energy(wx, wy, lam):
    V1 = wy**6 / (6*lam**2)
    V2 = wx**4 * (3*wy**2 + wx**2) / (24*lam**2)
    return min(V1, V2)

def run_simulation_worker(params):
    wx, wy, lam, vx0, vy0 = params
    if vx0 == 0 and vy0 == 0: return None
    E = 0.5*(vx0**2 + vy0**2)
    if E >= escape_energy(wx, wy, lam): return None
    t_eval = np.arange(t_start, t_end + dt, dt)
    sol = solve_ivp(henon_heiles_ode, [t_start, t_end], [X0_FIXED, Y0_FIXED, vx0, vy0],
                    t_eval=t_eval, args=(wx, wy, lam), method='DOP853', rtol=1e-10, atol=1e-12)
    if sol.status != 0 or len(sol.t) < len(t_eval): return None
    if np.max(np.sqrt(sol.y[0]**2 + sol.y[1]**2)) > 10.0: return None
    return (params, np.stack([sol.y[0], sol.y[1]], axis=-1).astype(np.float32))

if __name__ == "__main__":
    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_henon_v3")
    os.makedirs(data_dir, exist_ok=True)
    # 16^5 = 1,048,576 조합
    combos = list(product(np.linspace(0.9,1.3,16), np.linspace(0.9,1.3,16),
                          np.linspace(0.5,1.1,16), np.linspace(-0.40,0.40,16),
                          np.linspace(-0.40,0.40,16)))
    print(f"Total combos: {len(combos):,}")
    results = [r for r in Parallel(n_jobs=-1)(
        delayed(run_simulation_worker)(p) for p in tqdm(combos, desc="HH v3")) if r is not None]
    print(f"Valid samples: {len(results):,}")
    for i in range(0, len(results), 1000):
        chunk = results[i:i+1000]; idx = i // 1000
        np.save(f"{data_dir}/inputs_batch_{idx}.npy", np.array([r[0] for r in chunk], dtype=np.float32))
        np.save(f"{data_dir}/xy_batch_{idx}.npy", np.array([r[1] for r in chunk], dtype=np.float32))
    print(f"Saved to {data_dir}/ Done!")
