"""
step1_henon_ftle_calc_v2.py - V2 데이터에 대한 FTLE 계산
"""
import numpy as np, glob, os
from scipy.integrate import solve_ivp
from joblib import Parallel, delayed
from tqdm import tqdm

WORK_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(WORK_DIR, "data_henon_v2")
SAVE_PATH = os.path.join(WORK_DIR, "results_henon_heiles_v2", "henon_ftle_values_v2.npy")
os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)

T, DT, EPSILON = 50.0, 0.1, 1e-5

def henon_heiles_ode(t, state, wx, wy, lam):
    x, y, vx, vy = state
    return [vx, vy, -wx**2*x - 2*lam*x*y, -wy**2*y - lam*(x**2 - y**2)]

def compute_ftle_single(params):
    wx, wy, lam, vx0, vy0 = [float(v) for v in params]
    t_eval = np.arange(0, T + DT, DT)
    sol0 = solve_ivp(henon_heiles_ode, [0, T], [0,0,vx0,vy0],
                     t_eval=t_eval, args=(wx,wy,lam), method='DOP853', rtol=1e-10, atol=1e-12)
    sol_p = solve_ivp(henon_heiles_ode, [0, T], [0,0,vx0+EPSILON,vy0],
                      t_eval=t_eval, args=(wx,wy,lam), method='DOP853', rtol=1e-10, atol=1e-12)
    if sol0.status != 0 or sol_p.status != 0:
        return 0.0
    n = min(len(sol0.t), len(sol_p.t))
    d = sum((sol_p.y[k,:n] - sol0.y[k,:n])**2 for k in range(4))
    max_dist = np.max(np.sqrt(d))
    if max_dist <= EPSILON:
        return 0.0
    return max(0.0, (1.0/T) * np.log(max_dist / EPSILON))

if __name__ == "__main__":
    input_files = sorted(glob.glob(os.path.join(DATA_DIR, "inputs_batch_*.npy")))
    all_inputs = np.concatenate([np.load(f) for f in input_files], axis=0)
    print(f"Total samples: {len(all_inputs):,}")
    print("Computing FTLE (parallel)...")
    ftle_values = Parallel(n_jobs=-1)(
        delayed(compute_ftle_single)(p) for p in tqdm(all_inputs, desc="FTLE calc v2")
    )
    ftle_arr = np.array(ftle_values, dtype=np.float32)
    np.save(SAVE_PATH, ftle_arr)
    print(f"FTLE saved: {SAVE_PATH}")
    print(f"  Shape: {ftle_arr.shape}, Mean: {ftle_arr.mean():.6f}, Max: {ftle_arr.max():.6f}")
    print(f"  Nonzero: {(ftle_arr > 0).sum():,} ({(ftle_arr > 0).mean()*100:.2f}%)")
    print("Step 1 v2 Complete!")
