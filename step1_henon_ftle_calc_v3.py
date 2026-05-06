"""step1_henon_ftle_calc_v3.py - V3(100만) 데이터 FTLE 계산"""
import numpy as np, glob, os
from scipy.integrate import solve_ivp
from joblib import Parallel, delayed
from tqdm import tqdm

WORK_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(WORK_DIR, "data_henon_v3")
SAVE_DIR = os.path.join(WORK_DIR, "results_henon_heiles_v3")
os.makedirs(SAVE_DIR, exist_ok=True)
SAVE_PATH = os.path.join(SAVE_DIR, "henon_ftle_values_v3.npy")
T, DT, EPSILON = 50.0, 0.1, 1e-5

def henon_heiles_ode(t, state, wx, wy, lam):
    x, y, vx, vy = state
    return [vx, vy, -wx**2*x - 2*lam*x*y, -wy**2*y - lam*(x**2 - y**2)]

def compute_ftle_single(params):
    wx, wy, lam, vx0, vy0 = [float(v) for v in params]
    t_eval = np.arange(0, T+DT, DT)
    sol0 = solve_ivp(henon_heiles_ode, [0,T], [0,0,vx0,vy0], t_eval=t_eval, args=(wx,wy,lam), method='DOP853', rtol=1e-10, atol=1e-12)
    sol_p = solve_ivp(henon_heiles_ode, [0,T], [0,0,vx0+EPSILON,vy0], t_eval=t_eval, args=(wx,wy,lam), method='DOP853', rtol=1e-10, atol=1e-12)
    if sol0.status != 0 or sol_p.status != 0: return 0.0
    n = min(len(sol0.t), len(sol_p.t))
    max_dist = np.max(np.sqrt(sum((sol_p.y[k,:n]-sol0.y[k,:n])**2 for k in range(4))))
    return max(0.0, (1.0/T)*np.log(max_dist/EPSILON)) if max_dist > EPSILON else 0.0

if __name__ == "__main__":
    all_inputs = np.concatenate([np.load(f) for f in sorted(glob.glob(os.path.join(DATA_DIR, "inputs_batch_*.npy")))], axis=0)
    print(f"Total samples: {len(all_inputs):,}")
    ftle_arr = np.array(Parallel(n_jobs=-1)(delayed(compute_ftle_single)(p) for p in tqdm(all_inputs, desc="FTLE v3")), dtype=np.float32)
    np.save(SAVE_PATH, ftle_arr)
    print(f"FTLE saved: {SAVE_PATH}, Mean={ftle_arr.mean():.6f}, Max={ftle_arr.max():.6f}")
