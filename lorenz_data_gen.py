"""Generate Lorenz benchmark data for trajectory metamodeling.

Inputs are the three Lorenz design parameters (sigma, rho, beta). The initial
condition is fixed at (1, 1, 1). Outputs are full xyz trajectories.
"""
import os
from itertools import product

import numpy as np
from numpy.lib.format import open_memmap
from tqdm import tqdm


WORK_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(WORK_DIR, "data_lorenz")
TEST_DIR = os.path.join(WORK_DIR, "data_lorenz_test")

SIGMA_RANGE = (8.0, 12.0)
RHO_RANGE = (24.0, 32.0)
BETA_RANGE = (2.4, 3.0)
IC = np.array([1.0, 1.0, 1.0], dtype=np.float32)
T_END = 10.0
DT = 0.02
N_STEPS = int(round(T_END / DT)) + 1
CHUNK_SIZE = 4096


def lorenz_rhs(state, params):
    sigma = params[:, 0]
    rho = params[:, 1]
    beta = params[:, 2]
    x = state[:, 0]
    y = state[:, 1]
    z = state[:, 2]
    out = np.empty_like(state)
    out[:, 0] = sigma * (y - x)
    out[:, 1] = x * (rho - z) - y
    out[:, 2] = x * y - beta * z
    return out


def integrate_lorenz(params):
    params = params.astype(np.float32, copy=False)
    n = len(params)
    traj = np.empty((n, N_STEPS, 3), dtype=np.float32)
    state = np.repeat(IC.reshape(1, 3), n, axis=0)
    traj[:, 0, :] = state
    h = np.float32(DT)
    for k in range(1, N_STEPS):
        k1 = lorenz_rhs(state, params)
        k2 = lorenz_rhs(state + 0.5 * h * k1, params)
        k3 = lorenz_rhs(state + 0.5 * h * k2, params)
        k4 = lorenz_rhs(state + h * k3, params)
        state = state + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        traj[:, k, :] = state
    return traj


def make_grid(n_per_axis):
    sigma = np.linspace(*SIGMA_RANGE, n_per_axis, dtype=np.float32)
    rho = np.linspace(*RHO_RANGE, n_per_axis, dtype=np.float32)
    beta = np.linspace(*BETA_RANGE, n_per_axis, dtype=np.float32)
    grid = np.array(list(product(sigma, rho, beta)), dtype=np.float32)
    return grid


def make_midpoint_test_grid(n_train_axis=100, n_test_axis=25):
    axes = []
    for lo, hi in [SIGMA_RANGE, RHO_RANGE, BETA_RANGE]:
        train_axis = np.linspace(lo, hi, n_train_axis, dtype=np.float32)
        mids = ((train_axis[:-1] + train_axis[1:]) / 2.0).astype(np.float32)
        pick = np.linspace(0, len(mids) - 1, n_test_axis, dtype=int)
        axes.append(mids[pick])
    return np.array(list(product(*axes)), dtype=np.float32)


def write_dataset(params, out_dir, input_name, traj_name):
    os.makedirs(out_dir, exist_ok=True)
    n = len(params)
    in_path = os.path.join(out_dir, input_name)
    traj_path = os.path.join(out_dir, traj_name)
    np.save(in_path, params.astype(np.float32))
    traj_mm = open_memmap(traj_path, mode="w+", dtype=np.float32, shape=(n, N_STEPS, 3))
    bad_count = 0
    for start in tqdm(range(0, n, CHUNK_SIZE), desc=f"integrate {traj_name}"):
        end = min(start + CHUNK_SIZE, n)
        traj = integrate_lorenz(params[start:end])
        bad = ~np.isfinite(traj).all(axis=(1, 2))
        bad_count += int(bad.sum())
        if bad.any():
            traj[bad] = np.nan
        traj_mm[start:end] = traj
    traj_mm.flush()
    print(f"{traj_name}: inputs={params.shape}, outputs={(n, N_STEPS, 3)}, nonfinite={bad_count}")


if __name__ == "__main__":
    train_params = make_grid(100)
    test_params = make_midpoint_test_grid(100, 25)

    write_dataset(train_params, DATA_DIR, "train_inputs.npy", "train_xyz.npy")
    write_dataset(test_params, TEST_DIR, "test_inputs.npy", "test_xyz.npy")
    print("Lorenz data generation complete.")
