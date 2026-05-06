"""Compute FTLE-like finite-time sensitivity values for Lorenz train data."""
import os

import numpy as np
from tqdm import tqdm

from lorenz_data_gen import CHUNK_SIZE, DATA_DIR, DT, IC, N_STEPS, lorenz_rhs


WORK_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(WORK_DIR, "results_lorenz")
os.makedirs(OUT_DIR, exist_ok=True)
EPSILON = np.float32(1e-6)
T_END = np.float32((N_STEPS - 1) * DT)


def integrate_ftle(params):
    params = params.astype(np.float32, copy=False)
    n = len(params)
    state = np.repeat(IC.reshape(1, 3), n, axis=0)
    pert = state.copy()
    pert[:, 0] += EPSILON
    max_dist = np.full(n, EPSILON, dtype=np.float32)
    h = np.float32(DT)
    for _ in range(1, N_STEPS):
        k1 = lorenz_rhs(state, params)
        k2 = lorenz_rhs(state + 0.5 * h * k1, params)
        k3 = lorenz_rhs(state + 0.5 * h * k2, params)
        k4 = lorenz_rhs(state + h * k3, params)
        state = state + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        p1 = lorenz_rhs(pert, params)
        p2 = lorenz_rhs(pert + 0.5 * h * p1, params)
        p3 = lorenz_rhs(pert + 0.5 * h * p2, params)
        p4 = lorenz_rhs(pert + h * p3, params)
        pert = pert + (h / 6.0) * (p1 + 2.0 * p2 + 2.0 * p3 + p4)

        dist = np.linalg.norm(pert - state, axis=1)
        max_dist = np.maximum(max_dist, dist.astype(np.float32))
    ftle = np.log(np.maximum(max_dist / EPSILON, 1.0)) / T_END
    ftle[~np.isfinite(ftle)] = 0.0
    return ftle.astype(np.float32)


if __name__ == "__main__":
    inputs = np.load(os.path.join(DATA_DIR, "train_inputs.npy"), mmap_mode="r")
    out_path = os.path.join(OUT_DIR, "lorenz_ftle_values.npy")
    ftle_mm = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float32, shape=(len(inputs),))
    for start in tqdm(range(0, len(inputs), CHUNK_SIZE), desc="Lorenz FTLE"):
        end = min(start + CHUNK_SIZE, len(inputs))
        ftle_mm[start:end] = integrate_ftle(np.asarray(inputs[start:end]))
    ftle_mm.flush()
    arr = np.load(out_path, mmap_mode="r")
    print(
        f"FTLE saved: {out_path}, N={len(arr):,}, "
        f"min={float(np.min(arr)):.6f}, mean={float(np.mean(arr)):.6f}, "
        f"median={float(np.median(arr)):.6f}, max={float(np.max(arr)):.6f}"
    )
