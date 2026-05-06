"""Rank Lorenz test cases for trajectory-tracking hero figures."""
import os

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from lorenz_data_gen import DT, TEST_DIR
from lorenz_pipeline import LorenzMLP, N_COORD, N_STEPS


WORK_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(WORK_DIR, "results_lorenz")
BATCH_SIZE = 1024
THRESHOLDS = (0.5, 1.0, 2.0)
HOLD = 5


def first_sustained_exceedance(dist, threshold, hold=HOLD):
    above = dist > threshold
    if len(above) < hold:
        return len(above)
    windows = np.convolve(above.astype(np.int16), np.ones(hold, dtype=np.int16), mode="valid")
    hit = np.flatnonzero(windows == hold)
    return int(hit[0]) if len(hit) else len(above)


def load_models(device):
    base_model = LorenzMLP().to(device)
    prop_model = LorenzMLP().to(device)
    base_model.load_state_dict(
        torch.load(os.path.join(OUT_DIR, "best_lorenz_baseline.pth"), map_location=device, weights_only=True)
    )
    prop_model.load_state_dict(
        torch.load(os.path.join(OUT_DIR, "best_lorenz_proposed.pth"), map_location=device, weights_only=True)
    )
    base_model.eval()
    prop_model.eval()
    return base_model, prop_model


def predict_batch(model, x, scalers, device):
    x_min, x_range, y_min, y_range = scalers
    xs = ((x.astype(np.float32) - x_min) / x_range).astype(np.float32)
    with torch.no_grad():
        pred_s = model(torch.from_numpy(xs).to(device)).cpu().numpy()
    return (pred_s * y_range + y_min).reshape(len(x), N_STEPS, N_COORD)


def main():
    test_inputs = np.load(os.path.join(TEST_DIR, "test_inputs.npy"), mmap_mode="r")
    test_outputs = np.load(os.path.join(TEST_DIR, "test_xyz.npy"), mmap_mode="r")
    scal = np.load(os.path.join(OUT_DIR, "lorenz_scalers.npz"))
    scalers = (scal["x_min"], scal["x_range"], scal["y_min"], scal["y_range"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_model, prop_model = load_models(device)
    rows = []

    for start in tqdm(range(0, len(test_inputs), BATCH_SIZE), desc="rank hero candidates"):
        end = min(start + BATCH_SIZE, len(test_inputs))
        params = np.asarray(test_inputs[start:end])
        gt = np.asarray(test_outputs[start:end])
        baseline = predict_batch(base_model, params, scalers, device)
        proposed = predict_batch(prop_model, params, scalers, device)

        dist_b = np.linalg.norm(baseline - gt, axis=2)
        dist_p = np.linalg.norm(proposed - gt, axis=2)
        mse_b = np.mean((baseline - gt) ** 2, axis=(1, 2))
        mse_p = np.mean((proposed - gt) ** 2, axis=(1, 2))
        auc_b = np.trapezoid(dist_b, dx=DT, axis=1)
        auc_p = np.trapezoid(dist_p, dx=DT, axis=1)
        gap_auc = np.trapezoid(np.maximum(dist_b - dist_p, 0.0), dx=DT, axis=1)
        reverse_gap_auc = np.trapezoid(np.maximum(dist_p - dist_b, 0.0), dx=DT, axis=1)

        for local_idx in range(end - start):
            row = {
                "idx": start + local_idx,
                "sigma": float(params[local_idx, 0]),
                "rho": float(params[local_idx, 1]),
                "beta": float(params[local_idx, 2]),
                "baseline_mse": float(mse_b[local_idx]),
                "proposed_mse": float(mse_p[local_idx]),
                "mse_ratio": float(mse_p[local_idx] / max(mse_b[local_idx], 1.0e-12)),
                "baseline_mean_dist": float(np.mean(dist_b[local_idx])),
                "proposed_mean_dist": float(np.mean(dist_p[local_idx])),
                "baseline_max_dist": float(np.max(dist_b[local_idx])),
                "proposed_max_dist": float(np.max(dist_p[local_idx])),
                "auc_ratio": float(auc_p[local_idx] / max(auc_b[local_idx], 1.0e-12)),
                "gap_auc": float(gap_auc[local_idx]),
                "reverse_gap_auc": float(reverse_gap_auc[local_idx]),
            }
            for threshold in THRESHOLDS:
                hb = first_sustained_exceedance(dist_b[local_idx], threshold)
                hp = first_sustained_exceedance(dist_p[local_idx], threshold)
                key = str(threshold).replace(".", "p")
                row[f"base_exceed_{key}"] = hb
                row[f"prop_exceed_{key}"] = hp
                row[f"gain_exceed_{key}"] = hp - hb
            # A hero candidate should combine visible baseline error,
            # delayed proposed exceedance, and lower overall distance.
            row["hero_score"] = (
                1.4 * row["gap_auc"]
                - 0.9 * row["reverse_gap_auc"]
                + 0.01 * max(row["gain_exceed_1p0"], 0)
                + 0.004 * max(row["gain_exceed_0p5"], 0)
                + 0.25 * max(row["baseline_max_dist"] - row["proposed_max_dist"], 0)
            )
            rows.append(row)

    ranking = pd.DataFrame(rows)
    ranking = ranking.sort_values("hero_score", ascending=False)
    out_path = os.path.join(OUT_DIR, "lorenz_hero_candidate_ranking.csv")
    ranking.to_csv(out_path, index=False)
    print(ranking.head(25).to_string(index=False))
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
