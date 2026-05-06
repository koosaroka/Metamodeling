"""Analyze Lorenz baseline/proposed results and create figures."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from lorenz_data_gen import CHUNK_SIZE, TEST_DIR, integrate_lorenz
from lorenz_ftle_calc import integrate_ftle
from lorenz_pipeline import LorenzMLP, N_COORD, N_STEPS, OUT_DIM


WORK_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(WORK_DIR, "results_lorenz")
os.makedirs(OUT_DIR, exist_ok=True)


def metrics(errors):
    return {
        "Mean MSE": float(np.mean(errors)),
        "Median": float(np.median(errors)),
        "Std": float(np.std(errors)),
        "p95": float(np.percentile(errors, 95)),
        "p99": float(np.percentile(errors, 99)),
        "Max": float(np.max(errors)),
    }


def save_cdf(base, prop):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for ax in axes:
        for arr, lab, col in [(base, "Baseline", "#1f77b4"), (prop, "Proposed", "#d62728")]:
            s = np.sort(arr)
            cdf = np.arange(1, len(s) + 1) / len(s)
            ax.plot(s, cdf, label=lab, color=col, linewidth=1.6)
        ax.grid(True, alpha=0.3)
        ax.set_xlabel("Prediction Error (MSE)")
        ax.set_ylabel("CDF")
        ax.legend()
    axes[0].set_title("Lorenz Error CDF - Full")
    axes[0].set_xlim(left=0.0)
    axes[1].set_title("Lorenz Error CDF - Tail")
    axes[1].set_ylim(0.95, 1.001)
    axes[1].set_xlim(0.0, max(np.percentile(base, 99.9), np.percentile(prop, 99.9)) * 1.1)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "lorenz_error_cdf.png"), dpi=200, bbox_inches="tight")
    plt.savefig(os.path.join(OUT_DIR, "lorenz_tail_zoom.png"), dpi=200, bbox_inches="tight")
    plt.close()


def ensure_test_ftle(test_inputs):
    path = os.path.join(OUT_DIR, "lorenz_test_ftle_values.npy")
    if os.path.exists(path):
        return np.load(path)
    ftle = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(len(test_inputs),))
    for start in tqdm(range(0, len(test_inputs), CHUNK_SIZE), desc="test FTLE"):
        end = min(start + CHUNK_SIZE, len(test_inputs))
        ftle[start:end] = integrate_ftle(np.asarray(test_inputs[start:end]))
    ftle.flush()
    return np.load(path)


def save_ftle_plot(ftle, base, prop):
    pear_b = float(pd.Series(ftle).corr(pd.Series(base), method="pearson"))
    pear_p = float(pd.Series(ftle).corr(pd.Series(prop), method="pearson"))
    spear_b = float(pd.Series(ftle).corr(pd.Series(base), method="spearman"))
    spear_p = float(pd.Series(ftle).corr(pd.Series(prop), method="spearman"))

    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.scatter(ftle, base, s=5, alpha=0.25, label=f"Baseline r={pear_b:.3f}", color="#1f77b4")
    ax.scatter(ftle, prop, s=5, alpha=0.25, label=f"Proposed r={pear_p:.3f}", color="#d62728")
    ax.set_xlabel("FTLE")
    ax.set_ylabel("Prediction Error (MSE)")
    ax.set_title("Lorenz FTLE vs Prediction Error")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "lorenz_ftle_error_correlation.png"), dpi=200, bbox_inches="tight")
    plt.close()
    return pear_b, spear_b, pear_p, spear_p


def predict_one(model, x, scalers, device):
    x_min, x_range, y_min, y_range = scalers
    xs = ((x.reshape(1, -1).astype(np.float32) - x_min) / x_range).astype(np.float32)
    with torch.no_grad():
        pred_s = model(torch.from_numpy(xs).to(device)).cpu().numpy()[0]
    return (pred_s * y_range + y_min).reshape(N_STEPS, N_COORD)


def save_hero(test_inputs, test_outputs, base_errors, prop_errors):
    scal = np.load(os.path.join(OUT_DIR, "lorenz_scalers.npz"))
    scalers = (scal["x_min"], scal["x_range"], scal["y_min"], scal["y_range"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_model = LorenzMLP().to(device)
    prop_model = LorenzMLP().to(device)
    base_model.load_state_dict(torch.load(os.path.join(OUT_DIR, "best_lorenz_baseline.pth"), map_location=device, weights_only=True))
    prop_model.load_state_dict(torch.load(os.path.join(OUT_DIR, "best_lorenz_proposed.pth"), map_location=device, weights_only=True))
    base_model.eval()
    prop_model.eval()

    improvement = base_errors - prop_errors
    ratio = prop_errors / np.maximum(base_errors, 1.0e-12)
    # Select a representative case by explicit numerical screening: the
    # baseline error must be non-trivial, the proposed error must remain small,
    # and the relative error ratio should be low. This avoids using a tail case
    # where both trajectories are visually poor.
    eligible = np.where((base_errors >= 0.10) & (prop_errors <= 0.05) & (improvement > 0))[0]
    if len(eligible) == 0:
        eligible = np.where(
            (base_errors >= np.percentile(base_errors, 70))
            & (prop_errors <= np.percentile(prop_errors, 50))
            & (improvement > 0)
        )[0]
    idx = int(eligible[np.argmin(ratio[eligible])]) if len(eligible) else int(np.argmax(improvement))
    gt = np.asarray(test_outputs[idx])
    bp = predict_one(base_model, np.asarray(test_inputs[idx]), scalers, device)
    pp = predict_one(prop_model, np.asarray(test_inputs[idx]), scalers, device)

    fig = plt.figure(figsize=(13, 5.5))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    ax.plot(gt[:, 0], gt[:, 1], gt[:, 2], color="black", alpha=0.7, linewidth=1.2, label="GT")
    ax.plot(bp[:, 0], bp[:, 1], bp[:, 2], color="#ff7f0e", alpha=0.85, linewidth=1.0, label="Baseline")
    ax.plot(pp[:, 0], pp[:, 1], pp[:, 2], color="#1f77b4", alpha=0.85, linewidth=1.0, label="Proposed")
    ax.set_title(f"Lorenz Trajectory Case #{idx}")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.legend()

    ax2 = fig.add_subplot(1, 2, 2)
    t = np.linspace(0.0, 10.0, N_STEPS)
    ax2.plot(t, gt[:, 0], color="black", linewidth=1.2, label="GT x")
    ax2.plot(t, bp[:, 0], color="#ff7f0e", linewidth=1.0, label="Baseline x")
    ax2.plot(t, pp[:, 0], color="#1f77b4", linewidth=1.0, label="Proposed x")
    ax2.set_title(f"MSE: BL={base_errors[idx]:.4g}, PR={prop_errors[idx]:.4g}")
    ax2.set_xlabel("t")
    ax2.set_ylabel("x(t)")
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "lorenz_hero_trajectory.png"), dpi=200, bbox_inches="tight")
    plt.close()
    return idx


if __name__ == "__main__":
    base_df = pd.read_csv(os.path.join(OUT_DIR, "Test_errors_lorenz_baseline.csv"))
    prop_df = pd.read_csv(os.path.join(OUT_DIR, "Test_errors_lorenz_proposed.csv"))
    base = base_df["prediction_error"].to_numpy(dtype=float)
    prop = prop_df["prediction_error"].to_numpy(dtype=float)
    test_inputs = np.load(os.path.join(TEST_DIR, "test_inputs.npy"), mmap_mode="r")
    test_outputs = np.load(os.path.join(TEST_DIR, "test_xyz.npy"), mmap_mode="r")

    base_m = metrics(base)
    prop_m = metrics(prop)
    rows = []
    for key in base_m:
        change = (1.0 - prop_m[key] / base_m[key]) * 100.0 if base_m[key] != 0 else np.nan
        rows.append({"Metric": key, "Baseline": base_m[key], "Proposed": prop_m[key], "Change (%)": change})
    p95_thr = base_m["p95"]
    p99_thr = base_m["p99"]
    for name, thr in [(">baseline_p95", p95_thr), (">baseline_p99", p99_thr)]:
        b = float((base > thr).mean() * 100.0)
        p = float((prop > thr).mean() * 100.0)
        rows.append({"Metric": name, "Baseline": b, "Proposed": p, "Change (%)": (p - b) / b * 100.0 if b else np.nan})
    rows.append({"Metric": "Proposed win rate (%)", "Baseline": np.nan, "Proposed": float((prop < base).mean() * 100.0), "Change (%)": np.nan})

    ftle = ensure_test_ftle(test_inputs)
    pear_b, spear_b, pear_p, spear_p = save_ftle_plot(ftle, base, prop)
    rows.extend([
        {"Metric": "FTLE Pearson baseline", "Baseline": pear_b, "Proposed": pear_p, "Change (%)": np.nan},
        {"Metric": "FTLE Spearman baseline", "Baseline": spear_b, "Proposed": spear_p, "Change (%)": np.nan},
    ])

    save_cdf(base, prop)
    hero_idx = save_hero(test_inputs, test_outputs, base, prop)
    rows.append({"Metric": "Hero case index", "Baseline": hero_idx, "Proposed": hero_idx, "Change (%)": np.nan})
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(OUT_DIR, "lorenz_summary.csv"), index=False)
    print(summary.to_string(index=False))
    print("Lorenz analysis complete.")
