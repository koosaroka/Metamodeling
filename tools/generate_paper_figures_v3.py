"""Regenerate paper-ready representative figures from local model artifacts."""
import os
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
import torch
import torch.nn as nn


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def find_paper_dir():
    for name in os.listdir(ROOT):
        path = os.path.join(ROOT, name)
        if os.path.isdir(path) and os.path.exists(os.path.join(path, "full_paper_draft_v3.md")):
            return path
    raise FileNotFoundError("Could not locate the manuscript directory containing full_paper_draft_v3.md")


PAPER_DIR = find_paper_dir()


class DoublePendulumMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(6, 256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.Linear(1024, 2004),
        )

    def forward(self, x):
        return self.net(x)


def load_state(path, device):
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


def double_pendulum_ode(t, y, l1, l2, m1, m2):
    theta1, theta2, omega1, omega2 = y
    g = 9.81
    delta = theta1 - theta2
    s_delta = np.sin(delta)
    c_delta = np.cos(delta)
    den = m1 + m2 * s_delta**2
    domega1 = (
        m2 * g * np.sin(theta2) * c_delta
        - m2 * s_delta * (l1 * omega1**2 * c_delta + l2 * omega2**2)
        - (m1 + m2) * g * np.sin(theta1)
    ) / (l1 * den)
    domega2 = (
        (m1 + m2)
        * (l1 * omega1**2 * s_delta - g * np.sin(theta2) + g * np.sin(theta1) * c_delta)
        + m2 * l2 * omega2**2 * s_delta * c_delta
    ) / (l2 * den)
    return [omega1, omega2, domega1, domega2]


def simulate_double_pendulum(params):
    l1, l2, m1, m2, w1, w2 = params
    t_eval = np.arange(0.0, 5.0 + 0.01, 0.01)
    y0 = [1.6, 1.6, w1, w2]
    sol = solve_ivp(
        double_pendulum_ode,
        [0.0, 5.0],
        y0,
        t_eval=t_eval,
        args=(l1, l2, m1, m2),
        rtol=1.0e-9,
        atol=1.0e-9,
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    th1, th2 = sol.y[0], sol.y[1]
    x1 = l1 * np.sin(th1)
    y1 = -l1 * np.cos(th1)
    x2 = x1 + l2 * np.sin(th2)
    y2 = y1 - l2 * np.cos(th2)
    return np.stack([x1, y1, x2, y2], axis=-1)


def predict_double_pendulum(model, params, x_scaler, y_scaler, device):
    x = x_scaler.transform(np.asarray(params, dtype=np.float32).reshape(1, -1))
    with torch.no_grad():
        pred_scaled = model(torch.tensor(x, dtype=torch.float32, device=device))
    pred = y_scaler.inverse_transform(pred_scaled.cpu().numpy())
    return pred.reshape(501, 4)


def save_double_pendulum_figure(device):
    results_dir = os.path.join(ROOT, "results_double_pendulum")
    scalers = joblib.load(os.path.join(results_dir, "scalers_baseline.pkl"))
    x_scaler, y_scaler = scalers["x"], scalers["y"]

    baseline = DoublePendulumMLP().to(device)
    baseline.load_state_dict(load_state(os.path.join(results_dir, "best_xy_scaled_baseline.pth"), device))
    baseline.eval()

    proposed = DoublePendulumMLP().to(device)
    proposed.load_state_dict(load_state(os.path.join(results_dir, "best_ftle_time_focal_no_rod.pth"), device))
    proposed.eval()

    sample_idx = 381
    df_baseline = pd.read_csv(os.path.join(results_dir, "Test_errors_xy_baseline.csv"))
    df_proposed = pd.read_csv(os.path.join(results_dir, "Test_errors_xy_ftle_time_focal_no_rod.csv"))
    input_cols = ["L1", "L2", "m1", "m2", "omega1_0", "omega2_0"]
    params = df_baseline.iloc[sample_idx][input_cols].values.astype(float)
    err_baseline = float(df_baseline.loc[sample_idx, "prediction_error"])
    err_proposed = float(df_proposed.loc[sample_idx, "prediction_error"])

    gt = simulate_double_pendulum(params)
    pred_baseline = predict_double_pendulum(baseline, params, x_scaler, y_scaler, device)
    pred_proposed = predict_double_pendulum(proposed, params, x_scaler, y_scaler, device)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(gt[:, 2], gt[:, 3], "--", color="#7f7f7f", linewidth=2.0, label="Ground truth")
    ax.plot(pred_baseline[:, 2], pred_baseline[:, 3], "-", color="#ff7f0e", linewidth=1.8, label="Baseline")
    ax.plot(pred_proposed[:, 2], pred_proposed[:, 3], "-", color="#1f77b4", linewidth=1.8, label="Proposed model")
    ax.set_xlabel("x position")
    ax.set_ylabel("y position")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)
    fig.tight_layout()

    out_path = os.path.join(PAPER_DIR, "fig5_double_pendulum_representative_trajectory.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return {
        "path": out_path,
        "sample_idx": sample_idx,
        "baseline_error": err_baseline,
        "proposed_error": err_proposed,
    }


def save_lorenz_figure(device):
    sys.path.insert(0, ROOT)
    from lorenz_data_gen import DT
    from lorenz_hero_animation import load_predictions

    sample_idx = 10624
    _, gt, baseline, proposed = load_predictions(sample_idx)
    t = np.arange(len(gt), dtype=np.float32) * DT
    dist_baseline = np.linalg.norm(baseline - gt, axis=1)
    dist_proposed = np.linalg.norm(proposed - gt, axis=1)
    mse_baseline = float(np.mean((baseline - gt) ** 2))
    mse_proposed = float(np.mean((proposed - gt) ** 2))

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(t, dist_baseline, color="#ff7f0e", linewidth=1.8, label="Baseline")
    ax.plot(t, dist_proposed, color="#1f77b4", linewidth=1.8, label="Proposed model")
    ax.set_xlabel("t")
    ax.set_ylabel("tracking distance")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    out_path = os.path.join(PAPER_DIR, "fig8_lorenz_representative_tracking_distance.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return {
        "path": out_path,
        "sample_idx": sample_idx,
        "baseline_mse": mse_baseline,
        "proposed_mse": mse_proposed,
        "baseline_mean_distance": float(dist_baseline.mean()),
        "proposed_mean_distance": float(dist_proposed.mean()),
    }


def main():
    os.makedirs(PAPER_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}")
    for result in (save_double_pendulum_figure(device), save_lorenz_figure(device)):
        print(result)


if __name__ == "__main__":
    main()
