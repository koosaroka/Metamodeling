"""Run a double-pendulum additive-loss fine-tuning experiment.

This is an exploratory experiment. It does not overwrite manuscript figures or
the existing proposed-model artifacts.
"""

import argparse
import glob
import os
import random
from itertools import product as iter_product

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from sklearn.model_selection import StratifiedShuffleSplit
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, Subset, WeightedRandomSampler


SEED = 42
ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(ROOT, "results_double_pendulum")
OUT_DIR = os.path.join(RESULTS_DIR, "additive_loss_experiment")

DATA_DIR = os.path.join(ROOT, "data_joblib_xy")
SCALER_PATH = os.path.join(RESULTS_DIR, "scalers_baseline.pkl")
BASELINE_PATH = os.path.join(RESULTS_DIR, "best_xy_scaled_baseline.pth")
BASELINE_ERRORS = os.path.join(RESULTS_DIR, "Test_errors_xy_baseline.csv")
TRAIN_ERROR_CSV = os.path.join(RESULTS_DIR, "prediction_errors_xy.csv")
WEIGHTS_NPY = os.path.join(RESULTS_DIR, "sample_weights_xy_ftle0.6,0.45.npy")

BATCH_SIZE = 1024
BETA_TIME = 1.2
FOCAL_GAMMA = 0.5
MAX_EPOCHS = 80
PATIENCE = 10
LR = 1e-4

MODEL_OUT = os.path.join(OUT_DIR, "best_additive_time_focal_no_rod.pth")
ERRORS_OUT = os.path.join(OUT_DIR, "Test_errors_xy_additive_time_focal_no_rod.csv")
FIG_OUT = os.path.join(OUT_DIR, "fig5_double_pendulum_additive_loss_experiment.png")
SAMPLE_IDX = 381

G = 9.81
THETA1_0 = 1.6
THETA2_0 = 1.6
T_EVAL = np.arange(0.0, 5.0 + 0.01, 0.01)
INPUT_COLS = ["L1", "L2", "m1", "m2", "omega1_0", "omega2_0"]


def seed_everything():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class DNN(nn.Module):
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


class PendulumXY(Dataset):
    def __init__(self, data_dir, x_scaler, y_scaler):
        self.inputs = sorted(glob.glob(os.path.join(data_dir, "inputs_batch_*.npy")))
        self.outputs = sorted(glob.glob(os.path.join(data_dir, "xy_batch_*.npy")))
        if not self.inputs or len(self.inputs) != len(self.outputs):
            raise FileNotFoundError("Could not find matching input/output data batches.")
        self.x_scaler = x_scaler
        self.y_scaler = y_scaler
        counts = [len(np.load(path, mmap_mode="r")) for path in self.inputs]
        self.cum = np.cumsum(counts)
        self.n = int(self.cum[-1])

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        file_idx = np.searchsorted(self.cum, idx, side="right")
        local_idx = idx if file_idx == 0 else idx - self.cum[file_idx - 1]
        x = np.load(self.inputs[file_idx], mmap_mode="r")[local_idx].reshape(1, -1)
        y = np.load(self.outputs[file_idx], mmap_mode="r")[local_idx].flatten().reshape(1, -1)
        return (
            torch.from_numpy(self.x_scaler.transform(x)[0]).float(),
            torch.from_numpy(self.y_scaler.transform(y)[0]).float(),
        )


def double_pendulum_ode(t, y, l1, l2, m1, m2):
    theta1, theta2, omega1, omega2 = y
    delta = theta1 - theta2
    s_delta = np.sin(delta)
    c_delta = np.cos(delta)
    den = m1 + m2 * s_delta**2
    domega1 = (
        m2 * G * np.sin(theta2) * c_delta
        - m2 * s_delta * (l1 * omega1**2 * c_delta + l2 * omega2**2)
        - (m1 + m2) * G * np.sin(theta1)
    ) / (l1 * den)
    domega2 = (
        (m1 + m2)
        * (l1 * omega1**2 * s_delta - G * np.sin(theta2) + G * np.sin(theta1) * c_delta)
        + m2 * l2 * omega2**2 * s_delta * c_delta
    ) / (l2 * den)
    return [omega1, omega2, domega1, domega2]


def simulate(params, strict=False):
    l1, l2, m1, m2, w1, w2 = params
    sol = solve_ivp(
        double_pendulum_ode,
        [0.0, 5.0],
        [THETA1_0, THETA2_0, w1, w2],
        t_eval=T_EVAL,
        args=(l1, l2, m1, m2),
        rtol=1e-9 if strict else 1e-3,
        atol=1e-9 if strict else 1e-6,
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    th1, th2 = sol.y[0], sol.y[1]
    x1 = l1 * np.sin(th1)
    y1 = -l1 * np.cos(th1)
    x2 = x1 + l2 * np.sin(th2)
    y2 = y1 - l2 * np.cos(th2)
    return np.stack([x1, y1, x2, y2], axis=-1)


def load_state(path, device):
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


def additive_loss(pred_scaled, target_scaled, y_scale, y_mean):
    pred = (pred_scaled * y_scale + y_mean).view(-1, 501, 4)
    target = (target_scaled * y_scale + y_mean).view(-1, 501, 4)
    err = pred - target
    mse = err.pow(2)
    tw = torch.ones_like(err)
    tw[:, 300:, :] *= BETA_TIME
    wf = (err.abs() + 1e-3).pow(FOCAL_GAMMA)
    return (mse + (tw - 1.0) * mse + (wf - 1.0) * mse).mean()


def train_additive_model(device):
    scalers = joblib.load(SCALER_PATH)
    x_scaler, y_scaler = scalers["x"], scalers["y"]
    full = PendulumXY(DATA_DIR, x_scaler, y_scaler)

    train_errors = pd.read_csv(TRAIN_ERROR_CSV, usecols=["prediction_error"])
    labels = (train_errors["prediction_error"] > train_errors["prediction_error"].quantile(0.95)).astype(int)
    train_idx, val_idx = next(
        StratifiedShuffleSplit(1, test_size=0.10, random_state=SEED).split(
            np.zeros(len(labels)), labels
        )
    )

    train_ds = Subset(full, train_idx)
    val_ds = Subset(full, val_idx)
    weights = torch.from_numpy(np.load(WEIGHTS_NPY))[train_idx]
    sampler = WeightedRandomSampler(weights, len(train_ds), replacement=True)
    train_dl = DataLoader(train_ds, BATCH_SIZE, sampler=sampler)
    val_dl = DataLoader(val_ds, BATCH_SIZE * 2, shuffle=False)

    y_scale = torch.tensor(y_scaler.scale_, dtype=torch.float32, device=device)
    y_mean = torch.tensor(y_scaler.mean_, dtype=torch.float32, device=device)

    model = DNN().to(device)
    model.load_state_dict(load_state(BASELINE_PATH, device))
    opt = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(opt, "min", factor=0.5, patience=3)

    best_val = float("inf")
    wait = 0
    print(f"Train: {len(train_ds):,} | Val: {len(val_ds):,}")
    print(f"Loss: mse + (tw - 1) * mse + (wf - 1) * mse")

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        train_sum = 0.0
        for xs, ys in tqdm(train_dl, desc=f"E{epoch:02d}[train]", leave=False):
            xs = xs.to(device)
            ys = ys.to(device)
            opt.zero_grad()
            loss = additive_loss(model(xs), ys, y_scale, y_mean)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite train loss at epoch {epoch}")
            loss.backward()
            opt.step()
            train_sum += float(loss.item()) * xs.size(0)
        train_loss = train_sum / len(train_ds)

        model.eval()
        val_sum = 0.0
        with torch.no_grad():
            for xs, ys in val_dl:
                xs = xs.to(device)
                ys = ys.to(device)
                loss = additive_loss(model(xs), ys, y_scale, y_mean)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite val loss at epoch {epoch}")
                val_sum += float(loss.item()) * xs.size(0)
        val_loss = val_sum / len(val_ds)
        scheduler.step(val_loss)

        print(f"[{epoch:02d}] Train={train_loss:.6f} Val={val_loss:.6f}", end="")
        if val_loss < best_val:
            best_val = val_loss
            wait = 0
            torch.save(model.state_dict(), MODEL_OUT)
            print(f" saved -> {MODEL_OUT}")
        else:
            wait += 1
            print()
            if wait >= PATIENCE:
                print(f"Early stop at epoch {epoch}")
                break

    model.load_state_dict(load_state(MODEL_OUT, device))
    model.eval()
    return model, x_scaler, y_scaler, best_val


def load_existing_additive_model(device):
    if not os.path.exists(MODEL_OUT):
        raise FileNotFoundError(f"Missing checkpoint for --skip-train: {MODEL_OUT}")
    scalers = joblib.load(SCALER_PATH)
    x_scaler, y_scaler = scalers["x"], scalers["y"]
    model = DNN().to(device)
    model.load_state_dict(load_state(MODEL_OUT, device))
    model.eval()
    return model, x_scaler, y_scaler


def predict(model, params, x_scaler, y_scaler, device):
    x = x_scaler.transform(np.asarray(params, dtype=np.float32).reshape(1, -1))
    with torch.no_grad():
        pred_scaled = model(torch.tensor(x, dtype=torch.float32, device=device))
    pred = y_scaler.inverse_transform(pred_scaled.cpu().numpy())
    return pred.reshape(501, 4)


def evaluate_model(model, x_scaler, y_scaler, device):
    l1v = np.linspace(1.1, 3.1, 5)
    l2v = np.linspace(3.1, 5.1, 5)
    m1v = np.linspace(1.1, 4.1, 5)
    m2v = np.linspace(0.6, 3.1, 5)
    w1v = np.linspace(0.01, 0.11, 5)
    w2v = np.linspace(0.31, 0.51, 5)
    records = []

    model.eval()
    with torch.no_grad():
        for params in tqdm(list(iter_product(l1v, l2v, m1v, m2v, w1v, w2v)), desc="Evaluating"):
            gt = simulate(params, strict=False)
            pred = predict(model, params, x_scaler, y_scaler, device)
            records.append(
                {
                    "L1": params[0],
                    "L2": params[1],
                    "m1": params[2],
                    "m2": params[3],
                    "omega1_0": params[4],
                    "omega2_0": params[5],
                    "prediction_error": float(np.mean((gt - pred) ** 2)),
                }
            )
    df = pd.DataFrame(records)
    df.to_csv(ERRORS_OUT, index=False)
    print(f"Saved errors -> {ERRORS_OUT}")
    return df


def metric_dict(errors):
    return {
        "mean": float(np.mean(errors)),
        "median": float(np.median(errors)),
        "std": float(np.std(errors)),
        "p95": float(np.percentile(errors, 95)),
        "p99": float(np.percentile(errors, 99)),
        "max": float(np.max(errors)),
        ">0.24_%": float(np.mean(errors > 0.24) * 100.0),
        ">0.50_%": float(np.mean(errors > 0.50) * 100.0),
        ">1.00_%": float(np.mean(errors > 1.00) * 100.0),
    }


def print_metrics(label, errors):
    metrics = metric_dict(errors)
    print(f"\n{label}")
    for key, value in metrics.items():
        print(f"  {key:>8}: {value:.6f}")
    return metrics


def save_figure(model, x_scaler, y_scaler, device, additive_df):
    baseline = DNN().to(device)
    baseline.load_state_dict(load_state(BASELINE_PATH, device))
    baseline.eval()

    baseline_df = pd.read_csv(BASELINE_ERRORS)
    params = baseline_df.iloc[SAMPLE_IDX][INPUT_COLS].values.astype(float)
    gt = simulate(params, strict=True)
    pred_baseline = predict(baseline, params, x_scaler, y_scaler, device)
    pred_additive = predict(model, params, x_scaler, y_scaler, device)
    baseline_err = float(baseline_df.loc[SAMPLE_IDX, "prediction_error"])
    additive_err = float(additive_df.loc[SAMPLE_IDX, "prediction_error"])

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(gt[:, 2], gt[:, 3], "--", color="#7f7f7f", linewidth=2.0, label="Ground truth")
    ax.plot(pred_baseline[:, 2], pred_baseline[:, 3], "-", color="#ff7f0e", linewidth=1.8, label="Baseline")
    ax.plot(
        pred_additive[:, 2],
        pred_additive[:, 3],
        "-",
        color="#1f77b4",
        linewidth=1.8,
        label="Additive-loss model",
    )
    ax.set_title(
        f"Additive loss experiment, sample #{SAMPLE_IDX}\n"
        f"Baseline MSE={baseline_err:.4f}, Additive MSE={additive_err:.4f}"
    )
    ax.set_xlabel("x position")
    ax.set_ylabel("y position")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG_OUT, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure -> {FIG_OUT}")


def verify_outputs():
    manuscript_fig = os.path.join(ROOT, "논문작성", "fig5_double_pendulum_representative_trajectory.png")
    for path in (MODEL_OUT, ERRORS_OUT, FIG_OUT):
        size = os.path.getsize(path)
        print(f"Verified output: {path} ({size:,} bytes)")
    print(f"Manuscript fig preserved: {manuscript_fig} ({os.path.getsize(manuscript_fig):,} bytes)")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="Load the saved additive checkpoint and only run evaluation/figure generation.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    seed_everything()
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Output dir: {OUT_DIR}")

    if args.skip_train:
        model, x_scaler, y_scaler = load_existing_additive_model(device)
        best_val = None
        print(f"Loaded existing checkpoint -> {MODEL_OUT}")
    else:
        model, x_scaler, y_scaler, best_val = train_additive_model(device)
    additive_df = evaluate_model(model, x_scaler, y_scaler, device)

    baseline_df = pd.read_csv(BASELINE_ERRORS)
    base_metrics = print_metrics("Baseline test metrics", baseline_df["prediction_error"].to_numpy())
    additive_metrics = print_metrics("Additive-loss test metrics", additive_df["prediction_error"].to_numpy())

    comparison = pd.DataFrame([base_metrics, additive_metrics], index=["baseline", "additive_loss"])
    comparison_path = os.path.join(OUT_DIR, "metrics_comparison.csv")
    comparison.to_csv(comparison_path)
    if best_val is not None:
        print(f"\nBest validation loss: {best_val:.6f}")
    else:
        print("\nBest validation loss: not available in --skip-train mode")
    print(f"Saved metrics -> {comparison_path}")

    save_figure(model, x_scaler, y_scaler, device, additive_df)
    verify_outputs()


if __name__ == "__main__":
    main()
