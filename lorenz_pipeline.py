"""Train baseline and proposed Lorenz metamodels."""
import os
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm import tqdm


SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = True

WORK_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(WORK_DIR, "data_lorenz")
TEST_DIR = os.path.join(WORK_DIR, "data_lorenz_test")
OUT_DIR = os.path.join(WORK_DIR, "results_lorenz")
os.makedirs(OUT_DIR, exist_ok=True)

N_STEPS = 501
N_COORD = 3
OUT_DIM = N_STEPS * N_COORD
BATCH_SIZE = 4096
SCAN_CHUNK = 4096
ALPHA_FTLE = 0.6
BETA_TIME = 1.2
FOCAL_GAMMA = 0.5
TIME_WEIGHT_START = 300
BL_EPOCHS, BL_PATIENCE, BL_LR = 60, 8, 1e-3
PR_EPOCHS, PR_PATIENCE, PR_LR = 40, 6, 1e-4

BL_SAVE = os.path.join(OUT_DIR, "best_lorenz_baseline.pth")
PR_SAVE = os.path.join(OUT_DIR, "best_lorenz_proposed.pth")
SCALER_SAVE = os.path.join(OUT_DIR, "lorenz_scalers.npz")
FTLE_PATH = os.path.join(OUT_DIR, "lorenz_ftle_values.npy")


class LorenzMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, OUT_DIM),
        )

    def forward(self, x):
        return self.net(x)


class LorenzDataset(Dataset):
    def __init__(self, inputs, outputs, indices, x_min, x_range, y_min, y_range):
        self.inputs = inputs
        self.outputs = outputs
        self.indices = np.asarray(indices, dtype=np.int64)
        self.x_min = x_min.astype(np.float32)
        self.x_range = np.maximum(x_range.astype(np.float32), 1e-12)
        self.y_min = y_min.astype(np.float32)
        self.y_range = np.maximum(y_range.astype(np.float32), 1e-12)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        idx = int(self.indices[item])
        x = np.asarray(self.inputs[idx], dtype=np.float32)
        y_raw = np.asarray(self.outputs[idx], dtype=np.float32).reshape(-1)
        x_scaled = (x - self.x_min) / self.x_range
        y_scaled = (y_raw - self.y_min) / self.y_range
        return (
            torch.from_numpy(x_scaled.copy()).float(),
            torch.from_numpy(y_scaled.copy()).float(),
            torch.from_numpy(y_raw.copy()).float(),
        )


def compute_y_scaler(outputs):
    y_min = np.full(OUT_DIM, np.inf, dtype=np.float32)
    y_max = np.full(OUT_DIM, -np.inf, dtype=np.float32)
    for start in tqdm(range(0, len(outputs), SCAN_CHUNK), desc="scan y scaler"):
        end = min(start + SCAN_CHUNK, len(outputs))
        chunk = np.asarray(outputs[start:end]).reshape(end - start, OUT_DIM)
        y_min = np.minimum(y_min, np.nanmin(chunk, axis=0))
        y_max = np.maximum(y_max, np.nanmax(chunk, axis=0))
    y_range = np.maximum(y_max - y_min, 1e-12)
    return y_min, y_range


def raw_loss(pred_scaled, y_scaled, y_min_t, y_range_t, beta_time, focal_gamma):
    pred = pred_scaled * y_range_t + y_min_t
    truth = y_scaled * y_range_t + y_min_t
    err = (pred - truth).view(-1, N_STEPS, N_COORD)
    tw = torch.ones_like(err)
    if beta_time > 1.0:
        tw[:, TIME_WEIGHT_START:, :] *= beta_time
    if focal_gamma > 0.0:
        return ((err.abs() + 1e-3).pow(focal_gamma) * err.pow(2) * tw).mean()
    return (err.pow(2) * tw).mean()


def train_model(model, train_dl, val_dl, n_train, n_val, y_min_t, y_range_t,
                beta_time, focal_gamma, lr, max_epochs, patience, save_path, device, label):
    opt = optim.Adam(model.parameters(), lr=lr)
    sched = optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=3)
    best_val = float("inf")
    wait = 0
    hist = []
    print(f"\n{'=' * 70}\n{label}\n{'=' * 70}")
    for ep in range(1, max_epochs + 1):
        model.train()
        run = 0.0
        for xs, ys, _ in tqdm(train_dl, desc=f"{label} E{ep:02d}", leave=True):
            xs = xs.to(device, non_blocking=True)
            ys = ys.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = raw_loss(model(xs), ys, y_min_t, y_range_t, beta_time, focal_gamma)
            loss.backward()
            opt.step()
            run += loss.item() * xs.size(0)
        train_loss = run / n_train

        model.eval()
        val_run = 0.0
        with torch.no_grad():
            for xs, ys, _ in val_dl:
                xs = xs.to(device, non_blocking=True)
                ys = ys.to(device, non_blocking=True)
                val_loss = raw_loss(model(xs), ys, y_min_t, y_range_t, beta_time, focal_gamma)
                val_run += val_loss.item() * xs.size(0)
        val_loss = val_run / n_val
        sched.step(val_loss)
        hist.append((ep, train_loss, val_loss))
        print(f"[{ep:02d}] train={train_loss:.6f} val={val_loss:.6f}", end="")
        if val_loss < best_val:
            best_val = val_loss
            wait = 0
            torch.save(model.state_dict(), save_path)
            print(" *")
        else:
            wait += 1
            print()
            if wait >= patience:
                print(f"Early stop at epoch {ep}")
                break
    return hist


def evaluate(model, inputs, outputs, x_min, x_range, y_min, y_range, device, batch_size=512):
    model.eval()
    errs = []
    with torch.no_grad():
        for start in tqdm(range(0, len(inputs), batch_size), desc="eval"):
            end = min(start + batch_size, len(inputs))
            x = (np.asarray(inputs[start:end], dtype=np.float32) - x_min) / x_range
            pred_scaled = model(torch.from_numpy(x).float().to(device)).cpu().numpy()
            pred = (pred_scaled * y_range + y_min).reshape(end - start, N_STEPS, N_COORD)
            truth = np.asarray(outputs[start:end], dtype=np.float32)
            errs.extend(((truth - pred) ** 2).mean(axis=(1, 2)).tolist())
    return np.asarray(errs, dtype=np.float64)


def compute_train_errors(model, dataset, y_min, y_range, device):
    dl = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available())
    model.eval()
    errs = []
    with torch.no_grad():
        for xs, _, y_raw in tqdm(dl, desc="train errors"):
            pred_scaled = model(xs.to(device, non_blocking=True)).cpu().numpy()
            pred = pred_scaled * y_range + y_min
            errs.extend(((y_raw.numpy() - pred) ** 2).mean(axis=1).tolist())
    return np.asarray(errs, dtype=np.float64)


def save_error_csv(path, inputs, errors):
    pd.DataFrame(
        {
            "sigma": np.asarray(inputs)[:, 0],
            "rho": np.asarray(inputs)[:, 1],
            "beta": np.asarray(inputs)[:, 2],
            "prediction_error": errors,
        }
    ).to_csv(path, index=False)
    print(f"saved {path}")


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_inputs = np.load(os.path.join(DATA_DIR, "train_inputs.npy"), mmap_mode="r")
    train_outputs = np.load(os.path.join(DATA_DIR, "train_xyz.npy"), mmap_mode="r")
    test_inputs = np.load(os.path.join(TEST_DIR, "test_inputs.npy"), mmap_mode="r")
    test_outputs = np.load(os.path.join(TEST_DIR, "test_xyz.npy"), mmap_mode="r")
    ftle = np.load(FTLE_PATH, mmap_mode="r")
    print(f"Train inputs {train_inputs.shape}, outputs {train_outputs.shape}")
    print(f"Test inputs {test_inputs.shape}, outputs {test_outputs.shape}")
    print(f"FTLE {ftle.shape}, min={float(np.min(ftle)):.6f}, mean={float(np.mean(ftle)):.6f}, max={float(np.max(ftle)):.6f}")

    if train_outputs.shape != (1_000_000, N_STEPS, N_COORD):
        raise RuntimeError(f"Unexpected train output shape: {train_outputs.shape}")
    if test_outputs.shape != (15_625, N_STEPS, N_COORD):
        raise RuntimeError(f"Unexpected test output shape: {test_outputs.shape}")
    if not np.isfinite(train_outputs[:: max(len(train_outputs) // 1000, 1)]).all():
        raise RuntimeError("Non-finite values detected in sampled train outputs")
    if not np.isfinite(test_outputs).all():
        raise RuntimeError("Non-finite values detected in test outputs")

    x_min = np.asarray(train_inputs).min(axis=0).astype(np.float32)
    x_max = np.asarray(train_inputs).max(axis=0).astype(np.float32)
    x_range = np.maximum(x_max - x_min, 1e-12).astype(np.float32)
    y_min, y_range = compute_y_scaler(train_outputs)
    np.savez(SCALER_SAVE, x_min=x_min, x_range=x_range, y_min=y_min, y_range=y_range)

    rng = np.random.default_rng(SEED)
    all_idx = np.arange(len(train_inputs), dtype=np.int64)
    rng.shuffle(all_idx)
    n_val = int(0.1 * len(all_idx))
    val_idx = all_idx[:n_val]
    train_idx = all_idx[n_val:]
    full_idx = np.arange(len(train_inputs), dtype=np.int64)

    train_ds = LorenzDataset(train_inputs, train_outputs, train_idx, x_min, x_range, y_min, y_range)
    val_ds = LorenzDataset(train_inputs, train_outputs, val_idx, x_min, x_range, y_min, y_range)
    full_ds = LorenzDataset(train_inputs, train_outputs, full_idx, x_min, x_range, y_min, y_range)
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=torch.cuda.is_available())
    val_dl = DataLoader(val_ds, batch_size=BATCH_SIZE * 2, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available())
    y_min_t = torch.from_numpy(y_min).float().to(device)
    y_range_t = torch.from_numpy(y_range).float().to(device)

    baseline = LorenzMLP().to(device)
    bl_hist = train_model(
        baseline, train_dl, val_dl, len(train_ds), len(val_ds), y_min_t, y_range_t,
        1.0, 0.0, BL_LR, BL_EPOCHS, BL_PATIENCE, BL_SAVE, device, "Baseline",
    )
    baseline.load_state_dict(torch.load(BL_SAVE, map_location=device, weights_only=True))
    base_errors = evaluate(baseline, test_inputs, test_outputs, x_min, x_range, y_min, y_range, device)
    save_error_csv(os.path.join(OUT_DIR, "Test_errors_lorenz_baseline.csv"), test_inputs, base_errors)

    train_errors = compute_train_errors(baseline, full_ds, y_min, y_range, device)
    save_error_csv(os.path.join(OUT_DIR, "Train_errors_lorenz_baseline.csv"), train_inputs, train_errors)

    ftle_arr = np.asarray(ftle, dtype=np.float64)
    err_norm = train_errors / max(float(np.max(train_errors)), 1e-12)
    ftle_norm = ftle_arr / max(float(np.max(ftle_arr)), 1e-12)
    raw_weights = ALPHA_FTLE * ftle_norm + (1.0 - ALPHA_FTLE) * err_norm
    raw_weights = raw_weights / max(float(np.mean(raw_weights)), 1e-12)
    weights = np.clip(raw_weights, 0.1, 20.0)
    np.save(os.path.join(OUT_DIR, "lorenz_sample_weights.npy"), weights.astype(np.float32))

    train_weights = torch.from_numpy(weights[train_idx].astype(np.float64))
    sampler = WeightedRandomSampler(train_weights, len(train_ds), replacement=True)
    train_w_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler, num_workers=0, pin_memory=torch.cuda.is_available())

    proposed = LorenzMLP().to(device)
    proposed.load_state_dict(torch.load(BL_SAVE, map_location=device, weights_only=True))
    pr_hist = train_model(
        proposed, train_w_dl, val_dl, len(train_ds), len(val_ds), y_min_t, y_range_t,
        BETA_TIME, FOCAL_GAMMA, PR_LR, PR_EPOCHS, PR_PATIENCE, PR_SAVE, device, "Proposed",
    )
    proposed.load_state_dict(torch.load(PR_SAVE, map_location=device, weights_only=True))
    prop_errors = evaluate(proposed, test_inputs, test_outputs, x_min, x_range, y_min, y_range, device)
    save_error_csv(os.path.join(OUT_DIR, "Test_errors_lorenz_proposed.csv"), test_inputs, prop_errors)

    pd.DataFrame(bl_hist, columns=["epoch", "train_loss", "val_loss"]).to_csv(
        os.path.join(OUT_DIR, "training_history_lorenz_baseline.csv"), index=False
    )
    pd.DataFrame(pr_hist, columns=["epoch", "train_loss", "val_loss"]).to_csv(
        os.path.join(OUT_DIR, "training_history_lorenz_proposed.csv"), index=False
    )

    rows = []
    for name, errors in [("Baseline", base_errors), ("Proposed", prop_errors)]:
        rows.append(
            {
                "Model": name,
                "Mean MSE": errors.mean(),
                "Median": np.median(errors),
                "Std": errors.std(),
                "p95": np.percentile(errors, 95),
                "p99": np.percentile(errors, 99),
                "Max": errors.max(),
            }
        )
    rows.append({"Model": "Proposed win rate", "Mean MSE": float((prop_errors < base_errors).mean() * 100.0)})
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "lorenz_summary.csv"), index=False)
    print(pd.DataFrame(rows))
    print("Lorenz pipeline complete.")
