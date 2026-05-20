import os
import sys

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from lorenz_pipeline import LorenzMLP, N_COORD, N_STEPS

DP_OUT = os.path.join(ROOT, "results_double_pendulum")
LORENZ_OUT = os.path.join(ROOT, "results_lorenz")


class DoublePendulumDNN(nn.Module):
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


def summarize(samples):
    return {
        "Mean": float(np.mean(samples)),
        "Median": float(np.median(samples)),
        "Std": float(np.std(samples)),
        "p95": float(np.percentile(samples, 95)),
        "p99": float(np.percentile(samples, 99)),
        "Max": float(np.max(samples)),
    }


def percent_change(base, prop):
    return (1.0 - prop / base) * 100.0 if base != 0 else np.nan


def load_batched_npys(folder, prefix):
    paths = []
    for name in os.listdir(folder):
        if name.startswith(prefix) and name.endswith(".npy"):
            stem = name[len(prefix) : -4]
            paths.append((int(stem), os.path.join(folder, name)))
    return np.concatenate([np.load(path) for _, path in sorted(paths)], axis=0)


def predict_double_pendulum(model_path, inputs, xsc, ysc, device, batch_size=512):
    model = DoublePendulumDNN().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    preds = []
    with torch.no_grad():
        for start in range(0, len(inputs), batch_size):
            end = min(start + batch_size, len(inputs))
            xs = xsc.transform(inputs[start:end])
            out = model(torch.tensor(xs, dtype=torch.float32, device=device)).cpu().numpy()
            preds.append(ysc.inverse_transform(out).reshape(end - start, 501, 4))
    return np.concatenate(preds, axis=0)


def predict_lorenz(model_path, inputs, scalers, device, batch_size=1024):
    x_min, x_range, y_min, y_range = scalers
    model = LorenzMLP().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    preds = []
    with torch.no_grad():
        for start in range(0, len(inputs), batch_size):
            end = min(start + batch_size, len(inputs))
            xs = ((np.asarray(inputs[start:end], dtype=np.float32) - x_min) / x_range).astype(np.float32)
            out = model(torch.from_numpy(xs).to(device)).cpu().numpy()
            preds.append((out * y_range + y_min).reshape(end - start, N_STEPS, N_COORD))
    return np.concatenate(preds, axis=0)


def sample_metrics(pred, truth, system):
    err = pred - truth
    mse = np.mean(err**2, axis=(1, 2))
    mae = np.mean(np.abs(err), axis=(1, 2))
    rmse = np.sqrt(mse)
    if system == "double_pendulum":
        pair_err = err.reshape(err.shape[0], err.shape[1], 2, 2)
        dist = np.sqrt(np.sum(pair_err**2, axis=3)).mean(axis=(1, 2))
    elif system == "lorenz":
        dist = np.sqrt(np.sum(err**2, axis=2)).mean(axis=1)
    else:
        raise ValueError(system)
    return {
        "MSE": mse.astype(np.float64),
        "RMSE": rmse.astype(np.float64),
        "Coordinate MAE": mae.astype(np.float64),
        "Mean Euclidean Distance": dist.astype(np.float64),
    }


def build_rows(system, model_metrics, csv_mse=None):
    rows = []
    for metric_name, values_by_model in model_metrics.items():
        base = values_by_model["Baseline"]
        prop = values_by_model["Proposed"]
        base_sum = summarize(base)
        prop_sum = summarize(prop)
        for stat in ["Mean", "Median", "Std", "p95", "p99", "Max"]:
            rows.append(
                {
                    "System": system,
                    "Metric": metric_name,
                    "Statistic": stat,
                    "Baseline": base_sum[stat],
                    "Proposed": prop_sum[stat],
                    "Change (%)": percent_change(base_sum[stat], prop_sum[stat]),
                }
            )
        rows.append(
            {
                "System": system,
                "Metric": metric_name,
                "Statistic": "Proposed lower ratio (%)",
                "Baseline": np.nan,
                "Proposed": float(np.mean(prop < base) * 100.0),
                "Change (%)": np.nan,
            }
        )
    if csv_mse:
        rows.append(
            {
                "System": system,
                "Metric": "MSE check vs existing CSV",
                "Statistic": "Baseline mean absolute diff",
                "Baseline": float(np.mean(np.abs(model_metrics["MSE"]["Baseline"] - csv_mse["Baseline"]))),
                "Proposed": np.nan,
                "Change (%)": np.nan,
            }
        )
        rows.append(
            {
                "System": system,
                "Metric": "MSE check vs existing CSV",
                "Statistic": "Proposed mean absolute diff",
                "Baseline": np.nan,
                "Proposed": float(np.mean(np.abs(model_metrics["MSE"]["Proposed"] - csv_mse["Proposed"]))),
                "Change (%)": np.nan,
            }
        )
    return rows


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []

    dp_test_dir = os.path.join(ROOT, "TEST_data_joblib_xy")
    dp_inputs = load_batched_npys(dp_test_dir, "inputs_batch_").astype(np.float32)
    dp_truth = load_batched_npys(dp_test_dir, "xy_batch_").reshape(-1, 501, 4).astype(np.float32)
    scalers = joblib.load(os.path.join(DP_OUT, "scalers_baseline.pkl"))
    xsc, ysc = scalers["x"], scalers["y"]
    dp_base_pred = predict_double_pendulum(
        os.path.join(DP_OUT, "best_xy_scaled_baseline.pth"), dp_inputs, xsc, ysc, device
    )
    dp_prop_pred = predict_double_pendulum(
        os.path.join(DP_OUT, "best_ftle_time_focal_no_rod.pth"), dp_inputs, xsc, ysc, device
    )
    dp_metrics = {
        key: {"Baseline": value, "Proposed": sample_metrics(dp_prop_pred, dp_truth, "double_pendulum")[key]}
        for key, value in sample_metrics(dp_base_pred, dp_truth, "double_pendulum").items()
    }
    dp_csv = {
        "Baseline": pd.read_csv(os.path.join(DP_OUT, "Test_errors_xy_baseline.csv"))["prediction_error"].to_numpy(),
        "Proposed": pd.read_csv(os.path.join(DP_OUT, "Test_errors_xy_ftle_time_focal_no_rod.csv"))[
            "prediction_error"
        ].to_numpy(),
    }
    rows.extend(build_rows("Double pendulum", dp_metrics, dp_csv))

    lor_inputs = np.load(os.path.join(ROOT, "data_lorenz_test", "test_inputs.npy"), mmap_mode="r")
    lor_truth = np.load(os.path.join(ROOT, "data_lorenz_test", "test_xyz.npy"), mmap_mode="r")
    scal = np.load(os.path.join(LORENZ_OUT, "lorenz_scalers.npz"))
    lor_scalers = (scal["x_min"], scal["x_range"], scal["y_min"], scal["y_range"])
    lor_base_pred = predict_lorenz(os.path.join(LORENZ_OUT, "best_lorenz_baseline.pth"), lor_inputs, lor_scalers, device)
    lor_prop_pred = predict_lorenz(os.path.join(LORENZ_OUT, "best_lorenz_proposed.pth"), lor_inputs, lor_scalers, device)
    lor_base_metrics = sample_metrics(lor_base_pred, np.asarray(lor_truth), "lorenz")
    lor_prop_metrics = sample_metrics(lor_prop_pred, np.asarray(lor_truth), "lorenz")
    lor_metrics = {key: {"Baseline": lor_base_metrics[key], "Proposed": lor_prop_metrics[key]} for key in lor_base_metrics}
    lor_csv = {
        "Baseline": pd.read_csv(os.path.join(LORENZ_OUT, "Test_errors_lorenz_baseline.csv"))["prediction_error"].to_numpy(),
        "Proposed": pd.read_csv(os.path.join(LORENZ_OUT, "Test_errors_lorenz_proposed.csv"))["prediction_error"].to_numpy(),
    }
    rows.extend(build_rows("Lorenz", lor_metrics, lor_csv))

    out = pd.DataFrame(rows)
    out_path = os.path.join(ROOT, "tmp", "mse_mae_distance_metric_comparison.csv")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    out.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(out.to_string(index=False))
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
