import os

import numpy as np
import pandas as pd


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def summarize(errors):
    return {
        "mean": float(np.mean(errors)),
        "median": float(np.median(errors)),
        "std": float(np.std(errors)),
        "p95": float(np.percentile(errors, 95)),
        "p99": float(np.percentile(errors, 99)),
        "max": float(np.max(errors)),
    }


def main():
    dp = os.path.join(ROOT, "results_double_pendulum")
    lor = os.path.join(ROOT, "results_lorenz")

    checks = []
    for label, path in [
        ("DP baseline", os.path.join(dp, "Test_errors_xy_baseline.csv")),
        ("DP proposed", os.path.join(dp, "Test_errors_xy_ftle_time_focal_no_rod.csv")),
        ("Lorenz baseline", os.path.join(lor, "Test_errors_lorenz_baseline.csv")),
        ("Lorenz proposed", os.path.join(lor, "Test_errors_lorenz_proposed.csv")),
    ]:
        err = pd.read_csv(path)["prediction_error"].to_numpy(float)
        row = {"label": label, **summarize(err)}
        if label.startswith("DP"):
            row[">0.24"] = float((err > 0.24).mean() * 100.0)
            row[">0.50"] = float((err > 0.50).mean() * 100.0)
            row[">1.00"] = float((err > 1.00).mean() * 100.0)
        checks.append(row)

    lor_base = pd.read_csv(os.path.join(lor, "Test_errors_lorenz_baseline.csv"))["prediction_error"].to_numpy(float)
    lor_prop = pd.read_csv(os.path.join(lor, "Test_errors_lorenz_proposed.csv"))["prediction_error"].to_numpy(float)
    p95 = np.percentile(lor_base, 95)
    p99 = np.percentile(lor_base, 99)
    checks.append({"label": "Lorenz >baseline_p95 baseline", "ratio": float((lor_base > p95).mean() * 100.0)})
    checks.append({"label": "Lorenz >baseline_p95 proposed", "ratio": float((lor_prop > p95).mean() * 100.0)})
    checks.append({"label": "Lorenz >baseline_p99 baseline", "ratio": float((lor_base > p99).mean() * 100.0)})
    checks.append({"label": "Lorenz >baseline_p99 proposed", "ratio": float((lor_prop > p99).mean() * 100.0)})

    out = pd.DataFrame(checks)
    out_path = os.path.join(ROOT, "tmp", "manuscript_result_table_audit.csv")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    out.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(out.to_string(index=False))
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
