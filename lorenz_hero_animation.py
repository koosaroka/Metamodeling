"""Create a time-resolved Lorenz hero-case animation.

The figure shows the synchronized 3D trajectories and the pointwise distance
to the ground truth. This is more useful than a static 3D curve for deciding
whether one prediction tracks the trajectory longer than another.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from lorenz_data_gen import DT, TEST_DIR
from lorenz_pipeline import LorenzMLP, N_COORD, N_STEPS


WORK_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(WORK_DIR, "results_lorenz")


def load_case_index(default=2695):
    summary_path = os.path.join(OUT_DIR, "lorenz_summary.csv")
    if not os.path.exists(summary_path):
        return default
    summary = pd.read_csv(summary_path)
    row = summary[summary["Metric"] == "Hero case index"]
    if row.empty:
        return default
    return int(row.iloc[0]["Baseline"])


def predict_one(model, params, scalers, device):
    x_min, x_range, y_min, y_range = scalers
    x_scaled = ((params.reshape(1, -1).astype(np.float32) - x_min) / x_range).astype(np.float32)
    with torch.no_grad():
        pred_scaled = model(torch.from_numpy(x_scaled).to(device)).cpu().numpy()[0]
    return (pred_scaled * y_range + y_min).reshape(N_STEPS, N_COORD)


def load_predictions(case_idx):
    test_inputs = np.load(os.path.join(TEST_DIR, "test_inputs.npy"), mmap_mode="r")
    test_outputs = np.load(os.path.join(TEST_DIR, "test_xyz.npy"), mmap_mode="r")
    scal = np.load(os.path.join(OUT_DIR, "lorenz_scalers.npz"))
    scalers = (scal["x_min"], scal["x_range"], scal["y_min"], scal["y_range"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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

    params = np.asarray(test_inputs[case_idx])
    gt = np.asarray(test_outputs[case_idx])
    baseline = predict_one(base_model, params, scalers, device)
    proposed = predict_one(prop_model, params, scalers, device)
    return params, gt, baseline, proposed


def first_exceedance(dist, threshold, hold=5):
    """First index where distance stays above threshold for hold frames."""
    above = dist > threshold
    for idx in range(0, len(above) - hold + 1):
        if bool(np.all(above[idx:idx + hold])):
            return idx
    return len(above)


def save_metrics(case_idx, params, gt, baseline, proposed):
    dist_b = np.linalg.norm(baseline - gt, axis=1)
    dist_p = np.linalg.norm(proposed - gt, axis=1)
    rows = []
    for threshold in [0.5, 1.0, 2.0]:
        hb = first_exceedance(dist_b, threshold)
        hp = first_exceedance(dist_p, threshold)
        rows.append({
            "case": case_idx,
            "sigma": float(params[0]),
            "rho": float(params[1]),
            "beta": float(params[2]),
            "threshold": threshold,
            "baseline_first_exceed_step": hb,
            "proposed_first_exceed_step": hp,
            "baseline_first_exceed_time": hb * DT,
            "proposed_first_exceed_time": hp * DT,
        })
    extra = pd.DataFrame([{
        "case": case_idx,
        "sigma": float(params[0]),
        "rho": float(params[1]),
        "beta": float(params[2]),
        "baseline_mse": float(np.mean((baseline - gt) ** 2)),
        "proposed_mse": float(np.mean((proposed - gt) ** 2)),
        "baseline_mean_distance": float(np.mean(dist_b)),
        "proposed_mean_distance": float(np.mean(dist_p)),
        "baseline_max_distance": float(np.max(dist_b)),
        "proposed_max_distance": float(np.max(dist_p)),
        "distance_auc_ratio": float(np.trapezoid(dist_p) / np.maximum(np.trapezoid(dist_b), 1.0e-12)),
    }])
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, f"lorenz_hero_case_{case_idx}_horizons.csv"), index=False)
    extra.to_csv(os.path.join(OUT_DIR, f"lorenz_hero_case_{case_idx}_metrics.csv"), index=False)
    return dist_b, dist_p, extra


def set_equal_3d_limits(ax, arrays):
    stacked = np.concatenate(arrays, axis=0)
    mins = stacked.min(axis=0)
    maxs = stacked.max(axis=0)
    centers = (mins + maxs) / 2.0
    radius = float(np.max(maxs - mins) / 2.0) * 1.08
    ax.set_xlim(centers[0] - radius, centers[0] + radius)
    ax.set_ylim(centers[1] - radius, centers[1] + radius)
    ax.set_zlim(centers[2] - radius, centers[2] + radius)


def make_animation(case_idx, params, gt, baseline, proposed, dist_b, dist_p, fps=15, skip=3, show_context=False):
    t = np.arange(N_STEPS) * DT
    frames = list(range(0, N_STEPS, skip))
    if frames[-1] != N_STEPS - 1:
        frames.append(N_STEPS - 1)

    fig = plt.figure(figsize=(14, 6.5))
    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    axerr = fig.add_subplot(1, 2, 2)

    if show_context:
        ax3d.plot(gt[:, 0], gt[:, 1], gt[:, 2], color="black", alpha=0.18, linewidth=0.8)
    line_gt, = ax3d.plot([], [], [], color="black", linewidth=2.1, label="GT")
    line_b, = ax3d.plot([], [], [], color="#ff7f0e", linewidth=1.6, label="Baseline")
    line_p, = ax3d.plot([], [], [], color="#1f77b4", linewidth=1.8, label="Proposed")
    dot_gt, = ax3d.plot([], [], [], "o", color="black", markersize=5)
    dot_b, = ax3d.plot([], [], [], "o", color="#ff7f0e", markersize=5)
    dot_p, = ax3d.plot([], [], [], "o", color="#1f77b4", markersize=5)
    set_equal_3d_limits(ax3d, [gt, baseline, proposed])
    ax3d.set_xlabel("x")
    ax3d.set_ylabel("y")
    ax3d.set_zlabel("z")
    ax3d.set_title(f"Lorenz case #{case_idx}")
    ax3d.legend(loc="upper left")

    axerr.plot(t, dist_b, color="#ff7f0e", alpha=0.35, linewidth=1.4, label="Baseline distance")
    axerr.plot(t, dist_p, color="#1f77b4", alpha=0.35, linewidth=1.4, label="Proposed distance")
    err_line_b, = axerr.plot([], [], color="#ff7f0e", linewidth=2.0)
    err_line_p, = axerr.plot([], [], color="#1f77b4", linewidth=2.0)
    time_marker = axerr.axvline(0.0, color="black", linestyle="--", linewidth=1.0, alpha=0.5)
    axerr.set_xlim(float(t[0]), float(t[-1]))
    axerr.set_ylim(0.0, float(max(dist_b.max(), dist_p.max()) * 1.12))
    axerr.set_xlabel("t")
    axerr.set_ylabel("||prediction(t) - GT(t)||")
    axerr.set_title("Synchronized tracking error")
    axerr.grid(True, alpha=0.3)
    axerr.legend(loc="upper left")
    info_text = axerr.text(
        0.02, 0.96, "", transform=axerr.transAxes, va="top", ha="left",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.82, edgecolor="#cccccc"),
        fontsize=9,
    )

    fig.suptitle(
        f"sigma={params[0]:.4g}, rho={params[1]:.4g}, beta={params[2]:.4g}",
        y=0.98,
        fontsize=12,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    def init():
        for line in [line_gt, line_b, line_p, err_line_b, err_line_p]:
            if hasattr(line, "set_data_3d"):
                line.set_data_3d([], [], [])
            else:
                line.set_data([], [])
        for dot in [dot_gt, dot_b, dot_p]:
            dot.set_data_3d([], [], [])
        info_text.set_text("")
        return line_gt, line_b, line_p, dot_gt, dot_b, dot_p, err_line_b, err_line_p, time_marker, info_text

    def update(frame_idx):
        end = frame_idx + 1
        line_gt.set_data_3d(gt[:end, 0], gt[:end, 1], gt[:end, 2])
        line_b.set_data_3d(baseline[:end, 0], baseline[:end, 1], baseline[:end, 2])
        line_p.set_data_3d(proposed[:end, 0], proposed[:end, 1], proposed[:end, 2])
        dot_gt.set_data_3d([gt[frame_idx, 0]], [gt[frame_idx, 1]], [gt[frame_idx, 2]])
        dot_b.set_data_3d([baseline[frame_idx, 0]], [baseline[frame_idx, 1]], [baseline[frame_idx, 2]])
        dot_p.set_data_3d([proposed[frame_idx, 0]], [proposed[frame_idx, 1]], [proposed[frame_idx, 2]])
        err_line_b.set_data(t[:end], dist_b[:end])
        err_line_p.set_data(t[:end], dist_p[:end])
        time_marker.set_xdata([t[frame_idx], t[frame_idx]])
        info_text.set_text(
            f"t = {t[frame_idx]:.2f} s\n"
            f"Baseline dist = {dist_b[frame_idx]:.3f}\n"
            f"Proposed dist = {dist_p[frame_idx]:.3f}"
        )
        return line_gt, line_b, line_p, dot_gt, dot_b, dot_p, err_line_b, err_line_p, time_marker, info_text

    ani = animation.FuncAnimation(fig, update, init_func=init, frames=frames, interval=1000 / fps, blit=False)
    out_path = os.path.join(OUT_DIR, f"lorenz_hero_case_{case_idx}.gif")
    ani.save(out_path, writer="pillow", fps=fps)
    plt.close(fig)
    return out_path


def make_gt_only_animation(case_idx, params, gt, fps=15, skip=3, show_context=False):
    t = np.arange(N_STEPS) * DT
    frames = list(range(0, N_STEPS, skip))
    if frames[-1] != N_STEPS - 1:
        frames.append(N_STEPS - 1)

    fig = plt.figure(figsize=(7, 6.5))
    ax = fig.add_subplot(1, 1, 1, projection="3d")
    if show_context:
        ax.plot(gt[:, 0], gt[:, 1], gt[:, 2], color="black", alpha=0.16, linewidth=0.8)
    line_gt, = ax.plot([], [], [], color="black", linewidth=2.2, label="GT")
    dot_gt, = ax.plot([], [], [], "o", color="black", markersize=6)
    time_text = ax.text2D(0.03, 0.95, "", transform=ax.transAxes, fontsize=10)
    set_equal_3d_limits(ax, [gt])
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.set_title(
        f"Lorenz GT case #{case_idx}\n"
        f"sigma={params[0]:.4g}, rho={params[1]:.4g}, beta={params[2]:.4g}"
    )
    ax.legend(loc="upper left")
    plt.tight_layout()

    def init():
        line_gt.set_data_3d([], [], [])
        dot_gt.set_data_3d([], [], [])
        time_text.set_text("")
        return line_gt, dot_gt, time_text

    def update(frame_idx):
        end = frame_idx + 1
        line_gt.set_data_3d(gt[:end, 0], gt[:end, 1], gt[:end, 2])
        dot_gt.set_data_3d([gt[frame_idx, 0]], [gt[frame_idx, 1]], [gt[frame_idx, 2]])
        time_text.set_text(f"t = {t[frame_idx]:.2f} s")
        return line_gt, dot_gt, time_text

    ani = animation.FuncAnimation(fig, update, init_func=init, frames=frames, interval=1000 / fps, blit=False)
    out_path = os.path.join(OUT_DIR, f"lorenz_gt_case_{case_idx}.gif")
    ani.save(out_path, writer="pillow", fps=fps)
    plt.close(fig)
    return out_path


def save_distance_plot(case_idx, t, dist_b, dist_p):
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(t, dist_b, color="#ff7f0e", linewidth=1.8, label="Baseline")
    ax.plot(t, dist_p, color="#1f77b4", linewidth=1.8, label="Proposed")
    ax.set_xlabel("t")
    ax.set_ylabel("||prediction(t) - GT(t)||")
    ax.set_title(f"Lorenz case #{case_idx}: pointwise tracking error")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, f"lorenz_hero_case_{case_idx}_distance.png")
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", type=int, default=None)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--skip", type=int, default=3)
    parser.add_argument("--gt-only", action="store_true")
    parser.add_argument("--show-context", action="store_true")
    args = parser.parse_args()

    case_idx = args.case if args.case is not None else load_case_index()
    if args.gt_only:
        test_inputs = np.load(os.path.join(TEST_DIR, "test_inputs.npy"), mmap_mode="r")
        test_outputs = np.load(os.path.join(TEST_DIR, "test_xyz.npy"), mmap_mode="r")
        params = np.asarray(test_inputs[case_idx])
        gt = np.asarray(test_outputs[case_idx])
        gif_path = make_gt_only_animation(
            case_idx, params, gt, fps=args.fps, skip=args.skip, show_context=args.show_context
        )
        print(f"Saved {gif_path}")
        return

    params, gt, baseline, proposed = load_predictions(case_idx)
    dist_b, dist_p, extra = save_metrics(case_idx, params, gt, baseline, proposed)
    gif_path = make_animation(
        case_idx, params, gt, baseline, proposed, dist_b, dist_p,
        fps=args.fps, skip=args.skip, show_context=args.show_context,
    )
    distance_path = save_distance_plot(case_idx, np.arange(N_STEPS) * DT, dist_b, dist_p)
    print(extra.to_string(index=False))
    print(f"Saved {gif_path}")
    print(f"Saved {distance_path}")


if __name__ == "__main__":
    main()
