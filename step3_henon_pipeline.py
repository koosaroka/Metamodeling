"""
step3_henon_pipeline.py
=======================
Henon-Heiles E2E 학습 파이프라인.

Phase 0: Baseline (표준 MSE, 균일 샘플링)
         -> 훈련세트 오차 추출 -> 오차*FTLE 복합 가중치 맵 생성
Phase 1: Proposed (가중 샘플링 + 시간 가중 + Focal Loss 파인튜닝)
Phase 2: 테스트 세트에서 Baseline vs Proposed 비교 평가

Usage:
    python step3_henon_pipeline.py
"""
import random, os, glob
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import joblib
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.preprocessing import MinMaxScaler
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')   # GUI 없이 파일 저장
import matplotlib.pyplot as plt

# ─── Seed ───
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

WORK_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(WORK_DIR)

# ═══ Config ═══
DATA_DIR   = "data_henon"
TEST_DIR   = "data_henon_test"
FTLE_PATH  = "henon_ftle_values.npy"

BATCH_SIZE = 1024
BETA_TIME  = 1.2      # 시간 가중: t > 30초 (idx >= 300) 영역
FOCAL_GAMMA = 0.5
ALPHA_FTLE  = 0.6     # 가중치 = alpha*norm_ftle + (1-alpha)*norm_error

# Baseline (Phase 0)
BL_EPOCHS   = 100
BL_PATIENCE = 15
BL_LR       = 1e-3
BL_SAVE     = "results_henon_heiles/best_henon_baseline.pth"

# Proposed (Phase 1)
PR_EPOCHS   = 80
PR_PATIENCE = 10
PR_LR       = 1e-4
PR_SAVE     = "results_henon_heiles/best_henon_proposed.pth"

SCALER_SAVE = "results_henon_heiles/scalers_henon.pkl"
WEIGHTS_SAVE = "results_henon_heiles/weights_henon.npy"
TRAIN_ERR_CSV = "results_henon_heiles/Train_errors_henon_baseline.csv"
BL_ERR_CSV    = "results_henon_heiles/Test_errors_henon_baseline.csv"
PR_ERR_CSV    = "results_henon_heiles/Test_errors_henon_proposed.csv"


# ═══ Model ═══
class DNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(5, 256), nn.ReLU(),
            nn.Linear(256, 512), nn.ReLU(),
            nn.Linear(512, 1024), nn.ReLU(),
            nn.Linear(1024, 1002)   # 501 steps * 2 coords
        )
    def forward(self, x):
        return self.net(x)


# ═══ Dataset ═══
class HenonDataset(Dataset):
    def __init__(self, inputs, outputs, xsc, ysc):
        self.inputs  = inputs            # (N, 5)
        self.outputs = outputs           # (N, 501, 2)
        self.xsc = xsc
        self.ysc = ysc

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        x = self.inputs[idx].reshape(1, -1)
        y = self.outputs[idx].flatten().reshape(1, -1)   # (1, 1002)
        return (
            torch.from_numpy(self.xsc.transform(x)[0]).float(),
            torch.from_numpy(self.ysc.transform(y)[0]).float(),
            torch.from_numpy(y[0]).float(),
        )


# ═══ Train Function ═══
def train_model(model, train_dl, val_dl, n_train, n_val,
                y_range, y_min, beta_time, focal_gamma,
                lr, max_ep, patience, save_path, dev, label=""):
    opt = optim.Adam(model.parameters(), lr=lr)
    sched = optim.lr_scheduler.ReduceLROnPlateau(opt, 'min', factor=0.5, patience=3)
    best_val = float('inf')
    wait = 0
    history = []  # (epoch, train_loss, val_loss)

    print(f"\n{'='*60}")
    print(f" {label}")
    print(f" LR={lr}, beta_time={beta_time}, focal_gamma={focal_gamma}")
    print(f"{'='*60}")

    for ep in range(1, max_ep + 1):
        model.train()
        run = 0.0
        for xs, ys_s, _ in tqdm(train_dl, desc=f"E{ep:02d}[train]", leave=True):
            xs, ys_s = xs.to(dev), ys_s.to(dev)
            opt.zero_grad()

            pred_s = model(xs)
            pred_t = pred_s * y_range + y_min
            gt_t   = ys_s   * y_range + y_min
            p    = pred_t.view(-1, 501, 2)
            t_gt = gt_t.view(-1, 501, 2)
            err  = p - t_gt

            tw = torch.ones_like(err)
            if beta_time > 1.0:
                tw[:, 300:, :] *= beta_time

            if focal_gamma > 0:
                w = (err.abs() + 1e-3).pow(focal_gamma)
                loss = (w * err.pow(2) * tw).mean()
            else:
                loss = (err.pow(2) * tw).mean()

            loss.backward(); opt.step()
            run += loss.item() * xs.size(0)

        tl = run / n_train

        model.eval()
        rv = 0.0
        with torch.no_grad():
            for xs, ys_s, _ in val_dl:
                xs, ys_s = xs.to(dev), ys_s.to(dev)
                ps = model(xs)
                pt_ = ps * y_range + y_min
                gt_ = ys_s * y_range + y_min
                e = (pt_ - gt_).view(-1, 501, 2)
                tw = torch.ones_like(e)
                if beta_time > 1.0:
                    tw[:, 300:, :] *= beta_time
                if focal_gamma > 0:
                    w = (e.abs() + 1e-3).pow(focal_gamma)
                    vl = (w * e.pow(2) * tw).mean()
                else:
                    vl = (e.pow(2) * tw).mean()
                rv += vl.item() * xs.size(0)

        val_l = rv / n_val
        sched.step(val_l)
        history.append((ep, tl, val_l))

        print(f"  [{ep:02d}] Train={tl:.5f} Val={val_l:.5f}", end="")
        if val_l < best_val:
            best_val = val_l; wait = 0
            torch.save(model.state_dict(), save_path)
            print(f" -> saved")
        else:
            wait += 1; print()
            if wait >= patience:
                print(f"  Early stop at epoch {ep}"); break
    return best_val, history


# ═══ Evaluate ═══
def evaluate_on_test(model, t_inp, t_out, xsc, ysc, dev):
    """테스트 세트에 대해 per-sample MSE를 계산"""
    model.eval()
    errs = []
    bs = 256
    with torch.no_grad():
        for i in range(0, len(t_inp), bs):
            batch_inp = t_inp[i:i+bs]
            batch_gt  = t_out[i:i+bs]  # (B, 501, 2)
            inp_s = xsc.transform(batch_inp)
            pred_s = model(torch.tensor(inp_s, dtype=torch.float32).to(dev))
            pred = ysc.inverse_transform(pred_s.cpu().numpy())  # (B, 1002)
            pred = pred.reshape(-1, 501, 2)
            mse = ((batch_gt - pred)**2).mean(axis=(1, 2))
            errs.extend(mse.tolist())
    return np.array(errs)


def compute_train_errors(model, dataset, xsc, ysc, dev):
    """훈련 세트 전체에 대해 per-sample MSE를 계산 (가중치 맵용)"""
    model.eval()
    dl = DataLoader(dataset, batch_size=2048, shuffle=False)
    errs = []
    with torch.no_grad():
        for xs, ys_s, ys_raw in tqdm(dl, desc="Train error calc"):
            xs = xs.to(dev)
            pred_s = model(xs)
            pred = ysc.inverse_transform(pred_s.cpu().numpy())  # (B, 1002)
            gt   = ys_raw.numpy()  # (B, 1002)
            mse  = ((gt - pred)**2).mean(axis=1)
            errs.extend(mse.tolist())
    return np.array(errs)


def save_errors_csv(errors, inputs, path, col_names=None):
    if col_names is None:
        col_names = ['wx', 'wy', 'lam', 'vx0', 'vy0']
    records = []
    for p, e in zip(inputs, errors):
        d = {c: p[i] for i, c in enumerate(col_names)}
        d['prediction_error'] = e
        records.append(d)
    df = pd.DataFrame(records)
    df.to_csv(path, index=False)
    print(f"  -> {path} ({len(df):,} samples)")
    return df


def print_metrics(errors, label=""):
    print(f"\n  === {label} ===")
    print(f"  Mean MSE : {errors.mean():.6f}")
    print(f"  Median   : {np.median(errors):.6f}")
    print(f"  Std      : {errors.std():.6f}")
    print(f"  p95      : {np.percentile(errors, 95):.6f}")
    print(f"  p99      : {np.percentile(errors, 99):.6f}")
    print(f"  Max      : {errors.max():.6f}")


# ═══════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {dev}\n")

    # ─── 1. 데이터 로드 ───
    inp_f = sorted(glob.glob(os.path.join(DATA_DIR, "inputs_batch_*.npy")))
    out_f = sorted(glob.glob(os.path.join(DATA_DIR, "xy_batch_*.npy")))
    all_inp = np.concatenate([np.load(f) for f in inp_f], axis=0)
    all_out = np.concatenate([np.load(f) for f in out_f], axis=0)
    print(f"Train data : {len(all_inp):,} samples")
    print(f"  inputs   : {all_inp.shape}")
    print(f"  outputs  : {all_out.shape}")

    test_inp = np.load(os.path.join(TEST_DIR, "test_inputs.npy"))
    test_out = np.load(os.path.join(TEST_DIR, "test_xy.npy"))
    print(f"Test data  : {len(test_inp):,} samples")

    ftle = np.load(FTLE_PATH)
    print(f"FTLE       : {len(ftle):,} values, mean={ftle.mean():.4f}, max={ftle.max():.4f}")

    # ─── 2. 스케일러 피팅 ───
    xsc = MinMaxScaler()
    ysc = MinMaxScaler()
    xsc.fit(all_inp)
    ysc.fit(all_out.reshape(len(all_out), -1))  # (N, 1002)
    joblib.dump({'x': xsc, 'y': ysc}, SCALER_SAVE)
    print(f"Scalers    : {SCALER_SAVE}")

    y_range = torch.tensor(ysc.data_range_, dtype=torch.float32, device=dev)
    y_min   = torch.tensor(ysc.data_min_,   dtype=torch.float32, device=dev)

    # ─── 3. Train/Val 분할 ───
    N = len(all_inp)
    indices = np.arange(N)
    np.random.seed(SEED)
    np.random.shuffle(indices)
    val_size = int(N * 0.1)
    val_idx  = indices[:val_size]
    train_idx = indices[val_size:]

    train_ds = HenonDataset(all_inp[train_idx], all_out[train_idx], xsc, ysc)
    val_ds   = HenonDataset(all_inp[val_idx],   all_out[val_idx],   xsc, ysc)
    full_ds  = HenonDataset(all_inp, all_out, xsc, ysc)

    train_dl_uniform = DataLoader(train_ds, BATCH_SIZE, shuffle=True)
    val_dl = DataLoader(val_ds, BATCH_SIZE * 2, shuffle=False)
    print(f"Train: {len(train_ds):,}  |  Val: {len(val_ds):,}")

    # ═══════════════════════════════════════════════
    #  Phase 0: Baseline (표준 MSE, 균일 샘플링)
    # ═══════════════════════════════════════════════
    model_bl = DNN().to(dev)

    _, bl_hist = train_model(
        model_bl, train_dl_uniform, val_dl,
        len(train_ds), len(val_ds),
        y_range, y_min,
        beta_time=1.0, focal_gamma=0.0,
        lr=BL_LR, max_ep=BL_EPOCHS, patience=BL_PATIENCE,
        save_path=BL_SAVE, dev=dev,
        label="Phase 0: Baseline (MSE, uniform sampling)"
    )

    model_bl.load_state_dict(torch.load(BL_SAVE, map_location=dev, weights_only=True))

    # Baseline 테스트 평가
    print("\n  Baseline 테스트 평가...")
    bl_errs = evaluate_on_test(model_bl, test_inp, test_out, xsc, ysc, dev)
    save_errors_csv(bl_errs, test_inp, BL_ERR_CSV)
    print_metrics(bl_errs, "Baseline (Test)")

    # ═══════════════════════════════════════════════
    #  Phase 0.5: 훈련 세트 오차 추출 + 가중치 맵 생성
    # ═══════════════════════════════════════════════
    print(f"\n{'='*60}")
    print(" Phase 0.5: 오차-FTLE 복합 가중치 맵 생성")
    print(f"{'='*60}")

    train_errs = compute_train_errors(model_bl, full_ds, xsc, ysc, dev)
    save_errors_csv(train_errs, all_inp, TRAIN_ERR_CSV)

    # 정규화
    ftle_norm = ftle.copy()
    if ftle_norm.max() > 0:
        ftle_norm = ftle_norm / ftle_norm.max()

    err_norm = train_errs.copy()
    if err_norm.max() > 0:
        err_norm = err_norm / err_norm.max()

    # 복합 가중치
    raw_w = ALPHA_FTLE * ftle_norm + (1.0 - ALPHA_FTLE) * err_norm
    raw_w = raw_w / raw_w.mean()        # 평균 1로 정규화
    raw_w = np.clip(raw_w, 0.1, 20.0)   # 극단값 제한
    np.save(WEIGHTS_SAVE, raw_w.astype(np.float32))
    print(f"  Weight map saved: {WEIGHTS_SAVE}")
    print(f"    mean={raw_w.mean():.3f}, min={raw_w.min():.3f}, max={raw_w.max():.3f}")

    # ═══════════════════════════════════════════════
    #  Phase 1: Proposed (가중 샘플링 + 시간 가중 + Focal)
    # ═══════════════════════════════════════════════
    weights_train = torch.from_numpy(raw_w[train_idx].astype(np.float64))
    sampler = WeightedRandomSampler(weights_train, len(train_ds), replacement=True)
    train_dl_weighted = DataLoader(train_ds, BATCH_SIZE, sampler=sampler)

    model_pr = DNN().to(dev)
    model_pr.load_state_dict(torch.load(BL_SAVE, map_location=dev, weights_only=True))

    _, pr_hist = train_model(
        model_pr, train_dl_weighted, val_dl,
        len(train_ds), len(val_ds),
        y_range, y_min,
        beta_time=BETA_TIME, focal_gamma=FOCAL_GAMMA,
        lr=PR_LR, max_ep=PR_EPOCHS, patience=PR_PATIENCE,
        save_path=PR_SAVE, dev=dev,
        label="Phase 1: Proposed (FTLE weighted + Time + Focal)"
    )

    model_pr.load_state_dict(torch.load(PR_SAVE, map_location=dev, weights_only=True))

    # Proposed 테스트 평가
    print("\n  Proposed 테스트 평가...")
    pr_errs = evaluate_on_test(model_pr, test_inp, test_out, xsc, ysc, dev)
    save_errors_csv(pr_errs, test_inp, PR_ERR_CSV)
    print_metrics(pr_errs, "Proposed (Test)")

    # ═══════════════════════════════════════════════
    #  최종 비교 요약
    # ═══════════════════════════════════════════════
    print(f"\n{'='*60}")
    print(" 최종 결과 비교")
    print(f"{'='*60}")
    print(f"{'Metric':<15} {'Baseline':>12} {'Proposed':>12} {'Delta':>12}")
    print("-" * 55)
    for name, fn in [
        ("Mean MSE",  lambda e: e.mean()),
        ("Median",    lambda e: np.median(e)),
        ("p95",       lambda e: np.percentile(e, 95)),
        ("p99",       lambda e: np.percentile(e, 99)),
        ("Max",       lambda e: e.max()),
    ]:
        bv = fn(bl_errs)
        pv = fn(pr_errs)
        delta = (pv - bv) / bv * 100
        print(f"  {name:<13} {bv:>12.6f} {pv:>12.6f} {delta:>+11.1f}%")

    print(f"\n  모델 파일:")
    print(f"    Baseline : {BL_SAVE}")
    print(f"    Proposed : {PR_SAVE}")
    print(f"  오차 CSV:")
    print(f"    Baseline : {BL_ERR_CSV}")
    print(f"    Proposed : {PR_ERR_CSV}")
    print(f"\n  Done!")

    # ═══════════════════════════════════════════════
    #  학습 커브 저장
    # ═══════════════════════════════════════════════
    # CSV 저장
    for name, hist in [("baseline", bl_hist), ("proposed", pr_hist)]:
        df_h = pd.DataFrame(hist, columns=['epoch', 'train_loss', 'val_loss'])
        csv_path = f"results_henon_heiles/training_history_henon_{name}.csv"
        df_h.to_csv(csv_path, index=False)
        print(f"  History saved: {csv_path}")

    # 플롯
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, (name, hist, color) in zip(axes, [
        ("Baseline", bl_hist, '#4FC3F7'),
        ("Proposed", pr_hist, '#EF5350'),
    ]):
        eps = [h[0] for h in hist]
        tls = [h[1] for h in hist]
        vls = [h[2] for h in hist]
        ax.plot(eps, tls, '-', color=color, alpha=0.7, label='Train')
        ax.plot(eps, vls, '-', color='#66BB6A', alpha=0.9, label='Val')
        ax.set_title(f'{name} Training Curve', fontsize=13)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('results_henon_heiles/training_curves_henon.png', dpi=150)
    print("  Training curves saved: results_henon_heiles/training_curves_henon.png")
