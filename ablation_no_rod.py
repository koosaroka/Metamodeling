"""
ablation_no_rod.py
──────────────────
물리 제약(Rod constraint) 없이, 시스템 독립적 구성요소만으로 학습하는 Ablation 실험.

Phase 1: Baseline → FTLE 복합 샘플링 + 시간 가중 파인튜닝 (D-new)
Phase 2: D-new  → Focal 가중 추가 파인튜닝 (E-new = 제안 모델)

두 모델 모두 15,625건 테스트 세트에서 평가 후 CSV 저장.

Usage:
    python ablation_no_rod.py
"""

import random
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import glob
import os
import joblib
from torch.utils.data import Dataset, DataLoader, Subset, WeightedRandomSampler
from sklearn.model_selection import StratifiedShuffleSplit
from scipy.integrate import solve_ivp
from tqdm import tqdm
from itertools import product as iter_product

# ─── 시드 고정 ───
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

WORK_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(WORK_DIR)

# ═══════════════════════════════════════════════════════════════
# 1. 설정
# ═══════════════════════════════════════════════════════════════
DATA_DIR       = "data_joblib_xy"
CSV_ERR        = "prediction_errors_xy.csv"
SCALER_PATH    = "scalers_baseline.pkl"
BASELINE_PATH  = "best_xy_scaled_baseline.pth"
WEIGHTS_NPY    = "sample_weights_xy_ftle0.6,0.45.npy"

BATCH_SIZE = 1024
BETA_TIME  = 1.2          # 시간 가중: t > 3.0초 영역 가중치
FOCAL_GAMMA = 0.5         # Focal 감쇄 지수

# Phase 1: FTLE + Time (no Rod, no Focal) → D-new
PHASE1_EPOCHS   = 80
PHASE1_PATIENCE = 10
PHASE1_LR       = 1e-4
PHASE1_SAVE     = "best_ftle_time_no_rod.pth"
PHASE1_ERRORS   = "Test_errors_xy_ftle_time_no_rod.csv"

# Phase 2: D-new + Focal → E-new (Proposed)
PHASE2_EPOCHS   = 15
PHASE2_PATIENCE = 5
PHASE2_LR       = 3e-5
PHASE2_SAVE     = "best_ftle_time_focal_no_rod.pth"
PHASE2_ERRORS   = "Test_errors_xy_ftle_time_focal_no_rod.csv"


# ═══════════════════════════════════════════════════════════════
# 2. 모델 & 데이터셋
# ═══════════════════════════════════════════════════════════════
class DNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(6, 256), nn.ReLU(),
            nn.Linear(256, 512), nn.ReLU(),
            nn.Linear(512, 1024), nn.ReLU(),
            nn.Linear(1024, 2004)
        )
    def forward(self, x):
        return self.net(x)


class PendulumXY(Dataset):
    def __init__(self, ddir, xs, ys):
        self.ins = sorted(glob.glob(os.path.join(ddir, 'inputs_batch_*.npy')))
        self.out = sorted(glob.glob(os.path.join(ddir, 'xy_batch_*.npy')))
        self.xs, self.ys = xs, ys
        per = [len(np.load(f, mmap_mode='r')) for f in self.ins]
        self.cum = np.cumsum(per)
        self.N   = self.cum[-1]

    def __len__(self):
        return self.N

    def __getitem__(self, idx):
        f   = np.searchsorted(self.cum, idx, side='right')
        loc = idx if f == 0 else idx - self.cum[f - 1]
        x = np.load(self.ins[f], mmap_mode='r')[loc].reshape(1, -1)
        y = np.load(self.out[f], mmap_mode='r')[loc].flatten().reshape(1, -1)
        return (
            torch.from_numpy(self.xs.transform(x)[0]).float(),
            torch.from_numpy(self.ys.transform(y)[0]).float(),
            torch.from_numpy(y[0]).float(),
        )


# ═══════════════════════════════════════════════════════════════
# 3. 테스트 평가 함수 (15,625건)
# ═══════════════════════════════════════════════════════════════
g_val = 9.81
theta1_0, theta2_0 = 1.6, 1.6

def ode(t, y, L1, L2, m1, m2):
    th1, th2, w1, w2 = y
    d  = th1 - th2
    sd, cd = np.sin(d), np.cos(d)
    den = m1 + m2 * sd**2
    dw1 = (m2 * g_val * np.sin(th2) * cd
           - m2 * sd * (L1 * w1**2 * cd + L2 * w2**2)
           - (m1 + m2) * g_val * np.sin(th1)) / (L1 * den)
    dw2 = ((m1 + m2) * (L1 * w1**2 * sd - g_val * np.sin(th2)
           + g_val * np.sin(th1) * cd)
           + m2 * L2 * w2**2 * sd * cd) / (L2 * den)
    return [w1, w2, dw1, dw2]


def evaluate_model(model, xsc, ysc, dev, n_grid=5):
    """5^6 = 15,625건 테스트 격자에서 평가"""
    L1v = np.linspace(1.1, 3.1, n_grid)
    L2v = np.linspace(3.1, 5.1, n_grid)
    m1v = np.linspace(1.1, 4.1, n_grid)
    m2v = np.linspace(0.6, 3.1, n_grid)
    w1v = np.linspace(0.01, 0.11, n_grid)
    w2v = np.linspace(0.31, 0.51, n_grid)

    t_eval = np.arange(0, 5.01, 0.01)
    combos = list(iter_product(L1v, L2v, m1v, m2v, w1v, w2v))

    errors      = []
    params_list = []

    model.eval()
    with torch.no_grad():
        for params in tqdm(combos, desc="Evaluating on test set"):
            L1, L2, m1, m2, w1, w2 = params
            y0  = [theta1_0, theta2_0, w1, w2]
            sol = solve_ivp(ode, [0, 5], y0, t_eval=t_eval, args=(L1, L2, m1, m2))
            th1, th2 = sol.y[0], sol.y[1]
            x1g =  L1 * np.sin(th1)
            y1g = -L1 * np.cos(th1)
            x2g = x1g + L2 * np.sin(th2)
            y2g = y1g - L2 * np.cos(th2)
            gt  = np.stack([x1g, y1g, x2g, y2g], axis=-1)

            inp    = xsc.transform(np.array(params).reshape(1, -1))
            pred_s = model(torch.tensor(inp, dtype=torch.float32).to(dev))
            pred   = ysc.inverse_transform(pred_s.cpu().numpy()).reshape(501, 4)

            err = ((gt - pred) ** 2).mean()
            errors.append(err)
            params_list.append(params)

    return np.array(errors), params_list


def save_test_errors(errors, params_list, save_path):
    """테스트 오차를 CSV로 저장"""
    records = []
    for params, err in zip(params_list, errors):
        records.append({
            'L1': params[0], 'L2': params[1],
            'm1': params[2], 'm2': params[3],
            'omega1_0': params[4], 'omega2_0': params[5],
            'prediction_error': err,
        })
    df = pd.DataFrame(records)
    df.to_csv(save_path, index=False)
    print(f"  → {save_path} 저장 완료 ({len(df)}건)")
    return df


def print_metrics(errors, label=""):
    """성능 지표 출력"""
    print(f"\n  ═══ {label} ═══")
    print(f"  Mean MSE   : {errors.mean():.6f}")
    print(f"  Median     : {np.median(errors):.6f}")
    print(f"  Std        : {errors.std():.6f}")
    print(f"  p95        : {np.percentile(errors, 95):.6f}")
    print(f"  p99        : {np.percentile(errors, 99):.6f}")
    print(f"  Max        : {errors.max():.4f}")
    print(f"  >0.24 (%)  : {(errors > 0.24).mean() * 100:.3f}")
    print(f"  >0.50 (%)  : {(errors > 0.50).mean() * 100:.3f}")
    print(f"  >1.00 (%)  : {(errors > 1.00).mean() * 100:.3f}")


# ═══════════════════════════════════════════════════════════════
# 4. 학습 함수 (Rod 제약 없음, 시스템 독립적)
# ═══════════════════════════════════════════════════════════════
def train_model(model, train_dl, val_dl, train_ds, val_ds,
                y_scale, y_mean,
                beta_time, focal_gamma,
                lr, max_epoch, patience, save_path, dev):
    """
    Rod 제약 없는 순수 시스템 독립적 학습.
    - beta_time > 1.0 : 시간 가중 활성화 (idx >= 300, 즉 t > 3.0초)
    - focal_gamma > 0 : Focal 가중 활성화
    """
    opt = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        opt, 'min', factor=0.5, patience=3
    )

    best_val = float('inf')
    wait     = 0

    for ep in range(1, max_epoch + 1):
        # ─── Train ───
        model.train()
        run_loss = 0.0
        for xs, ys_s, _ in tqdm(train_dl, desc=f"E{ep:02d}[train]", leave=True):
            xs, ys_s = xs.to(dev), ys_s.to(dev)
            opt.zero_grad()

            pred_s = model(xs)
            pred_t = pred_s * y_scale + y_mean
            gt_t   = ys_s   * y_scale + y_mean
            p      = pred_t.view(-1, 501, 4)
            t_gt   = gt_t.view(-1, 501, 4)
            err    = p - t_gt

            # 시간 가중
            tw = torch.ones_like(err)
            if beta_time > 1.0:
                tw[:, 300:, :] *= beta_time

            # Focal 가중 + MSE
            if focal_gamma > 0:
                w = (err.abs() + 1e-3).pow(focal_gamma)
                loss = (w * err.pow(2) * tw).mean()
            else:
                loss = (err.pow(2) * tw).mean()

            loss.backward()
            opt.step()
            run_loss += loss.item() * xs.size(0)

        train_loss = run_loss / len(train_ds)

        # ─── Validation ───
        model.eval()
        run_loss = 0.0
        with torch.no_grad():
            for xs, ys_s, _ in val_dl:
                xs, ys_s = xs.to(dev), ys_s.to(dev)
                pred_s = model(xs)
                pred_t = pred_s * y_scale + y_mean
                gt_t   = ys_s   * y_scale + y_mean
                p      = pred_t.view(-1, 501, 4)
                t_gt   = gt_t.view(-1, 501, 4)
                err    = p - t_gt
                tw = torch.ones_like(err)
                if beta_time > 1.0:
                    tw[:, 300:, :] *= beta_time
                if focal_gamma > 0:
                    w = (err.abs() + 1e-3).pow(focal_gamma)
                    val_mse = (w * err.pow(2) * tw).mean()
                else:
                    val_mse = (err.pow(2) * tw).mean()
                run_loss += val_mse.item() * xs.size(0)

        val_loss = run_loss / len(val_ds)
        scheduler.step(val_loss)

        print(f"  [{ep:02d}] Train={train_loss:.5f} Val={val_loss:.5f}", end="")

        if val_loss < best_val:
            best_val = val_loss
            wait = 0
            torch.save(model.state_dict(), save_path)
            print(f" ✓ saved → {save_path}")
        else:
            wait += 1
            print()
            if wait >= patience:
                print(f"  Early stop at epoch {ep}")
                break

    return best_val


# ═══════════════════════════════════════════════════════════════
# 5. 메인 실행
# ═══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {dev}\n")

    # ─── 스케일러 & 데이터 로드 ───
    scalers = joblib.load(SCALER_PATH)
    xsc, ysc = scalers['x'], scalers['y']
    full = PendulumXY(DATA_DIR, xsc, ysc)

    y_scale = torch.tensor(ysc.scale_, dtype=torch.float32, device=dev)
    y_mean  = torch.tensor(ysc.mean_,  dtype=torch.float32, device=dev)

    # ─── Train / Val 분할 (기존과 동일한 stratified split) ───
    err_df = pd.read_csv(CSV_ERR, usecols=['prediction_error'])
    labels = (err_df['prediction_error']
              > err_df['prediction_error'].quantile(0.95)).astype(int)
    train_idx, val_idx = next(
        StratifiedShuffleSplit(1, test_size=0.10, random_state=42)
        .split(np.zeros(len(labels)), labels)
    )
    train_ds = Subset(full, train_idx)
    val_ds   = Subset(full, val_idx)

    # ─── FTLE 복합 가중 샘플러 ───
    weights = torch.from_numpy(np.load(WEIGHTS_NPY))[train_idx]
    sampler  = WeightedRandomSampler(weights, len(train_ds), replacement=True)
    train_dl = DataLoader(train_ds, BATCH_SIZE, sampler=sampler)
    val_dl   = DataLoader(val_ds,   BATCH_SIZE * 2, shuffle=False)

    print(f"Train: {len(train_ds):,}건  |  Val: {len(val_ds):,}건")
    print(f"FTLE 가중치 파일: {WEIGHTS_NPY}")

    # ─────────────────────────────────────────────────
    # Phase 1: FTLE + Time (No Rod, No Focal) → D-new
    # ─────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print(" Phase 1: FTLE 복합 샘플링 + 시간 가중 (Rod ✗, Focal ✗)")
    print("=" * 60)

    model = DNN().to(dev)
    model.load_state_dict(
        torch.load(BASELINE_PATH, map_location=dev, weights_only=True)
    )

    train_model(
        model, train_dl, val_dl, train_ds, val_ds,
        y_scale, y_mean,
        beta_time=BETA_TIME, focal_gamma=0.0,
        lr=PHASE1_LR, max_epoch=PHASE1_EPOCHS, patience=PHASE1_PATIENCE,
        save_path=PHASE1_SAVE, dev=dev,
    )

    # Phase 1 평가
    print("\n  Phase 1 테스트 평가 시작...")
    model.load_state_dict(
        torch.load(PHASE1_SAVE, map_location=dev, weights_only=True)
    )
    errors1, params1 = evaluate_model(model, xsc, ysc, dev)
    save_test_errors(errors1, params1, PHASE1_ERRORS)
    print_metrics(errors1, "D-new: FTLE + Time (no Rod)")

    # ─────────────────────────────────────────────────
    # Phase 2: D-new → + Focal → E-new (Proposed)
    # ─────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print(" Phase 2: D-new + Focal 가중 추가 (Rod ✗)")
    print("=" * 60)

    model = DNN().to(dev)
    model.load_state_dict(
        torch.load(PHASE1_SAVE, map_location=dev, weights_only=True)
    )

    train_model(
        model, train_dl, val_dl, train_ds, val_ds,
        y_scale, y_mean,
        beta_time=BETA_TIME, focal_gamma=FOCAL_GAMMA,
        lr=PHASE2_LR, max_epoch=PHASE2_EPOCHS, patience=PHASE2_PATIENCE,
        save_path=PHASE2_SAVE, dev=dev,
    )

    # Phase 2 평가
    print("\n  Phase 2 테스트 평가 시작...")
    model.load_state_dict(
        torch.load(PHASE2_SAVE, map_location=dev, weights_only=True)
    )
    errors2, params2 = evaluate_model(model, xsc, ysc, dev)
    save_test_errors(errors2, params2, PHASE2_ERRORS)
    print_metrics(errors2, "E-new: FTLE + Time + Focal (Proposed, no Rod)")

    # ─────────────────────────────────────────────────
    # 결과 요약
    # ─────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print(" 실험 완료! 결과 파일:")
    print("=" * 60)
    print(f"  D-new 모델     : {PHASE1_SAVE}")
    print(f"  D-new 오차 CSV : {PHASE1_ERRORS}")
    print(f"  E-new 모델     : {PHASE2_SAVE}")
    print(f"  E-new 오차 CSV : {PHASE2_ERRORS}")
    print()
