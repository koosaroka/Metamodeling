"""
step3_henon_pipeline_v2.py - V2 대규모 데이터 학습 파이프라인
data_henon_v2 (300K+) 사용, 결과는 results_henon_heiles_v2/ 에 저장
모델 용량 동일, 에포크/patience 동일
"""
import random, os, glob
import torch, torch.nn as nn, torch.optim as optim
import numpy as np, pandas as pd, joblib
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.preprocessing import MinMaxScaler
from tqdm import tqdm
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

WORK_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(WORK_DIR)

DATA_DIR   = "data_henon_v2"
TEST_DIR   = "data_henon_test"
FTLE_PATH  = "results_henon_heiles_v2/henon_ftle_values_v2.npy"
OUT_DIR    = "results_henon_heiles_v2"
os.makedirs(OUT_DIR, exist_ok=True)

BATCH_SIZE  = 1024
BETA_TIME   = 1.2
FOCAL_GAMMA = 0.5
ALPHA_FTLE  = 0.6

BL_EPOCHS, BL_PATIENCE, BL_LR = 100, 15, 1e-3
PR_EPOCHS, PR_PATIENCE, PR_LR = 80, 10, 1e-4

BL_SAVE      = f"{OUT_DIR}/best_henon_baseline_v2.pth"
PR_SAVE      = f"{OUT_DIR}/best_henon_proposed_v2.pth"
SCALER_SAVE  = f"{OUT_DIR}/scalers_henon_v2.pkl"
WEIGHTS_SAVE = f"{OUT_DIR}/weights_henon_v2.npy"
TRAIN_ERR_CSV = f"{OUT_DIR}/Train_errors_henon_baseline_v2.csv"
BL_ERR_CSV    = f"{OUT_DIR}/Test_errors_henon_baseline_v2.csv"
PR_ERR_CSV    = f"{OUT_DIR}/Test_errors_henon_proposed_v2.csv"


class DNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(5, 256), nn.ReLU(),
            nn.Linear(256, 512), nn.ReLU(),
            nn.Linear(512, 1024), nn.ReLU(),
            nn.Linear(1024, 1002)
        )
    def forward(self, x): return self.net(x)


class HenonDataset(Dataset):
    def __init__(self, inputs, outputs, xsc, ysc):
        self.inputs, self.outputs = inputs, outputs
        self.xsc, self.ysc = xsc, ysc
    def __len__(self): return len(self.inputs)
    def __getitem__(self, idx):
        x = self.inputs[idx].reshape(1, -1)
        y = self.outputs[idx].flatten().reshape(1, -1)
        return (torch.from_numpy(self.xsc.transform(x)[0]).float(),
                torch.from_numpy(self.ysc.transform(y)[0]).float(),
                torch.from_numpy(y[0]).float())


def train_model(model, train_dl, val_dl, n_train, n_val,
                y_range, y_min, beta_time, focal_gamma,
                lr, max_ep, patience, save_path, dev, label=""):
    opt = optim.Adam(model.parameters(), lr=lr)
    sched = optim.lr_scheduler.ReduceLROnPlateau(opt, 'min', factor=0.5, patience=3)
    best_val, wait = float('inf'), 0
    history = []
    print(f"\n{'='*60}\n {label}\n{'='*60}")
    for ep in range(1, max_ep + 1):
        model.train(); run = 0.0
        for xs, ys_s, _ in tqdm(train_dl, desc=f"E{ep:02d}[train]", leave=True):
            xs, ys_s = xs.to(dev), ys_s.to(dev)
            opt.zero_grad()
            pred_s = model(xs)
            pred_t = pred_s * y_range + y_min
            gt_t   = ys_s   * y_range + y_min
            err = (pred_t - gt_t).view(-1, 501, 2)
            tw = torch.ones_like(err)
            if beta_time > 1.0: tw[:, 300:, :] *= beta_time
            if focal_gamma > 0:
                loss = ((err.abs()+1e-3).pow(focal_gamma) * err.pow(2) * tw).mean()
            else:
                loss = (err.pow(2) * tw).mean()
            loss.backward(); opt.step()
            run += loss.item() * xs.size(0)
        tl = run / n_train
        model.eval(); rv = 0.0
        with torch.no_grad():
            for xs, ys_s, _ in val_dl:
                xs, ys_s = xs.to(dev), ys_s.to(dev)
                ps = model(xs)
                e = (ps*y_range+y_min - (ys_s*y_range+y_min)).view(-1,501,2)
                tw = torch.ones_like(e)
                if beta_time > 1.0: tw[:,300:,:] *= beta_time
                if focal_gamma > 0:
                    vl = ((e.abs()+1e-3).pow(focal_gamma)*e.pow(2)*tw).mean()
                else:
                    vl = (e.pow(2)*tw).mean()
                rv += vl.item() * xs.size(0)
        val_l = rv / n_val; sched.step(val_l)
        history.append((ep, tl, val_l))
        print(f"  [{ep:02d}] Train={tl:.5f} Val={val_l:.5f}", end="")
        if val_l < best_val:
            best_val = val_l; wait = 0
            torch.save(model.state_dict(), save_path); print(f" -> saved")
        else:
            wait += 1; print()
            if wait >= patience: print(f"  Early stop at {ep}"); break
    return best_val, history


def evaluate_on_test(model, t_inp, t_out, xsc, ysc, dev):
    model.eval(); errs = []; bs = 256
    with torch.no_grad():
        for i in range(0, len(t_inp), bs):
            bi, bg = t_inp[i:i+bs], t_out[i:i+bs]
            inp_s = xsc.transform(bi)
            pred_s = model(torch.tensor(inp_s, dtype=torch.float32).to(dev))
            pred = ysc.inverse_transform(pred_s.cpu().numpy()).reshape(-1,501,2)
            errs.extend(((bg - pred)**2).mean(axis=(1,2)).tolist())
    return np.array(errs)


def compute_train_errors(model, dataset, xsc, ysc, dev):
    model.eval(); dl = DataLoader(dataset, batch_size=2048, shuffle=False); errs = []
    with torch.no_grad():
        for xs, ys_s, ys_raw in tqdm(dl, desc="Train error calc"):
            pred = ysc.inverse_transform(model(xs.to(dev)).cpu().numpy())
            errs.extend(((ys_raw.numpy() - pred)**2).mean(axis=1).tolist())
    return np.array(errs)


def save_errors_csv(errors, inputs, path):
    records = []
    for p, e in zip(inputs, errors):
        records.append({'wx':p[0],'wy':p[1],'lam':p[2],'vx0':p[3],'vy0':p[4],'prediction_error':e})
    pd.DataFrame(records).to_csv(path, index=False)
    print(f"  -> {path} ({len(records):,} samples)")


if __name__ == "__main__":
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {dev}\n")

    # 1. 데이터 로드
    inp_f = sorted(glob.glob(os.path.join(DATA_DIR, "inputs_batch_*.npy")))
    out_f = sorted(glob.glob(os.path.join(DATA_DIR, "xy_batch_*.npy")))
    all_inp = np.concatenate([np.load(f) for f in inp_f], axis=0)
    all_out = np.concatenate([np.load(f) for f in out_f], axis=0)
    print(f"Train data: {len(all_inp):,} samples, shape={all_inp.shape}")

    test_inp = np.load(os.path.join(TEST_DIR, "test_inputs.npy"))
    test_out = np.load(os.path.join(TEST_DIR, "test_xy.npy"))
    print(f"Test data: {len(test_inp):,} samples")

    ftle = np.load(FTLE_PATH)
    print(f"FTLE: {len(ftle):,}, mean={ftle.mean():.4f}, max={ftle.max():.4f}")

    # 2. 스케일러
    xsc, ysc = MinMaxScaler(), MinMaxScaler()
    xsc.fit(all_inp); ysc.fit(all_out.reshape(len(all_out), -1))
    joblib.dump({'x': xsc, 'y': ysc}, SCALER_SAVE)

    y_range = torch.tensor(ysc.data_range_, dtype=torch.float32, device=dev)
    y_min   = torch.tensor(ysc.data_min_,   dtype=torch.float32, device=dev)

    # 3. Train/Val 분할
    N = len(all_inp); indices = np.arange(N)
    np.random.seed(SEED); np.random.shuffle(indices)
    val_size = int(N * 0.1)
    val_idx, train_idx = indices[:val_size], indices[val_size:]

    train_ds = HenonDataset(all_inp[train_idx], all_out[train_idx], xsc, ysc)
    val_ds   = HenonDataset(all_inp[val_idx], all_out[val_idx], xsc, ysc)
    full_ds  = HenonDataset(all_inp, all_out, xsc, ysc)
    train_dl_uniform = DataLoader(train_ds, BATCH_SIZE, shuffle=True)
    val_dl = DataLoader(val_ds, BATCH_SIZE*2, shuffle=False)
    print(f"Train: {len(train_ds):,} | Val: {len(val_ds):,}")

    # Phase 0: Baseline
    model_bl = DNN().to(dev)
    _, bl_hist = train_model(model_bl, train_dl_uniform, val_dl, len(train_ds), len(val_ds),
                             y_range, y_min, 1.0, 0.0, BL_LR, BL_EPOCHS, BL_PATIENCE,
                             BL_SAVE, dev, "Phase 0: Baseline (MSE, uniform)")
    model_bl.load_state_dict(torch.load(BL_SAVE, map_location=dev, weights_only=True))
    bl_errs = evaluate_on_test(model_bl, test_inp, test_out, xsc, ysc, dev)
    save_errors_csv(bl_errs, test_inp, BL_ERR_CSV)

    # Phase 0.5: 가중치 맵
    print(f"\n{'='*60}\n Phase 0.5: Weight map generation\n{'='*60}")
    train_errs = compute_train_errors(model_bl, full_ds, xsc, ysc, dev)
    save_errors_csv(train_errs, all_inp, TRAIN_ERR_CSV)
    ftle_n = ftle / ftle.max() if ftle.max() > 0 else ftle
    err_n  = train_errs / train_errs.max() if train_errs.max() > 0 else train_errs
    raw_w = ALPHA_FTLE * ftle_n + (1-ALPHA_FTLE) * err_n
    raw_w = np.clip(raw_w / raw_w.mean(), 0.1, 20.0)
    np.save(WEIGHTS_SAVE, raw_w.astype(np.float32))

    # Phase 1: Proposed
    weights_train = torch.from_numpy(raw_w[train_idx].astype(np.float64))
    sampler = WeightedRandomSampler(weights_train, len(train_ds), replacement=True)
    train_dl_weighted = DataLoader(train_ds, BATCH_SIZE, sampler=sampler)

    model_pr = DNN().to(dev)
    model_pr.load_state_dict(torch.load(BL_SAVE, map_location=dev, weights_only=True))
    _, pr_hist = train_model(model_pr, train_dl_weighted, val_dl, len(train_ds), len(val_ds),
                             y_range, y_min, BETA_TIME, FOCAL_GAMMA, PR_LR, PR_EPOCHS, PR_PATIENCE,
                             PR_SAVE, dev, "Phase 1: Proposed (FTLE+Time+Focal)")
    model_pr.load_state_dict(torch.load(PR_SAVE, map_location=dev, weights_only=True))
    pr_errs = evaluate_on_test(model_pr, test_inp, test_out, xsc, ysc, dev)
    save_errors_csv(pr_errs, test_inp, PR_ERR_CSV)

    # 최종 비교
    print(f"\n{'='*60}\n Final Comparison (V2: 300K+ data)\n{'='*60}")
    print(f"{'Metric':<15} {'Baseline':>12} {'Proposed':>12} {'Delta':>12}")
    print("-"*55)
    for name, fn in [("Mean MSE", lambda e: e.mean()), ("Median", lambda e: np.median(e)),
                     ("p95", lambda e: np.percentile(e,95)), ("p99", lambda e: np.percentile(e,99)),
                     ("Max", lambda e: e.max())]:
        bv, pv = fn(bl_errs), fn(pr_errs)
        print(f"  {name:<13} {bv:>12.6f} {pv:>12.6f} {(pv-bv)/bv*100:>+11.1f}%")

    # 학습 커브 저장
    for name, hist in [("baseline", bl_hist), ("proposed", pr_hist)]:
        pd.DataFrame(hist, columns=['epoch','train_loss','val_loss']).to_csv(
            f"{OUT_DIR}/training_history_henon_{name}_v2.csv", index=False)

    fig, axes = plt.subplots(1,2,figsize=(14,5))
    for ax,(nm,h,c) in zip(axes,[("Baseline",bl_hist,'#4FC3F7'),("Proposed",pr_hist,'#EF5350')]):
        ax.plot([x[0] for x in h],[x[1] for x in h],'-',color=c,alpha=0.7,label='Train')
        ax.plot([x[0] for x in h],[x[2] for x in h],'-',color='#66BB6A',alpha=0.9,label='Val')
        ax.set_title(f'{nm} (V2)'); ax.legend(); ax.grid(True,alpha=0.3)
    plt.tight_layout(); plt.savefig(f'{OUT_DIR}/training_curves_v2.png', dpi=150)
    print(f"\nAll done! Results in {OUT_DIR}/")
