"""
하이퍼파라미터 탐색 스크립트
- 목표: 평균 오차를 Baseline 수준으로 유지하면서 꼬리 오차를 줄이는 sweet spot 탐색
- alpha, beta, gamma_rod, gamma_focal 조합을 격자 탐색
Usage: python hyperparam_search.py
"""
import torch, numpy as np, pandas as pd, glob, os, joblib, matplotlib.pyplot as plt
import torch.nn as nn, torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset, WeightedRandomSampler
from sklearn.model_selection import StratifiedShuffleSplit
from scipy.integrate import solve_ivp
from tqdm import tqdm
from itertools import product as iter_product
import json

WORK_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(WORK_DIR)

# ─── 1. 설정 ───
DATA_DIR       = "data_joblib_xy"
CSV_ERR        = "prediction_errors_xy.csv"
SCALER_PATH    = "scalers_baseline.pkl"
PRETRAIN_PATH  = "best_weighted_ftle_phys_v4.pth"   # Phase 2 체크포인트에서 시작

BATCH_SIZE = 1024
MAX_EPOCH  = 8
PATIENCE   = 3

# ─── 2. 탐색할 하이퍼파라미터 격자 ───
SEARCH_GRID = {
    "beta_time":    [1.0, 1.1, 1.2, 1.5],     # 시간 가중치 (1.0 = 없음)
    "gamma_rod":    [0.03, 0.06, 0.1],          # 링크 길이 제약 강도
    "focal_gamma":  [0.0, 0.3, 0.5],            # Focal 감쇄 (0.0 = 표준 MSE)
    "lr":           [3e-5],                      # 학습률 (고정)
}

# FTLE 가중치 파일 (alpha는 이미 적용되어 있으므로 여기서는 고정)
WEIGHTS_NPY = "sample_weights_xy_ftle0.6,0.45.npy"

# ─── 3. 모델 & 데이터셋 정의 ───
class DNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(6, 256), nn.ReLU(),
            nn.Linear(256, 512), nn.ReLU(),
            nn.Linear(512, 1024), nn.ReLU(),
            nn.Linear(1024, 2004)
        )
    def forward(self, x): return self.net(x)

class PendulumXY(Dataset):
    def __init__(self, ddir, xs, ys):
        self.ins = sorted(glob.glob(os.path.join(ddir, 'inputs_batch_*.npy')))
        self.out = sorted(glob.glob(os.path.join(ddir, 'xy_batch_*.npy')))
        self.xs, self.ys = xs, ys
        per = [len(np.load(f, mmap_mode='r')) for f in self.ins]
        self.cum = np.cumsum(per)
        self.N = self.cum[-1]
    def __len__(self): return self.N
    def __getitem__(self, idx):
        f = np.searchsorted(self.cum, idx, side='right')
        loc = idx if f == 0 else idx - self.cum[f-1]
        x = np.load(self.ins[f], mmap_mode='r')[loc].reshape(1, -1)
        y = np.load(self.out[f], mmap_mode='r')[loc].flatten().reshape(1, -1)
        return (torch.from_numpy(self.xs.transform(x)[0]).float(),
                torch.from_numpy(self.ys.transform(y)[0]).float(),
                torch.from_numpy(y[0]).float())

# ─── 4. 테스트 함수 (15,625건 전체 검증) ───
g_val = 9.81
theta1_0, theta2_0 = 1.6, 1.6

def ode(t, y, L1, L2, m1, m2):
    th1, th2, w1, w2 = y
    d = th1 - th2
    sd, cd = np.sin(d), np.cos(d)
    den = m1 + m2 * sd**2
    dw1 = (m2*g_val*np.sin(th2)*cd - m2*sd*(L1*w1**2*cd + L2*w2**2) 
           - (m1+m2)*g_val*np.sin(th1)) / (L1*den)
    dw2 = ((m1+m2)*(L1*w1**2*sd - g_val*np.sin(th2) + g_val*np.sin(th1)*cd)
           + m2*L2*w2**2*sd*cd) / (L2*den)
    return [w1, w2, dw1, dw2]

def evaluate_model(model, xsc, ysc, dev, n_grid=5):
    """테스트 격자에서 평가 — 원본과 동일한 5^6=15625건"""
    L1v = np.linspace(1.0, 3.0, n_grid)
    L2v = np.linspace(3.0, 5.0, n_grid)
    m1v = np.linspace(1.0, 4.0, n_grid)
    m2v = np.linspace(0.5, 3.0, n_grid)
    w1v = np.linspace(0.0, 0.1, n_grid)
    w2v = np.linspace(0.3, 0.5, n_grid)
    
    t_eval = np.arange(0, 5.01, 0.01)
    combos = list(iter_product(L1v, L2v, m1v, m2v, w1v, w2v))
    
    errors = []
    model.eval()
    with torch.no_grad():
        for params in combos:
            L1, L2, m1, m2, w1, w2 = params
            # Ground truth
            y0 = [theta1_0, theta2_0, w1, w2]
            sol = solve_ivp(ode, [0, 5], y0, t_eval=t_eval, args=(L1, L2, m1, m2))
            th1, th2 = sol.y[0], sol.y[1]
            x1 = L1*np.sin(th1); y1 = -L1*np.cos(th1)
            x2 = x1 + L2*np.sin(th2); y2 = y1 - L2*np.cos(th2)
            gt = np.stack([x1, y1, x2, y2], axis=-1)  # (501,4)
            
            # Prediction
            inp = xsc.transform(np.array(params).reshape(1, -1))
            pred_s = model(torch.tensor(inp, dtype=torch.float32).to(dev))
            pred = ysc.inverse_transform(pred_s.cpu().numpy()).reshape(501, 4)
            
            err = ((gt - pred) ** 2).mean()
            errors.append(err)
    
    errors = np.array(errors)
    return {
        "mean": errors.mean(),
        "std": errors.std(),
        "p95": np.percentile(errors, 95),
        "p99": np.percentile(errors, 99),
        "max": errors.max(),
        "gt024": (errors > 0.24).mean() * 100,
        "gt050": (errors > 0.50).mean() * 100,
    }

# ─── 5. 메인 탐색 루프 ───
if __name__ == "__main__":
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {dev}")
    
    scalers = joblib.load(SCALER_PATH)
    xsc, ysc = scalers['x'], scalers['y']
    full = PendulumXY(DATA_DIR, xsc, ysc)
    
    x_scale = torch.tensor(xsc.scale_, dtype=torch.float32, device=dev)
    x_mean  = torch.tensor(xsc.mean_,  dtype=torch.float32, device=dev)
    y_scale = torch.tensor(ysc.scale_, dtype=torch.float32, device=dev)
    y_mean  = torch.tensor(ysc.mean_,  dtype=torch.float32, device=dev)
    
    # Data split
    err_df = pd.read_csv(CSV_ERR, usecols=['prediction_error'])
    labels = (err_df['prediction_error'] > err_df['prediction_error'].quantile(0.95)).astype(int)
    train_idx, val_idx = next(StratifiedShuffleSplit(1, test_size=0.10, random_state=42)
                              .split(np.zeros(len(labels)), labels))
    train_ds = Subset(full, train_idx)
    val_ds   = Subset(full, val_idx)
    
    weights = torch.from_numpy(np.load(WEIGHTS_NPY))[train_idx]
    sampler = WeightedRandomSampler(weights, len(train_ds), replacement=True)
    train_dl = DataLoader(train_ds, BATCH_SIZE, sampler=sampler)
    val_dl   = DataLoader(val_ds, BATCH_SIZE * 2, shuffle=False)
    
    # 격자 조합 생성
    keys = list(SEARCH_GRID.keys())
    combos = list(iter_product(*SEARCH_GRID.values()))
    print(f"총 {len(combos)}개 조합 탐색")
    
    results = []
    
    for ci, combo in enumerate(combos):
        hp = dict(zip(keys, combo))
        BETA  = hp['beta_time']
        GAMMA = hp['gamma_rod']
        FG    = hp['focal_gamma']
        LR    = hp['lr']
        
        tag = f"b{BETA}_g{GAMMA}_f{FG}"
        print(f"\n{'='*60}")
        print(f"[{ci+1}/{len(combos)}] {tag}")
        print(f"  beta_time={BETA}, gamma_rod={GAMMA}, focal_gamma={FG}, lr={LR}")
        
        # 모델 초기화 (v4 체크포인트부터 시작)
        model = DNN().to(dev)
        model.load_state_dict(torch.load(PRETRAIN_PATH, map_location=dev, weights_only=True))
        opt = optim.Adam(model.parameters(), lr=LR)
        
        best_val, wait = float('inf'), 0
        save_path = f"hp_search_{tag}.pth"
        
        for ep in range(1, MAX_EPOCH + 1):
            model.train()
            run = 0.0
            for xs, ys_s, _ in train_dl:
                xs, ys_s = xs.to(dev), ys_s.to(dev)
                opt.zero_grad()
                
                pred_s = model(xs)
                pred_t = pred_s * y_scale + y_mean
                gt_t   = ys_s * y_scale + y_mean
                p = pred_t.view(-1, 501, 4)
                t = gt_t.view(-1, 501, 4)
                
                err = p - t
                tw = torch.ones_like(err)
                tw[:, 300:, :] *= BETA
                
                if FG > 0:
                    w = (err.abs() + 1e-3).pow(FG)
                    mse_loss = (w * err.pow(2) * tw).mean()
                else:
                    mse_loss = (err.pow(2) * tw).mean()
                
                L1_v = xs[:, 0] * x_scale[0] + x_mean[0]
                L2_v = xs[:, 1] * x_scale[1] + x_mean[1]
                L1_v, L2_v = L1_v.view(-1, 1), L2_v.view(-1, 1)
                x1, y1, x2, y2 = p[:,:,0], p[:,:,1], p[:,:,2], p[:,:,3]
                rod = ((torch.sqrt(x1**2 + y1**2) - L1_v).pow(2) +
                       (torch.sqrt((x2-x1)**2 + (y2-y1)**2) - L2_v).pow(2)).mean()
                
                loss = mse_loss + GAMMA * rod
                loss.backward()
                opt.step()
                run += loss.item() * xs.size(0)
            
            train_loss = run / len(train_ds)
            
            # Validation
            model.eval()
            run = 0.0
            with torch.no_grad():
                for xs, ys_s, _ in val_dl:
                    xs, ys_s = xs.to(dev), ys_s.to(dev)
                    pred_s = model(xs)
                    pred_t = pred_s * y_scale + y_mean
                    gt_t = ys_s * y_scale + y_mean
                    p = pred_t.view(-1, 501, 4)
                    t = gt_t.view(-1, 501, 4)
                    err = p - t
                    tw = torch.ones_like(err)
                    tw[:, 300:, :] *= BETA
                    if FG > 0:
                        w = (err.abs() + 1e-3).pow(FG)
                        mse_loss = (w * err.pow(2) * tw).mean()
                    else:
                        mse_loss = (err.pow(2) * tw).mean()
                    L1_v = xs[:, 0] * x_scale[0] + x_mean[0]
                    L2_v = xs[:, 1] * x_scale[1] + x_mean[1]
                    L1_v, L2_v = L1_v.view(-1, 1), L2_v.view(-1, 1)
                    x1, y1, x2, y2 = p[:,:,0], p[:,:,1], p[:,:,2], p[:,:,3]
                    rod = ((torch.sqrt(x1**2 + y1**2) - L1_v).pow(2) +
                           (torch.sqrt((x2-x1)**2 + (y2-y1)**2) - L2_v).pow(2)).mean()
                    run += (mse_loss + GAMMA * rod).item() * xs.size(0)
            
            val_loss = run / len(val_ds)
            print(f"  E{ep:02d} Train={train_loss:.5f} Val={val_loss:.5f}", end="")
            
            if val_loss < best_val:
                best_val, wait = val_loss, 0
                torch.save(model.state_dict(), save_path)
                print(" ✓ saved")
            else:
                wait += 1
                print()
                if wait >= PATIENCE:
                    print(f"  Early stop at epoch {ep}")
                    break
        
        # 테스트 평가 (15,625건) — 시간이 오래 걸릴 수 있음
        print(f"  Evaluating on 15,625 test cases...")
        model.load_state_dict(torch.load(save_path, map_location=dev, weights_only=True))
        metrics = evaluate_model(model, xsc, ysc, dev, n_grid=5)
        
        result = {**hp, **metrics, "best_val": best_val, "tag": tag}
        results.append(result)
        
        print(f"  Results: Mean={metrics['mean']:.6f}, Max={metrics['max']:.4f}, "
              f">0.24={metrics['gt024']:.3f}%, >0.5={metrics['gt050']:.3f}%")
    
    # 결과 저장
    res_df = pd.DataFrame(results)
    res_df.to_csv("hyperparam_search_results.csv", index=False)
    
    print("\n" + "=" * 60)
    print("탐색 완료! 결과 저장: hyperparam_search_results.csv")
    print("=" * 60)
    print("\n--- 전체 결과 (Mean 기준 정렬) ---")
    print(res_df.sort_values('mean')[['tag', 'mean', 'max', 'gt024', 'gt050']].to_string(index=False))
    
    print("\n--- 전체 결과 (>0.24 Ratio 기준 정렬) ---")
    print(res_df.sort_values('gt024')[['tag', 'mean', 'max', 'gt024', 'gt050']].to_string(index=False))
