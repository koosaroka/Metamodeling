"""step3_henon_pipeline_v3.py - V3(100만) 학습 파이프라인"""
import random, os, glob, torch, torch.nn as nn, torch.optim as optim
import numpy as np, pandas as pd, joblib
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.preprocessing import MinMaxScaler
from tqdm import tqdm
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED); torch.backends.cudnn.deterministic=True

WORK_DIR = os.path.dirname(os.path.abspath(__file__)); os.chdir(WORK_DIR)
DATA_DIR, TEST_DIR = "data_henon_v3", "data_henon_test"
OUT_DIR = "results_henon_heiles_v3"; os.makedirs(OUT_DIR, exist_ok=True)
FTLE_PATH = f"{OUT_DIR}/henon_ftle_values_v3.npy"
BATCH_SIZE, BETA_TIME, FOCAL_GAMMA, ALPHA_FTLE = 2048, 1.2, 0.5, 0.6
BL_EPOCHS, BL_PATIENCE, BL_LR = 100, 15, 1e-3
PR_EPOCHS, PR_PATIENCE, PR_LR = 80, 10, 1e-4
BL_SAVE, PR_SAVE = f"{OUT_DIR}/best_bl_v3.pth", f"{OUT_DIR}/best_pr_v3.pth"
SCALER_SAVE = f"{OUT_DIR}/scalers_v3.pkl"

class DNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(5,256),nn.ReLU(),nn.Linear(256,512),nn.ReLU(),
                                 nn.Linear(512,1024),nn.ReLU(),nn.Linear(1024,1002))
    def forward(self, x): return self.net(x)

class DS(Dataset):
    def __init__(self, inp, out, xsc, ysc):
        self.inp, self.out, self.xsc, self.ysc = inp, out, xsc, ysc
    def __len__(self): return len(self.inp)
    def __getitem__(self, i):
        x = self.inp[i].reshape(1,-1); y = self.out[i].flatten().reshape(1,-1)
        return (torch.from_numpy(self.xsc.transform(x)[0]).float(),
                torch.from_numpy(self.ysc.transform(y)[0]).float(),
                torch.from_numpy(y[0]).float())

def train_model(model, tdl, vdl, nt, nv, yr, ym, bt, fg, lr, me, pat, sp, dev, lab=""):
    opt=optim.Adam(model.parameters(),lr=lr)
    sch=optim.lr_scheduler.ReduceLROnPlateau(opt,'min',factor=0.5,patience=3)
    bv,w,hist=float('inf'),0,[]
    print(f"\n{'='*60}\n {lab}\n{'='*60}")
    for ep in range(1,me+1):
        model.train(); run=0.0
        for xs,ys,_ in tqdm(tdl,desc=f"E{ep:02d}",leave=True):
            xs,ys=xs.to(dev),ys.to(dev); opt.zero_grad()
            e=(model(xs)*yr+ym-(ys*yr+ym)).view(-1,501,2)
            tw=torch.ones_like(e)
            if bt>1: tw[:,300:,:]*=bt
            loss=((e.abs()+1e-3).pow(fg)*e.pow(2)*tw).mean() if fg>0 else (e.pow(2)*tw).mean()
            loss.backward(); opt.step(); run+=loss.item()*xs.size(0)
        tl=run/nt; model.eval(); rv=0.0
        with torch.no_grad():
            for xs,ys,_ in vdl:
                xs,ys=xs.to(dev),ys.to(dev)
                e=(model(xs)*yr+ym-(ys*yr+ym)).view(-1,501,2)
                tw=torch.ones_like(e)
                if bt>1: tw[:,300:,:]*=bt
                vl=((e.abs()+1e-3).pow(fg)*e.pow(2)*tw).mean() if fg>0 else (e.pow(2)*tw).mean()
                rv+=vl.item()*xs.size(0)
        vl=rv/nv; sch.step(vl); hist.append((ep,tl,vl))
        print(f"  [{ep:02d}] T={tl:.5f} V={vl:.5f}",end="")
        if vl<bv: bv=vl;w=0;torch.save(model.state_dict(),sp);print(" *")
        else: w+=1;print();
        if w>=pat: print(f"  Early stop {ep}"); break
    return bv,hist

def eval_test(model, ti, to, xsc, ysc, dev):
    model.eval(); errs=[]
    with torch.no_grad():
        for i in range(0,len(ti),256):
            bi,bg=ti[i:i+256],to[i:i+256]
            p=ysc.inverse_transform(model(torch.tensor(xsc.transform(bi),dtype=torch.float32).to(dev)).cpu().numpy()).reshape(-1,501,2)
            errs.extend(((bg-p)**2).mean(axis=(1,2)).tolist())
    return np.array(errs)

def train_errs(model, ds, xsc, ysc, dev):
    model.eval(); dl=DataLoader(ds,batch_size=4096,shuffle=False); errs=[]
    with torch.no_grad():
        for xs,_,yr in tqdm(dl,desc="TrainErr"):
            p=ysc.inverse_transform(model(xs.to(dev)).cpu().numpy())
            errs.extend(((yr.numpy()-p)**2).mean(axis=1).tolist())
    return np.array(errs)

if __name__ == "__main__":
    dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); print(f"Device: {dev}")
    ai=np.concatenate([np.load(f) for f in sorted(glob.glob(f"{DATA_DIR}/inputs_batch_*.npy"))])
    ao=np.concatenate([np.load(f) for f in sorted(glob.glob(f"{DATA_DIR}/xy_batch_*.npy"))])
    ti=np.load(f"{TEST_DIR}/test_inputs.npy"); to=np.load(f"{TEST_DIR}/test_xy.npy")
    ftle=np.load(FTLE_PATH)
    print(f"Train:{len(ai):,} Test:{len(ti):,} FTLE:{len(ftle):,}")
    xsc,ysc=MinMaxScaler(),MinMaxScaler(); xsc.fit(ai); ysc.fit(ao.reshape(len(ao),-1))
    joblib.dump({'x':xsc,'y':ysc},SCALER_SAVE)
    yr=torch.tensor(ysc.data_range_,dtype=torch.float32,device=dev)
    ym=torch.tensor(ysc.data_min_,dtype=torch.float32,device=dev)
    N=len(ai); idx=np.arange(N); np.random.seed(SEED); np.random.shuffle(idx)
    vs=int(N*0.1); vi,tri=idx[:vs],idx[vs:]
    tds=DS(ai[tri],ao[tri],xsc,ysc); vds=DS(ai[vi],ao[vi],xsc,ysc); fds=DS(ai,ao,xsc,ysc)
    tdl=DataLoader(tds,BATCH_SIZE,shuffle=True); vdl=DataLoader(vds,BATCH_SIZE*2,shuffle=False)
    print(f"Train:{len(tds):,} Val:{len(vds):,}")

    # Baseline
    mbl=DNN().to(dev)
    _,bh=train_model(mbl,tdl,vdl,len(tds),len(vds),yr,ym,1.0,0.0,BL_LR,BL_EPOCHS,BL_PATIENCE,BL_SAVE,dev,"Phase0:Baseline")
    mbl.load_state_dict(torch.load(BL_SAVE,map_location=dev,weights_only=True))
    be=eval_test(mbl,ti,to,xsc,ysc,dev)
    pd.DataFrame({'prediction_error':be}).to_csv(f"{OUT_DIR}/Test_bl_v3.csv",index=False)

    # Weights
    te=train_errs(mbl,fds,xsc,ysc,dev)
    fn=ftle/ftle.max() if ftle.max()>0 else ftle; en=te/te.max() if te.max()>0 else te
    rw=np.clip((ALPHA_FTLE*fn+(1-ALPHA_FTLE)*en)/(ALPHA_FTLE*fn+(1-ALPHA_FTLE)*en).mean(),0.1,20.0)

    # Proposed
    wt=torch.from_numpy(rw[tri].astype(np.float64))
    sam=WeightedRandomSampler(wt,len(tds),replacement=True)
    tdlw=DataLoader(tds,BATCH_SIZE,sampler=sam)
    mpr=DNN().to(dev); mpr.load_state_dict(torch.load(BL_SAVE,map_location=dev,weights_only=True))
    _,ph=train_model(mpr,tdlw,vdl,len(tds),len(vds),yr,ym,BETA_TIME,FOCAL_GAMMA,PR_LR,PR_EPOCHS,PR_PATIENCE,PR_SAVE,dev,"Phase1:Proposed")
    mpr.load_state_dict(torch.load(PR_SAVE,map_location=dev,weights_only=True))
    pe=eval_test(mpr,ti,to,xsc,ysc,dev)
    pd.DataFrame({'prediction_error':pe}).to_csv(f"{OUT_DIR}/Test_pr_v3.csv",index=False)

    # Summary
    print(f"\n{'='*60}\n Final (V3: 1M data)\n{'='*60}")
    for n,fn in [("Mean",lambda e:e.mean()),("Median",lambda e:np.median(e)),
                 ("P95",lambda e:np.percentile(e,95)),("P99",lambda e:np.percentile(e,99)),("Max",lambda e:e.max())]:
        bv,pv=fn(be),fn(pe); print(f"  {n:8s} B={bv:.6f} P={pv:.6f} ({(1-pv/bv)*100:+.1f}%)")
    print(f"  WinRate: {(pe<be).sum()/len(be)*100:.1f}%")
    # curves
    for nm,h in [("bl",bh),("pr",ph)]:
        pd.DataFrame(h,columns=['ep','tl','vl']).to_csv(f"{OUT_DIR}/hist_{nm}_v3.csv",index=False)
    print("Done!")
