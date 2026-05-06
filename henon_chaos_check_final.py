"""
생성된 데이터셋의 실제 카오스 비율 확인
- 랜덤 1,000개 샘플링
- 섭동 테스트 (T=300) 수행하여 발산 여부 체크
"""
import numpy as np
import glob
from scipy.integrate import solve_ivp
from tqdm import tqdm

def hh(t, s, wx, wy, lam):
    x, y, vx, vy = s
    return [vx, vy, -wx**2*x-2*lam*x*y, -wy**2*y-lam*(x**2-y**2)]

# 데이터 로드
data_dir = r'c:\Users\user\Desktop\메타모델링\메타모델링 실습\CDE학회\좌표로 예측\data_henon'
inp_files = sorted(glob.glob(f'{data_dir}/inputs_batch_*.npy'))
inputs = np.concatenate([np.load(f) for f in inp_files], axis=0)

print(f"Total valid samples loaded: {len(inputs):,}")

# 랜덤 1000개 샘플링
rng = np.random.default_rng(42)
sample_size = 1000
idx = rng.choice(len(inputs), sample_size, replace=False)
samples = inputs[idx]

X0_FIXED = 0.0
Y0_FIXED = 0.0
T = 300
DELTA = 1e-9

n_chaos = 0
n_total = 0

for wx, wy, lam, vx0, vy0 in tqdm(samples, desc="Checking chaos ratio"):
    s0 = [X0_FIXED, Y0_FIXED, vx0, vy0]
    s0p = [X0_FIXED+DELTA, Y0_FIXED, vx0, vy0]
    
    sol = solve_ivp(hh, (0, T), s0, args=(wx,wy,lam),
                    method='DOP853', t_eval=[T], rtol=1e-12, atol=1e-14)
    sol_p = solve_ivp(hh, (0, T), s0p, args=(wx,wy,lam),
                      method='DOP853', t_eval=[T], rtol=1e-12, atol=1e-14)
    
    if sol.status == 0 and sol_p.status == 0:
        div = np.sqrt((sol.y[0]-sol_p.y[0])**2 + (sol.y[1]-sol_p.y[1])**2)
        if div[-1] > 0.001:
            n_chaos += 1
        n_total += 1

print(f"\n{'='*50}")
print(f"Sample size: {n_total} (Valid out of {sample_size})")
print(f"Chaotic cases: {n_chaos}")
print(f"Chaos Ratio: {n_chaos/n_total*100:.2f}%")
print(f"\nNote: Double pendulum benchmark was ~6%")
