"""
Hénon-Heiles 카오스 비율 테스트 (위치 고정, 속도 변동 구조)
"""
import numpy as np
from scipy.integrate import solve_ivp
from itertools import product
from tqdm import tqdm

def hh(t, s, wx, wy, lam):
    x, y, vx, vy = s
    return [vx, vy, -wx**2*x-2*lam*x*y, -wy**2*y-lam*(x**2-y**2)]

def escape_energy(wx, wy, lam):
    V1 = wy**6/(6*lam**2)
    V2 = wx**4*(3*wy**2+wx**2)/(24*lam**2)
    return min(V1, V2)

# 이중 진자 구조: 위치 고정, 속도 변동
X0_FIXED = 0.0
Y0_FIXED = 0.0

wx_g  = np.linspace(0.9, 1.3, 4)
wy_g  = np.linspace(0.9, 1.3, 4)
lam_g = np.linspace(0.5, 1.1, 4)
vx_g  = np.linspace(-0.40, 0.40, 4)
vy_g  = np.linspace(-0.40, 0.40, 4)

combos = list(product(wx_g, wy_g, lam_g, vx_g, vy_g))
print(f"Total combos: {len(combos)}")
print(f"Fixed: x0={X0_FIXED}, y0={Y0_FIXED}")

T = 300
DELTA = 1e-9

n_total = 0; n_chaos = 0; n_escape = 0

for wx, wy, lam, vx0, vy0 in tqdm(combos, desc="Simulating"):
    if vx0 == 0 and vy0 == 0:
        continue
    
    # 에너지 기반 사전 필터링 (탈출 에너지를 초과하면 무조건 탈출)
    E = 0.5*(vx0**2 + vy0**2)
    Ee = escape_energy(wx, wy, lam)
    if E >= Ee:
        n_escape += 1
        n_total += 1
        continue
        
    s0 = [X0_FIXED, Y0_FIXED, vx0, vy0]
    s0p = [X0_FIXED+DELTA, Y0_FIXED, vx0, vy0]
    
    t_eval_pts = np.linspace(0, T, 1000)
    
    sol = solve_ivp(hh, (0, T), s0, args=(wx,wy,lam),
                    method='DOP853', t_eval=t_eval_pts,
                    rtol=1e-12, atol=1e-14)
    
    if sol.status != 0 or len(sol.t) < 500:
        n_escape += 1; n_total += 1; continue
    
    max_disp = np.max(np.sqrt(sol.y[0]**2 + sol.y[1]**2))
    if max_disp > 10:
        n_escape += 1; n_total += 1; continue
    
    sol_p = solve_ivp(hh, (0, T), s0p, args=(wx,wy,lam),
                      method='DOP853', t_eval=t_eval_pts,
                      rtol=1e-12, atol=1e-14)
    
    if sol_p.status != 0 or len(sol_p.t) != len(sol.t):
        n_escape += 1; n_total += 1; continue
    
    div = np.sqrt((sol.y[0]-sol_p.y[0])**2 + (sol.y[1]-sol_p.y[1])**2)
    max_div = div[-1]
    
    is_chaos = max_div > 0.001
    if is_chaos:
        n_chaos += 1
    n_total += 1

print(f"\n{'='*50}")
print(f"Results:")
print(f"  Total: {n_total}")
print(f"  Escaped: {n_escape} ({n_escape/n_total*100:.1f}%)")
print(f"  Chaotic: {n_chaos} ({n_chaos/n_total*100:.1f}%)")
print(f"  Regular: {n_total-n_chaos-n_escape} ({(n_total-n_chaos-n_escape)/n_total*100:.1f}%)")
print(f"\nCompare: Double pendulum chaotic fraction ~6%")
