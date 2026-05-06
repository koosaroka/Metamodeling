"""
무지성 격자: 카오스 비율 확인
이중 진자처럼 변수 범위 잡고 격자 만들어서 시뮬레이션 후 카오스 비율 체크
"""
import numpy as np
from scipy.integrate import solve_ivp
from itertools import product
from tqdm import tqdm

def hh(t, s, wx, wy, lam):
    x, y, vx, vy = s
    return [vx, vy, -wx**2*x - 2*lam*x*y, -wy**2*y - lam*(x**2 - y**2)]

# ═══════════════════════════════════════════════
# 무지성 범위 (이중진자처럼 그냥 잡기)
# ═══════════════════════════════════════════════
wx_vals  = np.linspace(0.8, 1.3, 5)
wy_vals  = np.linspace(0.8, 1.3, 5)
lam_vals = np.linspace(0.5, 1.5, 5)
x0_vals  = np.linspace(-0.3, 0.3, 5)
y0_vals  = np.linspace(-0.2, 0.2, 5)

# 초기 속도 고정 (이중진자의 theta=1.6 역할)
VX0_FIXED = 0.20
VY0_FIXED = 0.20

combos = list(product(wx_vals, wy_vals, lam_vals, x0_vals, y0_vals))
print(f"Total combos: {len(combos)}")
print(f"Fixed velocity: vx0={VX0_FIXED}, vy0={VY0_FIXED}")

T = 300
dt = 0.01
DELTA = 1e-9

n_total = 0; n_chaos = 0; n_escape = 0
chaos_ratios = []

for wx, wy, lam, x0, y0 in tqdm(combos, desc="Simulating"):
    s0 = [x0, y0, VX0_FIXED, VY0_FIXED]
    s0p = [x0+DELTA, y0, VX0_FIXED, VY0_FIXED]
    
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
