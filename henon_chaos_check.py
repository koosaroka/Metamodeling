"""
설정 F 범위에서 실제 카오스를 보이는 케이스를 찾아서 시각화
"""
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'Malgun Gothic'
matplotlib.rcParams['axes.unicode_minus'] = False

def henon_heiles(t, state, wx, wy, lam):
    x, y, vx, vy = state
    ax = -wx**2 * x - 2*lam*x*y
    ay = -wy**2 * y - lam*(x**2 - y**2)
    return [vx, vy, ax, ay]

def escape_energy(wx, wy, lam):
    V1 = wy**6 / (6 * lam**2)
    V2 = wx**4 * (3*wy**2 + wx**2) / (24 * lam**2)
    return min(V1, V2)

def potential(x0, y0, wx, wy, lam):
    return 0.5*(wx**2*x0**2 + wy**2*y0**2) + lam*(x0**2*y0 - y0**3/3)

# 설정 F 범위에서 E/E_esc가 높은 케이스를 체계적으로 탐색
from itertools import product as iter_product

wx_grid = np.linspace(1.0, 1.3, 6)
wy_grid = np.linspace(1.0, 1.3, 6)
lam_grid = np.linspace(0.8, 1.2, 6)
x0_grid = np.linspace(-0.30, 0.30, 8)
y0_grid = np.linspace(-0.20, 0.20, 8)

best_cases = []
for wx, wy, lam, x0, y0 in iter_product(wx_grid, wy_grid, lam_grid, x0_grid, y0_grid):
    if abs(x0) < 0.05 and abs(y0) < 0.05:
        continue
    E = potential(x0, y0, wx, wy, lam)
    Ee = escape_energy(wx, wy, lam)
    ratio = E / Ee
    if 0.0 < ratio < 1.0:
        best_cases.append((ratio, wx, wy, lam, x0, y0, E, Ee))

best_cases.sort(key=lambda x: -x[0])
print("Top 10 high E/E_esc cases:")
for r, wx, wy, lam, x0, y0, E, Ee in best_cases[:10]:
    print(f"  ratio={r:.3f}, wx={wx:.2f}, wy={wy:.2f}, lam={lam:.2f}, x0={x0:.3f}, y0={y0:.3f}")

# 3가지 케이스: 낮음 / 중간 / 높음
cases = [
    {"label": "Regular", "params": best_cases[-1]},  # lowest ratio
    {"label": "Quasi-periodic", "params": best_cases[len(best_cases)//2]},  # middle
    {"label": "Near-chaotic", "params": best_cases[0]},  # highest ratio
]

T = 100  # longer time for chaos to develop
dt = 0.02
t_eval = np.arange(0, T+dt, dt)

fig, axes = plt.subplots(3, 3, figsize=(20, 16))
fig.suptitle('Henon-Heiles: Setting F range (No escape)\nRegular -> Chaotic transition',
             fontsize=14, fontweight='bold')

for i, case in enumerate(cases):
    r, wx, wy, lam, x0, y0, E, Ee = case["params"]
    state0 = [x0, y0, 0.0, 0.0]
    sol = solve_ivp(henon_heiles, (0, T), state0,
                    args=(wx, wy, lam), method='DOP853',
                    t_eval=t_eval, rtol=1e-12, atol=1e-14)
    xt, yt = sol.y[0], sol.y[1]
    
    info = f"{case['label']}: E/E_esc={r:.3f}\nwx={wx:.2f}, wy={wy:.2f}, lam={lam:.2f}, x0={x0:.3f}, y0={y0:.3f}"
    
    # (a) x-y trajectory
    axes[i,0].plot(xt, yt, 'b-', lw=0.15, alpha=0.6)
    axes[i,0].plot(xt[0], yt[0], 'ro', ms=5, zorder=5)
    axes[i,0].set_xlabel('x'); axes[i,0].set_ylabel('y')
    axes[i,0].set_title(info, fontsize=9)
    axes[i,0].set_aspect('equal')
    axes[i,0].grid(True, alpha=0.3)
    
    # (b) x(t)
    axes[i,1].plot(sol.t, xt, 'b-', lw=0.3)
    axes[i,1].set_xlabel('t'); axes[i,1].set_ylabel('x(t)')
    axes[i,1].set_title('x(t)')
    axes[i,1].grid(True, alpha=0.3)
    
    # (c) y(t)
    axes[i,2].plot(sol.t, yt, 'r-', lw=0.3)
    axes[i,2].set_xlabel('t'); axes[i,2].set_ylabel('y(t)')
    axes[i,2].set_title('y(t)')
    axes[i,2].grid(True, alpha=0.3)
    
    maxd = max(np.max(np.abs(xt)), np.max(np.abs(yt)))
    print(f"\n{case['label']}: ratio={r:.3f}, max_disp={maxd:.4f}, bounded={'YES' if maxd<5 else 'NO'}")

    # Sensitivity check: perturb x0 by 1e-6
    state0p = [x0 + 1e-6, y0, 0.0, 0.0]
    sol_p = solve_ivp(henon_heiles, (0, T), state0p,
                      args=(wx, wy, lam), method='DOP853',
                      t_eval=t_eval, rtol=1e-12, atol=1e-14)
    divergence = np.sqrt((sol.y[0]-sol_p.y[0])**2 + (sol.y[1]-sol_p.y[1])**2)
    print(f"  Sensitivity (perturbation 1e-6): max_divergence = {divergence.max():.6f}")
    print(f"  At t=50: div = {divergence[int(50/dt)]:.6f}")
    print(f"  At t=100: div = {divergence[-1]:.6f}")

plt.tight_layout()
save_path = r"c:\Users\user\Desktop\메타모델링\메타모델링 실습\CDE학회\좌표로 예측\henon_chaos_comparison.png"
plt.savefig(save_path, dpi=150, bbox_inches='tight')
print(f"\nSaved: {save_path}")
