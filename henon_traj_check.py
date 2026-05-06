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

cases = [
    {'wx':1.0, 'wy':1.0, 'lam':0.8, 'x0':0.15, 'y0':0.10, 'label':'Low E (regular)'},
    {'wx':1.1, 'wy':0.9, 'lam':1.0, 'x0':0.30, 'y0':0.15, 'label':'Mid E (mixed)'},
    {'wx':0.9, 'wy':1.0, 'lam':1.2, 'x0':0.35, 'y0':0.20, 'label':'High E (chaotic)'},
]

T = 50; dt = 0.1
t_eval = np.arange(0, T+dt, dt)

fig, axes = plt.subplots(3, 3, figsize=(18, 13))
fig.suptitle(f'Henon-Heiles: T={T}, dt={dt}, {len(t_eval)} timesteps', fontsize=14, fontweight='bold')

for i, c in enumerate(cases):
    state0 = [c['x0'], c['y0'], 0.0, 0.0]
    sol = solve_ivp(henon_heiles, (0, T), state0,
                    args=(c['wx'], c['wy'], c['lam']),
                    method='DOP853', t_eval=t_eval, rtol=1e-12, atol=1e-14)
    x, y = sol.y[0], sol.y[1]
    
    V = 0.5*(c['wx']**2*c['x0']**2 + c['wy']**2*c['y0']**2) + c['lam']*(c['x0']**2*c['y0'] - c['y0']**3/3)
    E_esc = 1.0/(6.0*c['lam']**2) if c['lam'] > 0 else 999
    
    title1 = (f"{c['label']}\n"
              f"wx={c['wx']}, wy={c['wy']}, lam={c['lam']}\n"
              f"x0={c['x0']}, y0={c['y0']}, E={V:.4f}, E_esc={E_esc:.4f}")
    
    axes[i,0].plot(x, y, 'b-', lw=0.3, alpha=0.7)
    axes[i,0].plot(x[0], y[0], 'ro', ms=6)
    axes[i,0].set_xlabel('x'); axes[i,0].set_ylabel('y')
    axes[i,0].set_title(title1, fontsize=9)
    axes[i,0].set_aspect('equal')
    axes[i,0].grid(True, alpha=0.3)
    
    axes[i,1].plot(sol.t, x, 'b-', lw=0.5)
    axes[i,1].set_xlabel('t'); axes[i,1].set_ylabel('x(t)')
    axes[i,1].set_title('x(t)')
    axes[i,1].grid(True, alpha=0.3)
    
    axes[i,2].plot(sol.t, y, 'r-', lw=0.5)
    axes[i,2].set_xlabel('t'); axes[i,2].set_ylabel('y(t)')
    axes[i,2].set_title('y(t)')
    axes[i,2].grid(True, alpha=0.3)

plt.tight_layout()
save_path = r'c:\Users\user\Desktop\메타모델링\메타모델링 실습\CDE학회\좌표로 예측\henon_traj_check.png'
plt.savefig(save_path, dpi=150, bbox_inches='tight')
print(f'saved: {save_path}')
print(f'timesteps: {len(t_eval)}')
