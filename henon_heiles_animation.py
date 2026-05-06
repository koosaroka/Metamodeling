"""
henon_heiles_animation.py
=========================
에농-헤일스 시스템의 규칙/카오스 궤적을 matplotlib 애니메이션으로 비교.
좌: 규칙적 운동 (낮은 에너지)  |  우: 카오스 운동 (높은 에너지)

Usage:
    python henon_heiles_animation.py
"""
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import matplotlib.animation as animation

# ─── 시스템 정의 ───
def henon_heiles(t, state, wx, wy, lam):
    x, y, vx, vy = state
    ax = -wx**2 * x - 2*lam*x*y
    ay = -wy**2 * y - lam*(x**2 - y**2)
    return [vx, vy, ax, ay]

def potential_surface(X, Y, wx, wy, lam):
    return 0.5*(wx**2*X**2 + wy**2*Y**2) + lam*(X**2*Y - Y**3/3)

# ─── 두 케이스 정의 ───
cases = [
    {
        "label": "Regular (Low Energy)",
        "wx": 1.0, "wy": 1.0, "lam": 1.0,
        "x0": 0.0, "y0": 0.0, "vx0": 0.15, "vy0": 0.10,
        "color": "#4FC3F7",
    },
    {
        "label": "Chaotic (High Energy)",
        "wx": 1.0, "wy": 1.0, "lam": 1.0,
        "x0": 0.0, "y0": 0.0, "vx0": 0.38, "vy0": 0.30,
        "color": "#EF5350",
    },
]

T = 80; dt = 0.05
t_eval = np.arange(0, T+dt, dt)

# ─── 시뮬레이션 ───
trajectories = []
for c in cases:
    state0 = [c["x0"], c["y0"], c["vx0"], c["vy0"]]
    sol = solve_ivp(henon_heiles, (0, T), state0,
                    args=(c["wx"], c["wy"], c["lam"]),
                    method='DOP853', t_eval=t_eval, rtol=1e-12, atol=1e-14)
    E = 0.5*(c["vx0"]**2 + c["vy0"]**2) + potential_surface(
        c["x0"], c["y0"], c["wx"], c["wy"], c["lam"])
    trajectories.append({
        "x": sol.y[0], "y": sol.y[1],
        "label": c["label"], "color": c["color"],
        "E": E, "params": c,
    })
    print(f"{c['label']}: E={E:.4f}, max|x|={np.max(np.abs(sol.y[0])):.3f}, max|y|={np.max(np.abs(sol.y[1])):.3f}")

# ─── Figure 세팅 ───
fig, axes = plt.subplots(1, 2, figsize=(14, 6), facecolor='#1a1a2e')
fig.suptitle("Henon-Heiles System: Regular vs Chaotic", color='white',
             fontsize=16, fontweight='bold', y=0.97)

# 퍼텐셜 등고선 (배경)
gx = np.linspace(-0.6, 0.6, 200)
gy = np.linspace(-0.4, 0.6, 200)
GX, GY = np.meshgrid(gx, gy)

trail_len = 400  # 궤적 꼬리 길이

lines, dots, trails, titles = [], [], [], []
for i, (ax, traj) in enumerate(zip(axes, trajectories)):
    ax.set_facecolor('#0f0f1a')
    c = traj["params"]
    V = potential_surface(GX, GY, c["wx"], c["wy"], c["lam"])
    V = np.clip(V, 0, 0.3)
    ax.contourf(GX, GY, V, levels=20, cmap='inferno', alpha=0.3)
    ax.contour(GX, GY, V, levels=10, colors='#333', linewidths=0.5, alpha=0.5)

    ax.set_xlim(-0.55, 0.55)
    ax.set_ylim(-0.45, 0.55)
    ax.set_aspect('equal')
    ax.tick_params(colors='#666', labelsize=8)
    for spine in ax.spines.values():
        spine.set_color('#333')

    # 시작점
    ax.plot(traj["x"][0], traj["y"][0], 'wo', ms=5, zorder=10)

    # 궤적 꼬리 (Line2D)
    trail, = ax.plot([], [], color=traj["color"], lw=1.0, alpha=0.6)
    trails.append(trail)

    # 현재 위치 (공)
    dot, = ax.plot([], [], 'o', color=traj["color"], ms=8, zorder=10,
                   markeredgecolor='white', markeredgewidth=0.5)
    dots.append(dot)

    ttl = ax.set_title(f"{traj['label']}  |  E = {traj['E']:.4f}",
                       color=traj["color"], fontsize=12, fontweight='bold', pad=8)
    titles.append(ttl)

time_text = fig.text(0.5, 0.02, '', ha='center', color='#aaa', fontsize=11)

plt.tight_layout(rect=[0, 0.04, 1, 0.94])

# ─── 애니메이션 ───
skip = 2  # 프레임 건너뛰기 (속도 조절)
total_frames = len(t_eval) // skip

def init():
    for t, d in zip(trails, dots):
        t.set_data([], [])
        d.set_data([], [])
    time_text.set_text('')

def animate(frame):
    idx = frame * skip
    for i, traj in enumerate(trajectories):
        start = max(0, idx - trail_len)
        trails[i].set_data(traj["x"][start:idx+1], traj["y"][start:idx+1])
        dots[i].set_data([traj["x"][idx]], [traj["y"][idx]])

    t_now = idx * dt
    time_text.set_text(f't = {t_now:.1f} / {T:.0f} s')

ani = animation.FuncAnimation(fig, animate, init_func=init,
                               frames=total_frames, interval=20, blit=False)
plt.show()
