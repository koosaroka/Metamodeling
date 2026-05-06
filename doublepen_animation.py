#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
compare_and_anim.py
-------------------
dataset xy vs. re-integrated ODE 궤적 비교 + 애니메이션
"""

# ───────────────────────────────────────────────────────────────
# 0. 사용자 설정 ─ 여기에 원하는 배치·샘플 번호를 넣으면 끝!
# ───────────────────────────────────────────────────────────────
batch_idx  = 3      # 0,1,2,...
sample_idx = 3      # 0~999
data_dir   = "data_joblib_xy"   # .npy 가 들어 있는 폴더

# ───────────────────────────────────────────────────────────────
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from scipy.integrate import solve_ivp
from pathlib import Path

# 고정 상수
g = 9.81
theta1_0_fixed = 1.6
theta2_0_fixed = 1.6
t_start, t_end, dt = 0.0, 5.0, 0.01
t_eval = np.arange(t_start, t_end + dt, dt)   # (501,)

# ───────────────────────────────────────────────────────────────
# 1. 함수 정의
# ───────────────────────────────────────────────────────────────
def double_pendulum_ode(t, y, L1, L2, m1, m2):
    theta1, theta2, omega1, omega2 = y
    delta = theta1 - theta2
    s, c = np.sin(delta), np.cos(delta)
    den = (m1 + m2 * s**2)
    domega1 = (m2 * g * np.sin(theta2) * c
               - m2 * s * (L1 * omega1**2 * c + L2 * omega2**2)
               - (m1 + m2) * g * np.sin(theta1)) / (L1 * den)
    domega2 = ((m1 + m2) * (L1 * omega1**2 * s
               - g * np.sin(theta2) + g * np.sin(theta1) * c)
               + m2 * L2 * omega2**2 * s * c) / (L2 * den)
    return [omega1, omega2, domega1, domega2]

def theta_to_xy(theta1, theta2, L1, L2):
    x1 =  L1 * np.sin(theta1)
    y1 = -L1 * np.cos(theta1)
    x2 = x1 + L2 * np.sin(theta2)
    y2 = y1 - L2 * np.cos(theta2)
    return np.stack([x1, y1, x2, y2], axis=-1)   # (T,4)

# ───────────────────────────────────────────────────────────────
# 2. 데이터 로드
# ───────────────────────────────────────────────────────────────
xy_path  = Path(data_dir) / f"xy_batch_{batch_idx}.npy"
inp_path = Path(data_dir) / f"inputs_batch_{batch_idx}.npy"

xy_dataset  = np.load(xy_path)[sample_idx]      # (501,4)
L1, L2, m1, m2, omega1_0, omega2_0 = np.load(inp_path)[sample_idx]

# ───────────────────────────────────────────────────────────────
# 3. 동일 파라미터로 재적분
# ───────────────────────────────────────────────────────────────
y0 = [theta1_0_fixed, theta2_0_fixed, omega1_0, omega2_0]
sol = solve_ivp(double_pendulum_ode, [t_start, t_end], y0,
                t_eval=t_eval, args=(L1, L2, m1, m2))
theta1_sim, theta2_sim = sol.y[0], sol.y[1]
xy_sim = theta_to_xy(theta1_sim, theta2_sim, L1, L2)  # (501,4)

# ───────────────────────────────────────────────────────────────
# 4. 정적 비교 그래프
# ───────────────────────────────────────────────────────────────
fig_cmp, axes = plt.subplots(1, 2, figsize=(10, 5))

# (a) 궤적 오버레이
x1, y1, x2, y2 = xy_dataset.T
xs1, ys1, xs2, ys2 = xy_sim.T
axes[0].plot(x1, y1, '-', color="tab:blue",  label="data mass1")
axes[0].plot(x2, y2, '-', color="tab:cyan",  label="data mass2")
axes[0].plot(xs1, ys1, '--', color="tab:orange", label="sim mass1")
axes[0].plot(xs2, ys2, '--', color="tab:red",    label="sim mass2")
axes[0].scatter([0], [0], c='k', s=20)
axes[0].set_title("Trajectory Overlay")
axes[0].set_aspect('equal'); axes[0].legend()

# (b) 좌표 오차
err1 = np.sqrt((x1-xs1)**2 + (y1-ys1)**2)
err2 = np.sqrt((x2-xs2)**2 + (y2-ys2)**2)
axes[1].plot(t_eval, err1, label="mass1 error")
axes[1].plot(t_eval, err2, label="mass2 error")
axes[1].set_xlabel("time [s]")
axes[1].set_ylabel("|Δpos| [m]")
axes[1].set_title("Position Error vs. Time")
axes[1].legend(); axes[1].grid(True)

fig_cmp.suptitle(f"Batch {batch_idx}, Sample {sample_idx}  (L1={L1:.2f}, L2={L2:.2f})")
fig_cmp.tight_layout()

# ───────────────────────────────────────────────────────────────
# 5. 애니메이션 (데이터셋 궤적 = 파랑, 재적분 궤적 = 주황)
# ───────────────────────────────────────────────────────────────
R = L1 + L2
fig_anim, ax = plt.subplots(figsize=(5,5))
ax.set(xlim=(-R,R), ylim=(-R,R), aspect='equal',
       title="Dataset (blue) vs. Re-integrated (orange)")

link1_d, = ax.plot([], [], lw=2, color="tab:blue")
link2_d, = ax.plot([], [], lw=2, color="tab:cyan")
link1_s, = ax.plot([], [], lw=2, ls="--", color="tab:orange")
link2_s, = ax.plot([], [], lw=2, ls="--", color="tab:red")
pivot = ax.scatter([0],[0], s=50, color="k")

def init():
    for ln in (link1_d, link2_d, link1_s, link2_s):
        ln.set_data([],[])
    return link1_d, link2_d, link1_s, link2_s

def update(i):
    link1_d.set_data([0, x1[i]],  [0, y1[i]])
    link2_d.set_data([x1[i], x2[i]], [y1[i], y2[i]])
    link1_s.set_data([0, xs1[i]], [0, ys1[i]])
    link2_s.set_data([xs1[i], xs2[i]], [ys1[i], ys2[i]])
    return link1_d, link2_d, link1_s, link2_s

anim = FuncAnimation(fig_anim, update, frames=len(t_eval),
                     init_func=init, blit=True, interval=20)

# ───────────────────────────────────────────────────────────────
# 6. 화면에 표시
# ───────────────────────────────────────────────────────────────
plt.show()
