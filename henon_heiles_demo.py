"""
Hénon-Heiles 시스템 시각화 (수정)
"""
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'Malgun Gothic'
matplotlib.rcParams['axes.unicode_minus'] = False

def henon_heiles(t, state, lam=1.0):
    x, y, vx, vy = state
    ax = -x - 2 * lam * x * y
    ay = -y - lam * (x**2 - y**2)
    return [vx, vy, ax, ay]

def energy(state, lam=1.0):
    x, y, vx, vy = state
    return 0.5*(vx**2+vy**2) + 0.5*(x**2+y**2) + lam*(x**2*y - y**3/3.0)

def potential(x, y, lam=1.0):
    return 0.5*(x**2+y**2) + lam*(x**2*y - y**3/3.0)

def simulate(state0, T=200, dt=0.005, lam=1.0):
    sol = solve_ivp(henon_heiles, (0, T), state0,
                    args=(lam,), method='DOP853',
                    t_eval=np.arange(0, T, dt), rtol=1e-12, atol=1e-14)
    return sol.t, sol.y

if __name__ == "__main__":
    # x0 ≠ 0 으로 설정하여 2D 궤적이 잘 보이게
    cases = [
        {"label": "규칙적 (E = 0.05)", 
         "state0": [0.20, 0.0, 0.0, None], "E_target": 0.05},
        {"label": "규칙+카오스 혼재 (E = 0.10)",
         "state0": [0.35, 0.0, 0.10, None], "E_target": 0.10},
        {"label": "강한 카오스 (E = 0.155)",
         "state0": [0.45, 0.0, 0.15, None], "E_target": 0.155},
    ]
    
    # vy를 에너지에 맞춤
    for case in cases:
        s = case["state0"]
        V0 = potential(s[0], s[1])
        T_remain = case["E_target"] - V0 - 0.5*s[2]**2
        if T_remain < 0:
            # vx를 줄여서 맞춤
            s[2] = 0.0
            T_remain = case["E_target"] - V0
        s[3] = np.sqrt(max(2*T_remain, 0))
        print(f"{case['label']}: state={[f'{v:.4f}' for v in s]}, E={energy(s):.6f}")
    
    fig, axes = plt.subplots(3, 4, figsize=(20, 14))
    fig.suptitle("Hénon-Heiles 시스템: 에너지에 따른 규칙 → 카오스 전이\n"
                 "(외력 없는 보존계, 비선형 2D 퍼텐셜 내 질점 운동)", 
                 fontsize=14, fontweight='bold')
    
    for i, case in enumerate(cases):
        t, y = simulate(case["state0"], T=300, dt=0.005)
        x_t, y_t, vx_t, vy_t = y[0], y[1], y[2], y[3]
        
        # (a) 궤적 (x-y)
        ax1 = axes[i, 0]
        ax1.plot(x_t, y_t, 'b-', linewidth=0.1, alpha=0.5)
        ax1.plot(x_t[0], y_t[0], 'ro', markersize=5, zorder=5)
        ax1.set_xlabel('x'); ax1.set_ylabel('y')
        ax1.set_title(f'{case["label"]}\n궤적 (x-y 평면)')
        ax1.set_aspect('equal')
        lim = 0.65
        ax1.set_xlim(-lim, lim); ax1.set_ylim(-lim, lim)
        ax1.grid(True, alpha=0.3)
        
        # (b) 시간이력 x(t) - 처음 50초
        ax2 = axes[i, 1]
        mask = t < 50
        ax2.plot(t[mask], x_t[mask], 'b-', linewidth=0.5)
        ax2.set_xlabel('시간'); ax2.set_ylabel('x(t)')
        ax2.set_title('시간 이력 x(t)')
        ax2.grid(True, alpha=0.3)
        
        # (c) 위상 평면 (x vs vx)
        ax3 = axes[i, 2]
        ax3.plot(x_t, vx_t, 'b-', linewidth=0.1, alpha=0.4)
        ax3.set_xlabel('x'); ax3.set_ylabel('vx')
        ax3.set_title('위상 평면 (x-vx)')
        ax3.grid(True, alpha=0.3)
        
        # (d) 푸앵카레 단면 (y=0, vy>0)
        ax4 = axes[i, 3]
        px, pvx = [], []
        for j in range(1, len(y_t)):
            if y_t[j-1] < 0 and y_t[j] >= 0:
                frac = -y_t[j-1] / (y_t[j] - y_t[j-1] + 1e-30)
                px.append(x_t[j-1] + frac*(x_t[j]-x_t[j-1]))
                pvx.append(vx_t[j-1] + frac*(vx_t[j]-vx_t[j-1]))
        ax4.plot(px, pvx, 'b.', markersize=1.0, alpha=0.7)
        ax4.set_xlabel('x'); ax4.set_ylabel('vx')
        ax4.set_title('푸앵카레 단면 (y=0)')
        ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    p1 = r"c:\Users\user\Desktop\메타모델링\메타모델링 실습\CDE학회\좌표로 예측\henon_heiles_demo.png"
    plt.savefig(p1, dpi=150, bbox_inches='tight')
    print(f"\n저장: {p1}")
    
    # ═══════════════════════════════════════════════════════════
    # 퍼텐셜 등고선 + 궤적
    # ═══════════════════════════════════════════════════════════
    fig2, axes2 = plt.subplots(1, 3, figsize=(18, 5.5))
    fig2.suptitle("Hénon-Heiles 퍼텐셜 등고선 위의 궤적 (빨간 점선 = 에너지 경계)", 
                  fontsize=13, fontweight='bold')
    
    xg = np.linspace(-0.7, 0.7, 300)
    yg = np.linspace(-0.7, 0.7, 300)
    X, Y = np.meshgrid(xg, yg)
    V = potential(X, Y)
    V[V > 0.25] = np.nan
    
    for i, case in enumerate(cases):
        t, y = simulate(case["state0"], T=300, dt=0.005)
        
        ax = axes2[i]
        ax.contourf(X, Y, V, levels=20, cmap='bone_r', alpha=0.6)
        ax.contour(X, Y, V, levels=[case["E_target"]], colors='red',
                   linewidths=1.5, linestyles='--')
        ax.plot(y[0], y[1], 'b-', linewidth=0.08, alpha=0.5)
        ax.plot(y[0][0], y[1][0], 'go', markersize=7, label='시작점', zorder=5)
        ax.set_xlabel('x'); ax.set_ylabel('y')
        ax.set_title(case["label"])
        ax.set_aspect('equal')
        ax.set_xlim(-0.65, 0.65); ax.set_ylim(-0.65, 0.65)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.2)
    
    plt.tight_layout()
    p2 = r"c:\Users\user\Desktop\메타모델링\메타모델링 실습\CDE학회\좌표로 예측\henon_heiles_potential.png"
    plt.savefig(p2, dpi=150, bbox_inches='tight')
    print(f"저장: {p2}")
    plt.show()
