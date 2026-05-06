"""
슬라이더-크랭크 관절 간극(clearance joint) 카오스 시연
=========================================================

왜 카오스인가?
- 이상적 슬라이더-크랭크: 관절이 완벽 → 슬라이더는 정확히 주기 운동
- 현실: 관절에 틈새(clearance)가 있으면 핀(journal)이 베어링(bearing) 안에서
  접촉/분리/충돌을 반복 → 비선형 + 불연속 → 카오스

참고: Flores, Lankarani et al., Nonlinear Dynamics (2011, 2013)
     Lankarani-Nikravesh 접촉력 모델 사용

시연: 크랭크 속도(ω)를 바꾸면서 슬라이더 가속도 파형이
     주기 → 준주기 → 카오스로 전이하는 것을 보여줌
"""

import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'Malgun Gothic'
matplotlib.rcParams['axes.unicode_minus'] = False

# ═══════════════════════════════════════════════════════════════
# 1. 슬라이더-크랭크 기구 파라미터
# ═══════════════════════════════════════════════════════════════
L1 = 0.05    # 크랭크 길이 [m]
L2 = 0.12    # 커넥팅 로드 길이 [m]
m2 = 0.5     # 커넥팅 로드 질량 [kg]
m3 = 1.0     # 슬라이더 질량 [kg]
J2 = (1/12) * m2 * L2**2  # 커넥팅 로드 관성 모멘트

# 간극 관절 파라미터
c  = 0.5e-3  # 간극 (clearance) [m] = 0.5 mm
Rb = 10e-3   # 베어링 반경 [m]
Rj = Rb - c  # 저널 반경 [m]

# Lankarani-Nikravesh 접촉력 모델 파라미터
K_contact = 1.0e10   # 접촉 강성 [N/m^1.5] (Hertzian)
e_rest    = 0.9      # 반발 계수
n_hertz   = 1.5      # Hertz 지수

# 중력
g = 9.81

# ═══════════════════════════════════════════════════════════════
# 2. 슬라이더-크랭크 기구학 (크랭크 각도 θ1 → 이상적 위치)
# ═══════════════════════════════════════════════════════════════
def ideal_kinematics(theta1, omega1):
    """크랭크 각도로부터 이상적 슬라이더 위치/속도 계산"""
    # 커넥팅 로드 각도
    sin_th2 = (L1 / L2) * np.sin(theta1)
    sin_th2 = np.clip(sin_th2, -1, 1)
    theta2 = np.arcsin(sin_th2)
    cos_th2 = np.cos(theta2)

    # 슬라이더 위치 (크랭크 피봇으로부터)
    x_slider = L1 * np.cos(theta1) + L2 * cos_th2

    # 슬라이더 속도
    v_slider = -L1 * omega1 * np.sin(theta1) - L1 * L2 * omega1 * np.sin(theta1) * np.cos(theta1) / (L2 * cos_th2)

    # 관절 B (커넥팅로드-슬라이더 연결점)의 이상적 위치
    xB = L1 * np.cos(theta1) + L2 * np.cos(theta2)
    yB = 0.0  # 이상적으로는 슬라이더 라인 위

    return xB, yB, theta2, x_slider, v_slider


# ═══════════════════════════════════════════════════════════════
# 3. 간극 관절 내 동역학 ODE
# ═══════════════════════════════════════════════════════════════
def slider_crank_clearance_ode(t, state, omega1):
    """
    state = [ex, ey, vex, vey]
    ex, ey: 저널 중심과 베어링 중심 간의 편심 벡터 (상대 위치)
    vex, vey: 편심 벡터의 시간 미분 (상대 속도)

    크랭크는 일정 각속도 omega1으로 회전 (구동)
    """
    ex, ey, vex, vey = state

    # 현재 크랭크 각도
    theta1 = omega1 * t

    # 편심 거리
    delta_e = np.sqrt(ex**2 + ey**2)

    # 접촉력 계산
    Fx, Fy = 0.0, 0.0

    if delta_e > 0:
        # 침투량 (penetration)
        penetration = delta_e - c
        
        if penetration > 0:
            # 접촉 발생!
            # 법선 방향 (편심 방향)
            nx = ex / delta_e
            ny = ey / delta_e

            # 법선 방향 상대 속도
            v_n = vex * nx + vey * ny

            # Lankarani-Nikravesh 접촉력
            # F = K * δ^n * (1 + (3(1-e²)/4) * (v_n/v_n0))
            F_elastic = K_contact * penetration ** n_hertz

            # 댐핑 (Lankarani-Nikravesh)
            if abs(v_n) > 1e-10:
                D_factor = 1.0 + (3.0 * (1.0 - e_rest**2) / 4.0) * (v_n / max(abs(v_n), 0.01))
                D_factor = max(D_factor, 0.0)  # 음수 방지
            else:
                D_factor = 1.0

            F_contact = F_elastic * D_factor

            # 힘 방향 (반발: 편심 방향의 반대)
            Fx = -F_contact * nx
            Fy = -F_contact * ny

    # 외력: 중력 + 크랭크 구동에 의한 관성력
    # 크랭크 피봇 점 A의 가속도 (원운동)
    ax_A = -L1 * omega1**2 * np.cos(theta1)
    ay_A = -L1 * omega1**2 * np.sin(theta1)

    # 등가 질량 (슬라이더 + 커넥팅 로드 일부)
    m_eff = m3 + m2 * 0.5

    # 운동 방정식: m_eff * a_rel = F_contact + m_eff * (-a_crank_driven) + gravity
    aex = Fx / m_eff - ax_A
    aey = Fy / m_eff - ay_A - g

    return [vex, vey, aex, aey]


# ═══════════════════════════════════════════════════════════════
# 4. 시뮬레이션 실행
# ═══════════════════════════════════════════════════════════════
def simulate(omega1, T=2.0, dt=1e-5):
    """주어진 크랭크 속도로 시뮬레이션"""
    # 초기 조건: 저널이 베어링 중심에서 약간 벗어남
    state0 = [c * 0.1, 0.0, 0.0, 0.0]

    t_span = (0, T)
    t_eval = np.arange(0, T, dt)

    sol = solve_ivp(
        slider_crank_clearance_ode, t_span, state0,
        args=(omega1,),
        method='RK45',
        t_eval=t_eval,
        rtol=1e-8, atol=1e-10,
        max_step=dt * 10
    )

    return sol.t, sol.y


# ═══════════════════════════════════════════════════════════════
# 5. 3가지 크랭크 속도로 시뮬레이션 → 주기/준주기/카오스
# ═══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    # 크랭크 속도 [rad/s]
    # 낮은 속도: 주기적, 중간: 준주기적, 높은 속도: 카오스
    cases = [
        (50,  "주기적 (ω=50 rad/s)"),
        (150, "준주기적 (ω=150 rad/s)"),
        (300, "카오스 (ω=300 rad/s)"),
    ]

    fig, axes = plt.subplots(3, 3, figsize=(18, 12))
    fig.suptitle("슬라이더-크랭크 관절 간극 → 주기/준주기/카오스 전이\n"
                 f"(간극 c = {c*1000:.1f} mm)", fontsize=14, fontweight='bold')

    for row, (omega, label) in enumerate(cases):
        print(f"시뮬레이션: {label} ...")
        t, y = simulate(omega, T=1.0, dt=2e-5)
        ex, ey = y[0], y[1]
        vex, vey = y[2], y[3]

        # 편심 거리
        delta = np.sqrt(ex**2 + ey**2)

        # 정상 상태만 (처음 과도 응답 제거)
        n_skip = len(t) // 4
        t_ss = t[n_skip:]
        ex_ss = ex[n_skip:]
        ey_ss = ey[n_skip:]
        delta_ss = delta[n_skip:]
        vex_ss = vex[n_skip:]

        # (a) 시간 이력: 편심 거리
        axes[row, 0].plot(t_ss * 1000, delta_ss / c, 'b-', linewidth=0.3, alpha=0.7)
        axes[row, 0].axhline(y=1.0, color='r', linestyle='--', alpha=0.5, label='간극 경계')
        axes[row, 0].set_ylabel('편심/간극 (δ/c)')
        axes[row, 0].set_title(f'{label}\n시간 이력')
        axes[row, 0].legend(fontsize=8)
        if row == 2:
            axes[row, 0].set_xlabel('시간 [ms]')

        # (b) 위상 평면 (ex vs vex)
        axes[row, 1].plot(ex_ss / c, vex_ss, 'b-', linewidth=0.1, alpha=0.5)
        axes[row, 1].set_ylabel('ėx [m/s]')
        axes[row, 1].set_title('위상 평면 (ex vs ėx)')
        if row == 2:
            axes[row, 1].set_xlabel('ex / c')

        # (c) 간극 내 저널 궤적 (ex vs ey)
        theta = np.linspace(0, 2*np.pi, 100)
        axes[row, 2].plot(np.cos(theta), np.sin(theta), 'r-', linewidth=1.5, label='간극 경계')
        axes[row, 2].plot(ex_ss / c, ey_ss / c, 'b.', markersize=0.05, alpha=0.3)
        axes[row, 2].set_aspect('equal')
        axes[row, 2].set_ylabel('ey / c')
        axes[row, 2].set_title('간극 내 저널 궤적')
        axes[row, 2].legend(fontsize=8)
        if row == 2:
            axes[row, 2].set_xlabel('ex / c')

    plt.tight_layout()
    save_path = r"c:\Users\user\Desktop\메타모델링\메타모델링 실습\CDE학회\좌표로 예측\slider_crank_chaos_demo.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n저장 완료: {save_path}")
    plt.show()
