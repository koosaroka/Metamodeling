"""
입력 변수 범위별 탈출 여부 + 카오스 여부를 전수 검사하여
탈출 0% + 카오스 존재하는 안전 범위를 찾는다.
"""
import numpy as np
from scipy.integrate import solve_ivp
from itertools import product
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
    """일반화된 HH의 정확한 탈출 에너지 (최소 안장점)"""
    # 안장점 1: (0, wy^2/lam) 
    V1 = wy**6 / (6 * lam**2)
    # 안장점 2: x != 0, y = -wx^2/(2*lam)
    V2 = wx**4 * (3*wy**2 + wx**2) / (24 * lam**2)
    return min(V1, V2)

def potential(x0, y0, wx, wy, lam):
    return 0.5*(wx**2*x0**2 + wy**2*y0**2) + lam*(x0**2*y0 - y0**3/3)

# ═══════════════════════════════════════════════
# 1. 여러 범위 후보에 대해 전수 검사
# ═══════════════════════════════════════════════
wx_range  = np.linspace(0.8, 1.5, 8)
wy_range  = np.linspace(0.8, 1.5, 8)
lam_range = np.linspace(0.5, 1.5, 8)

# x0, y0 범위 후보들
xy_candidates = [
    (0.30, 0.20, "x0:[-0.30,0.30], y0:[-0.20,0.20]"),
    (0.25, 0.15, "x0:[-0.25,0.25], y0:[-0.15,0.15]"),
    (0.20, 0.15, "x0:[-0.20,0.20], y0:[-0.15,0.15]"),
    (0.20, 0.10, "x0:[-0.20,0.20], y0:[-0.10,0.10]"),
    (0.15, 0.10, "x0:[-0.15,0.15], y0:[-0.10,0.10]"),
]

print("=" * 70)
print("각 x0,y0 범위에서 탈출 비율 + 에너지 비율 분석")
print("=" * 70)

best_candidate = None

for x0_max, y0_max, label in xy_candidates:
    x0_range = np.linspace(-x0_max, x0_max, 8)
    y0_range = np.linspace(-y0_max, y0_max, 8)
    
    n_total = 0
    n_escape = 0
    n_chaotic = 0  # E/E_esc > 0.5
    ratios = []
    
    for wx, wy, lam, x0, y0 in product(wx_range, wy_range, lam_range, x0_range, y0_range):
        E = potential(x0, y0, wx, wy, lam)
        E_esc = escape_energy(wx, wy, lam)
        ratio = E / E_esc if E_esc > 0 else 0
        ratios.append(ratio)
        n_total += 1
        if ratio >= 1.0:
            n_escape += 1
        if ratio > 0.5:
            n_chaotic += 1
    
    ratios = np.array(ratios)
    esc_pct = n_escape / n_total * 100
    chaos_pct = n_chaotic / n_total * 100
    
    status = "OK" if n_escape == 0 and n_chaotic > 0 else ("NO CHAOS" if n_chaotic == 0 else "ESCAPE!")
    print(f"\n  {label}")
    print(f"    Total: {n_total}, Escape: {n_escape} ({esc_pct:.1f}%), "
          f"Chaotic(E/Eesc>0.5): {n_chaotic} ({chaos_pct:.1f}%)")
    print(f"    E/E_esc: min={ratios.min():.4f}, max={ratios.max():.4f}, "
          f"mean={ratios.mean():.4f}")
    print(f"    --> {status}")
    
    if n_escape == 0 and n_chaotic > 0 and best_candidate is None:
        best_candidate = (x0_max, y0_max, label, ratios)

# ═══════════════════════════════════════════════
# 2. 최적 범위에서 실제 시뮬레이션 전수 검증
# ═══════════════════════════════════════════════
if best_candidate:
    x0m, y0m, lbl, _ = best_candidate
    print(f"\n{'='*70}")
    print(f"최적 범위 검증: {lbl}")
    print(f"실제 시뮬레이션으로 탈출 여부 확인 (T=50)")
    print(f"{'='*70}")
    
    # 작은 격자로 실제 시뮬레이션
    wx_test = np.linspace(0.8, 1.5, 5)
    wy_test = np.linspace(0.8, 1.5, 5)
    lam_test = np.linspace(0.5, 1.5, 5)
    x0_test = np.linspace(-x0m, x0m, 5)
    y0_test = np.linspace(-y0m, y0m, 5)
    
    combos = list(product(wx_test, wy_test, lam_test, x0_test, y0_test))
    print(f"  검증 조합: {len(combos)}건")
    
    n_esc_sim = 0
    n_chaotic_sim = 0
    max_displacement = 0
    
    for wx, wy, lam, x0, y0 in combos:
        if x0 == 0 and y0 == 0:
            continue
        state0 = [x0, y0, 0.0, 0.0]
        sol = solve_ivp(henon_heiles, (0, 50), state0,
                        args=(wx, wy, lam), method='DOP853',
                        t_eval=[50], rtol=1e-10, atol=1e-12,
                        dense_output=True)
        
        # 중간에 발산하는지 체크
        t_check = np.linspace(0, 50, 200)
        traj = sol.sol(t_check)
        max_disp = np.max(np.sqrt(traj[0]**2 + traj[1]**2))
        max_displacement = max(max_displacement, max_disp)
        
        if max_disp > 10:
            n_esc_sim += 1
        
        E = potential(x0, y0, wx, wy, lam)
        E_esc = escape_energy(wx, wy, lam)
        if E / E_esc > 0.5:
            n_chaotic_sim += 1
    
    print(f"  실제 탈출: {n_esc_sim}/{len(combos)}")
    print(f"  카오스 후보 (E/Eesc>0.5): {n_chaotic_sim}/{len(combos)}")
    print(f"  최대 변위: {max_displacement:.4f}")
    
    if n_esc_sim == 0:
        print(f"\n  --> 탈출 0건 확인! 이 범위로 진행 가능합니다.")
    else:
        print(f"\n  --> 탈출 {n_esc_sim}건 발생. 범위를 더 줄여야 합니다.")
