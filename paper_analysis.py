"""
논문 레벨업을 위한 종합 분석 스크립트
1) Ablation Study 테이블
2) 오차 CDF 비교 그래프
3) FTLE vs 오차 상관관계 분석
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

plt.rcParams['font.size'] = 12
plt.rcParams['figure.dpi'] = 150

WORK_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(WORK_DIR)

# ================================================================
# 1. ABLATION STUDY - 기존 CSV 파일들로부터 구성
# ================================================================
print("=" * 70)
print("1. ABLATION STUDY")
print("=" * 70)

# 각 모델에 대응되는 CSV와 구성요소 매핑
ablation_models = {
    "A. Baseline (MSE)": {
        "file": "Test_errors_xy_baseline.csv",
        "sampling": "균등",
        "time_w": "X",
        "focal": "X",
    },
    "B. Error-weighted sampling": {
        "file": "Test_errors_xy_weight.csv",
        "sampling": "오차기반",
        "time_w": "X",
        "focal": "X",
    },
    "C. FTLE-weighted sampling": {
        "file": "Test_errors_xy_ftle_weight.csv",
        "sampling": "FTLE",
        "time_w": "X",
        "focal": "X",
    },
    "D. FTLE + Time": {
        "file": "Test_errors_xy_ftle_time_no_rod.csv",
        "sampling": "FTLE",
        "time_w": "O",
        "focal": "X",
    },
    "E. FTLE + Time + Focal (Proposed)": {
        "file": "Test_errors_xy_ftle_time_focal_no_rod.csv",
        "sampling": "FTLE",
        "time_w": "O",
        "focal": "O",
    },
}

# 각 모델의 지표 계산
ablation_results = []
ablation_errors = {}  # CDF용

for name, info in ablation_models.items():
    fpath = os.path.join(WORK_DIR, "results_double_pendulum", info["file"])
    if not os.path.exists(fpath):
        print(f"  [SKIP] {info['file']} not found")
        continue
    
    df = pd.read_csv(fpath)
    err_col = "prediction_error"
    if err_col not in df.columns:
        # 다른 이름일 수 있음
        for c in df.columns:
            if "error" in c.lower() or "err" in c.lower():
                err_col = c
                break
    
    errors = df[err_col].values
    ablation_errors[name] = errors
    
    result = {
        "Model": name,
        "Sampling": info["sampling"],
        "TimeW": info["time_w"],
        "Focal": info["focal"],
        "Mean MSE": f"{errors.mean():.6f}",
        "Median": f"{np.median(errors):.6f}",
        "Std": f"{errors.std():.6f}",
        "p95": f"{np.percentile(errors, 95):.6f}",
        "p99": f"{np.percentile(errors, 99):.6f}",
        "Max": f"{errors.max():.4f}",
        ">0.24 (%)": f"{(errors > 0.24).mean() * 100:.3f}",
        ">0.5 (%)": f"{(errors > 0.5).mean() * 100:.3f}",
        ">1.0 (%)": f"{(errors > 1.0).mean() * 100:.3f}",
    }
    ablation_results.append(result)
    
    print(f"\n  {name}")
    print(f"    File: {info['file']}")
    print(f"    Components: Sampling={info['sampling']}, TimeW={info['time_w']}, Focal={info['focal']}")
    print(f"    Mean={errors.mean():.6f}, Std={errors.std():.6f}, Max={errors.max():.4f}")
    print(f"    p95={np.percentile(errors,95):.6f}, p99={np.percentile(errors,99):.6f}")
    print(f"    >0.24: {(errors>0.24).sum()} ({(errors>0.24).mean()*100:.3f}%)")
    print(f"    >0.5 : {(errors>0.5).sum()} ({(errors>0.5).mean()*100:.3f}%)")
    print(f"    >1.0 : {(errors>1.0).sum()} ({(errors>1.0).mean()*100:.3f}%)")

# Ablation 결과 CSV로 저장
abl_df = pd.DataFrame(ablation_results)
abl_df.to_csv("results_double_pendulum/ablation_study_results.csv", index=False, encoding="utf-8-sig")
print(f"\n  -> results_double_pendulum/ablation_study_results.csv 저장 완료")

# ================================================================
# 2. 오차 CDF 비교 그래프
# ================================================================
print("\n" + "=" * 70)
print("2. ERROR CDF COMPARISON")
print("=" * 70)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
styles = ['-', '--', '-.', ':', '-']

# 2a. 전체 범위 CDF
ax = axes[0]
for i, (name, errors) in enumerate(ablation_errors.items()):
    sorted_err = np.sort(errors)
    cdf = np.arange(1, len(sorted_err)+1) / len(sorted_err)
    short_name = name.split(". ")[1] if ". " in name else name
    ax.plot(sorted_err, cdf, label=short_name, color=colors[i], linestyle=styles[i], linewidth=1.5)

ax.set_xlabel("Prediction Error (MSE)", fontsize=13)
ax.set_ylabel("CDF (Cumulative Probability)", fontsize=13)
ax.set_title("Error CDF - Full Range", fontsize=14, fontweight='bold')
ax.legend(fontsize=9, loc='lower right')
ax.grid(True, alpha=0.3)
ax.set_xlim(0, 0.5)

# 2b. 꼬리 영역 확대 (상위 5%)
ax = axes[1]
for i, (name, errors) in enumerate(ablation_errors.items()):
    sorted_err = np.sort(errors)
    cdf = np.arange(1, len(sorted_err)+1) / len(sorted_err)
    short_name = name.split(". ")[1] if ". " in name else name
    ax.plot(sorted_err, cdf, label=short_name, color=colors[i], linestyle=styles[i], linewidth=1.5)

ax.set_xlabel("Prediction Error (MSE)", fontsize=13)
ax.set_ylabel("CDF (Cumulative Probability)", fontsize=13)
ax.set_title("Error CDF - Tail Region (Top 5%)", fontsize=14, fontweight='bold')
ax.legend(fontsize=9, loc='lower right')
ax.grid(True, alpha=0.3)
ax.set_xlim(0, 2.5)
ax.set_ylim(0.95, 1.001)
ax.axhline(y=0.99, color='gray', linestyle=':', alpha=0.5, label='p99')

plt.tight_layout()
plt.savefig("results_double_pendulum/error_cdf_comparison.png", dpi=200, bbox_inches='tight')
print("  -> results_double_pendulum/error_cdf_comparison.png 저장 완료")
plt.close()

# ================================================================
# 3. FTLE vs ERROR 상관관계 분석
# ================================================================
print("\n" + "=" * 70)
print("3. FTLE vs ERROR CORRELATION")
print("=" * 70)

ftle_file = os.path.join(WORK_DIR, "results_double_pendulum", "Test_errors_with_FTLE.csv")
base_file = os.path.join(WORK_DIR, "results_double_pendulum", "Test_errors_xy_baseline.csv")
prop_file = os.path.join(WORK_DIR, "results_double_pendulum", "Test_errors_xy_ftle_time_focal_no_rod.csv")
cols = ['L1', 'L2', 'm1', 'm2', 'omega1_0', 'omega2_0']

if all(os.path.exists(p) for p in [ftle_file, base_file, prop_file]):
    df_ftle = pd.read_csv(ftle_file)[cols + ['ftle']]
    df_base = pd.read_csv(base_file)[cols + ['prediction_error']].rename(
        columns={'prediction_error': 'error_baseline'}
    )
    df_prop = pd.read_csv(prop_file)[cols + ['prediction_error']].rename(
        columns={'prediction_error': 'error_proposed'}
    )
    merged = df_base.merge(df_prop, on=cols).merge(df_ftle, on=cols)

    ftles = merged['ftle'].values
    err_base = merged['error_baseline'].values
    err_prop = merged['error_proposed'].values

    corr_base = np.corrcoef(ftles, err_base)[0, 1]
    corr_prop = np.corrcoef(ftles, err_prop)[0, 1]
    spear_base = pd.Series(ftles).corr(pd.Series(err_base), method='spearman')
    spear_prop = pd.Series(ftles).corr(pd.Series(err_prop), method='spearman')

    print(f"  N samples: {len(merged)}")
    print(f"  FTLE range: [{ftles.min():.4f}, {ftles.max():.4f}]")
    print(f"  Baseline FTLE-error Pearson/Spearman: {corr_base:.4f} / {spear_base:.4f}")
    print(f"  Proposed FTLE-error Pearson/Spearman: {corr_prop:.4f} / {spear_prop:.4f}")

    fixed_bins = [0.00, 0.15, 0.20, 0.25, 0.30, 1.14]
    bin_rows = []
    print(f"\n  FTLE 구간별 고오차 비율(>0.24):")
    print(f"  {'FTLE Range':<18} {'N':>6} {'Baseline':>10} {'Proposed':>10} {'Change':>10}")
    for lo, hi in zip(fixed_bins[:-1], fixed_bins[1:]):
        mask = (merged['ftle'] >= lo) & (merged['ftle'] < hi)
        if hi == fixed_bins[-1]:
            mask = (merged['ftle'] >= lo) & (merged['ftle'] <= hi)
        sub = merged[mask]
        b = (sub['error_baseline'] > 0.24).mean() * 100
        p = (sub['error_proposed'] > 0.24).mean() * 100
        change = (p - b) / b * 100 if b > 0 else np.nan
        label = f"[{lo:.2f}, {hi:.2f})"
        print(f"  {label:<18} {len(sub):>6} {b:>9.2f}% {p:>9.2f}% {change:>+9.1f}%")
        bin_rows.append({
            'FTLE Range': label,
            'N': len(sub),
            'Baseline >0.24 (%)': f"{b:.2f}",
            'Proposed >0.24 (%)': f"{p:.2f}",
            'Change (%)': f"{change:.1f}",
        })

    pd.DataFrame(bin_rows).to_csv(
        "results_double_pendulum/ftle_failure_bins_no_rod.csv",
        index=False,
        encoding="utf-8-sig",
    )
    print("  -> results_double_pendulum/ftle_failure_bins_no_rod.csv 저장 완료")

    # 시각화
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    ax = axes[0]
    ax.scatter(ftles, err_base, s=3, alpha=0.25, label='Baseline', color='#1f77b4')
    ax.scatter(ftles, err_prop, s=3, alpha=0.25, label='Proposed', color='#d62728')
    ax.set_xlabel("FTLE", fontsize=13)
    ax.set_ylabel("Prediction Error (MSE)", fontsize=13)
    ax.set_title("FTLE vs Error (Baseline vs Proposed)", fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0.24, color='gray', linestyle='--', alpha=0.6, linewidth=1)
    ax.legend(fontsize=10)

    ax = axes[1]
    x = np.arange(len(bin_rows))
    width = 0.36
    b_vals = [float(r['Baseline >0.24 (%)']) for r in bin_rows]
    p_vals = [float(r['Proposed >0.24 (%)']) for r in bin_rows]
    ax.bar(x - width/2, b_vals, width, label='Baseline', color='#1f77b4', alpha=0.8)
    ax.bar(x + width/2, p_vals, width, label='Proposed', color='#d62728', alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([r['FTLE Range'] for r in bin_rows], rotation=25, ha='right')
    ax.set_ylabel(">0.24 Ratio (%)", fontsize=13)
    ax.set_title("High-Error Ratio by FTLE Range", fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    ax.legend(fontsize=10)

    plt.tight_layout()
    plt.savefig("results_double_pendulum/ftle_error_correlation.png", dpi=200, bbox_inches='tight')
    print("  -> results_double_pendulum/ftle_error_correlation.png 저장 완료")
    plt.close()
else:
    print("  [SKIP] FTLE/base/proposed files not found")

# ================================================================
# 4. Ablation 결과 시각화 (Bar chart)
# ================================================================
print("\n" + "=" * 70)
print("4. ABLATION BAR CHART")
print("=" * 70)

if len(ablation_errors) >= 3:
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    model_names = [name.split(". ")[1][:25] if ". " in name else name[:25] 
                   for name in ablation_errors.keys()]
    
    # 4a. Mean MSE
    ax = axes[0]
    means = [e.mean() for e in ablation_errors.values()]
    bars = ax.bar(range(len(means)), means, color=colors[:len(means)], alpha=0.8)
    ax.set_xticks(range(len(means)))
    ax.set_xticklabels(model_names, rotation=30, ha='right', fontsize=8)
    ax.set_ylabel("Mean MSE", fontsize=12)
    ax.set_title("Mean MSE (↓ better)", fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    for bar, val in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.0003,
                f'{val:.4f}', ha='center', va='bottom', fontsize=8)
    
    # 4b. Max Error
    ax = axes[1]
    maxes = [e.max() for e in ablation_errors.values()]
    bars = ax.bar(range(len(maxes)), maxes, color=colors[:len(maxes)], alpha=0.8)
    ax.set_xticks(range(len(maxes)))
    ax.set_xticklabels(model_names, rotation=30, ha='right', fontsize=8)
    ax.set_ylabel("Max Error", fontsize=12)
    ax.set_title("Max Error (↓ better)", fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    for bar, val in zip(bars, maxes):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.03,
                f'{val:.3f}', ha='center', va='bottom', fontsize=8)
    
    # 4c. >0.24 Ratio
    ax = axes[2]
    ratios = [(e > 0.24).mean() * 100 for e in ablation_errors.values()]
    bars = ax.bar(range(len(ratios)), ratios, color=colors[:len(ratios)], alpha=0.8)
    ax.set_xticks(range(len(ratios)))
    ax.set_xticklabels(model_names, rotation=30, ha='right', fontsize=8)
    ax.set_ylabel(">0.24 Ratio (%)", fontsize=12)
    ax.set_title("High-Error Ratio (↓ better)", fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    for bar, val in zip(bars, ratios):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{val:.2f}%', ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    plt.savefig("results_double_pendulum/ablation_bar_chart.png", dpi=200, bbox_inches='tight')
    print("  -> results_double_pendulum/ablation_bar_chart.png 저장 완료")
    plt.close()

print("\n" + "=" * 70)
print("분석 완료!")
print("=" * 70)
