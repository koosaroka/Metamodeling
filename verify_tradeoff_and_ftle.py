"""
② 평균 성능 희생(Trade-off) 허용 범위 검증
③ FTLE 기반 샘플링 가중치가 극단 오차 지점을 정밀 타겟팅하는지 검증
"""
import pandas as pd
import numpy as np

# ── 데이터 로드 ──
results_dir = r"results_double_pendulum"

# Baseline 오차 (15625건)
df_base = pd.read_csv(f"{results_dir}/Test_errors_xy_baseline.csv")
df_base = df_base[['L1','L2','m1','m2','omega1_0','omega2_0','prediction_error']].copy()
df_base.rename(columns={'prediction_error': 'err_baseline'}, inplace=True)

# 제안 모델 오차 (15625건)
df_prop = pd.read_csv(f"{results_dir}/Test_errors_xy_ftle_time_focal_no_rod.csv")
df_prop.rename(columns={'prediction_error': 'err_proposed'}, inplace=True)

# FTLE 포함 데이터 (Test_errors_with_FTLE.csv)
df_ftle = pd.read_csv(f"{results_dir}/Test_errors_with_FTLE.csv")
df_ftle.rename(columns={'prediction_error': 'err_ftle_baseline'}, inplace=True)

# 같은 입력 조건으로 merge
merge_keys = ['L1','L2','m1','m2','omega1_0','omega2_0']
df = df_base[merge_keys + ['err_baseline']].copy()
df['err_proposed'] = df_prop['err_proposed'].values

# FTLE merge (소수점 매칭)
for c in merge_keys:
    df[c] = df[c].round(6)
    df_ftle[c] = df_ftle[c].round(6)

df_merged = pd.merge(df, df_ftle[merge_keys + ['ftle']], on=merge_keys, how='left')
print(f"FTLE merge 결과: {df_merged['ftle'].notna().sum()}/{len(df_merged)} 건 매칭됨")

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ② 평균 성능 희생 (Trade-off) 검증
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\n" + "="*70)
print("② 평균 성능 희생(Trade-off) 정밀 검증")
print("="*70)

df_merged['delta'] = df_merged['err_proposed'] - df_merged['err_baseline']

# 2-1. 전체 통계
n_improved = (df_merged['delta'] < 0).sum()
n_degraded = (df_merged['delta'] > 0).sum()
n_same = (df_merged['delta'] == 0).sum()
print(f"\n[개별 샘플 승패]")
print(f"  제안 모델이 더 좋은 케이스: {n_improved:,} ({100*n_improved/len(df_merged):.1f}%)")
print(f"  베이스라인이 더 좋은 케이스: {n_degraded:,} ({100*n_degraded/len(df_merged):.1f}%)")
print(f"  동일: {n_same:,}")

# 2-2. 오차 구간별 성능 변화
bins = [0, 0.001, 0.005, 0.01, 0.05, 0.1, 0.24, 0.5, 1.0, np.inf]
labels = ['<0.001', '0.001-0.005', '0.005-0.01', '0.01-0.05', 
          '0.05-0.1', '0.1-0.24', '0.24-0.5', '0.5-1.0', '>1.0']
df_merged['err_bin'] = pd.cut(df_merged['err_baseline'], bins=bins, labels=labels)

print(f"\n[Baseline 오차 구간별 제안모델 성능 변화]")
print(f"{'구간':<15} {'샘플수':>6} {'Baseline평균':>12} {'제안평균':>12} {'변화율':>8} {'개선비율':>8}")
print("-"*70)
for label in labels:
    mask = df_merged['err_bin'] == label
    if mask.sum() == 0:
        continue
    sub = df_merged[mask]
    mean_b = sub['err_baseline'].mean()
    mean_p = sub['err_proposed'].mean()
    change = 100*(mean_p - mean_b)/mean_b if mean_b > 0 else 0
    improved_ratio = 100 * (sub['delta'] < 0).sum() / len(sub)
    print(f"{label:<15} {mask.sum():>6} {mean_b:>12.6f} {mean_p:>12.6f} {change:>+7.1f}% {improved_ratio:>7.1f}%")

# 2-3. "쉬운 샘플" 성능 저하 규모 정량화
easy_mask = df_merged['err_baseline'] < 0.01  # Baseline에서 이미 충분히 정확한 샘플
easy = df_merged[easy_mask]
print(f"\n[쉬운 샘플(Baseline MSE<0.01) 성능 변화]")
print(f"  쉬운 샘플 수: {len(easy):,} ({100*len(easy)/len(df_merged):.1f}%)")
print(f"  Baseline 평균 MSE: {easy['err_baseline'].mean():.6f}")
print(f"  제안 모델 평균 MSE: {easy['err_proposed'].mean():.6f}")
print(f"  변화: {100*(easy['err_proposed'].mean() - easy['err_baseline'].mean())/easy['err_baseline'].mean():+.1f}%")
print(f"  쉬운 샘플 중 제안 모델이 더 나쁜 비율: {100*(easy['delta']>0).sum()/len(easy):.1f}%")
print(f"  쉬운 샘플 중 성능 저하 폭 최대: {easy['delta'].max():.6f}")
print(f"  쉬운 샘플 중 성능 저하 폭 p95: {easy[easy['delta']>0]['delta'].quantile(0.95):.6f}")

# 2-4. 공학적 허용 한계 검증 (절대적 오차 기준)
print(f"\n[공학적 허용 한계 관점]")
for thresh in [0.001, 0.005, 0.01]:
    base_pass = (df_merged['err_baseline'] < thresh).sum()
    prop_pass = (df_merged['err_proposed'] < thresh).sum()
    print(f"  MSE < {thresh}: Baseline {base_pass:,} / 제안 {prop_pass:,} (차이: {prop_pass - base_pass:+,})")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ③ FTLE 기반 샘플링 타겟팅 정밀도 검증
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\n" + "="*70)
print("③ FTLE 기반 샘플링 타겟팅 정밀도 검증")
print("="*70)

# FTLE가 있는 데이터만
df_f = df_merged.dropna(subset=['ftle']).copy()
print(f"\nFTLE 데이터 수: {len(df_f):,}")

# 3-1. FTLE-Error 전역 상관
from scipy import stats
r_base, p_base = stats.pearsonr(df_f['ftle'], df_f['err_baseline'])
r_spear, p_spear = stats.spearmanr(df_f['ftle'], df_f['err_baseline'])
print(f"\n[FTLE vs Baseline 오차 상관분석]")
print(f"  Pearson r = {r_base:.4f} (p = {p_base:.2e})")
print(f"  Spearman ρ = {r_spear:.4f} (p = {p_spear:.2e})")

# 3-2. 비선형 관계: FTLE 상위 20% vs 하위 80%에서의 실패율 비교
ftle_80pct = df_f['ftle'].quantile(0.80)
high_ftle = df_f[df_f['ftle'] >= ftle_80pct]
low_ftle = df_f[df_f['ftle'] < ftle_80pct]
print(f"\n[FTLE 상위 20% vs 하위 80% 비교]")
print(f"  FTLE 80th percentile: {ftle_80pct:.4f}")
print(f"  상위 20% ({len(high_ftle)}건): 평균오차={high_ftle['err_baseline'].mean():.6f}, >0.24 비율={100*(high_ftle['err_baseline']>0.24).sum()/len(high_ftle):.2f}%")
print(f"  하위 80% ({len(low_ftle)}건): 평균오차={low_ftle['err_baseline'].mean():.6f}, >0.24 비율={100*(low_ftle['err_baseline']>0.24).sum()/len(low_ftle):.2f}%")

# 3-3. 위양성/위음성 분석 (핵심 검증)
ftle_median = df_f['ftle'].median()
err_threshold = 0.24

# 위양성: FTLE 높은데 (상위 50%) 오차 낮은 경우
high_ftle_mask = df_f['ftle'] > ftle_median
high_err_mask = df_f['err_baseline'] > err_threshold

fp = (high_ftle_mask & ~high_err_mask).sum()  # FTLE↑, Error↓
fn = (~high_ftle_mask & high_err_mask).sum()  # FTLE↓, Error↑
tp = (high_ftle_mask & high_err_mask).sum()   # FTLE↑, Error↑
tn = (~high_ftle_mask & ~high_err_mask).sum() # FTLE↓, Error↓

print(f"\n[FTLE 위양성/위음성 분석 (FTLE median={ftle_median:.4f}, 오차 임계값=0.24)]")
print(f"  True Positive (FTLE↑, Error↑): {tp} ({100*tp/len(df_f):.2f}%)")
print(f"  False Positive (FTLE↑, Error↓): {fp} ({100*fp/len(df_f):.2f}%)")
print(f"  True Negative (FTLE↓, Error↓): {tn} ({100*tn/len(df_f):.2f}%)")
print(f"  False Negative (FTLE↓, Error↑): {fn} ({100*fn/len(df_f):.2f}%)")

precision = tp / (tp + fp) if (tp + fp) > 0 else 0
recall = tp / (tp + fn) if (tp + fn) > 0 else 0
print(f"  Precision: {precision:.4f}")
print(f"  Recall: {recall:.4f}")
print(f"  → FTLE가 '극단 오차 지점'을 타겟팅하는 정밀도: {precision:.1%}")
print(f"  → FTLE가 놓친 극단 오차 비율 (위음성): {100*fn/(tp+fn):.1f}%")

# 3-4. FTLE 5분위별 상세 분석
print(f"\n[FTLE 5분위(Quintile)별 오차 분포]")
df_f['ftle_quintile'] = pd.qcut(df_f['ftle'], 5, labels=['Q1(최저)', 'Q2', 'Q3', 'Q4', 'Q5(최고)'])
print(f"{'분위':<10} {'샘플수':>6} {'평균오차':>10} {'p95오차':>10} {'Max오차':>10} {'>0.24비율':>10} {'제안개선율':>10}")
print("-"*70)
for q in ['Q1(최저)', 'Q2', 'Q3', 'Q4', 'Q5(최고)']:
    mask = df_f['ftle_quintile'] == q
    sub = df_f[mask]
    mean_e = sub['err_baseline'].mean()
    p95_e = sub['err_baseline'].quantile(0.95)
    max_e = sub['err_baseline'].max()
    fail_rate = 100 * (sub['err_baseline'] > 0.24).sum() / len(sub)
    # 제안 모델 개선율
    mean_prop = sub['err_proposed'].mean()
    improvement = 100 * (mean_e - mean_prop) / mean_e if mean_e > 0 else 0
    print(f"{q:<10} {len(sub):>6} {mean_e:>10.6f} {p95_e:>10.6f} {max_e:>10.4f} {fail_rate:>9.2f}% {improvement:>+9.1f}%")

# 3-5. 핵심 질문: FTLE가 오차의 인과적 드라이버인가, 아니면 단순 상관인가?
# 질량비/길이비 통제 후 FTLE의 편상관 계산
print(f"\n[편상관 분석: 질량비·길이비 통제 후 FTLE→오차]")
df_f['mass_ratio'] = df_f['m1'] / df_f['m2']
df_f['length_ratio'] = df_f['L2'] / df_f['L1']

# 간단한 편상관: regression residual 방법
from numpy.polynomial import polynomial as P
# 질량비, 길이비로 FTLE 회귀 → 잔차(FTLE에서 질량/길이 효과 제거)
X = np.column_stack([df_f['mass_ratio'].values, df_f['length_ratio'].values])
from numpy.linalg import lstsq
A = np.column_stack([X, np.ones(len(X))])
coef_ftle, _, _, _ = lstsq(A, df_f['ftle'].values, rcond=None)
ftle_resid = df_f['ftle'].values - A @ coef_ftle

coef_err, _, _, _ = lstsq(A, df_f['err_baseline'].values, rcond=None)
err_resid = df_f['err_baseline'].values - A @ coef_err

r_partial, p_partial = stats.pearsonr(ftle_resid, err_resid)
print(f"  질량비·길이비 통제 후 편상관 Pearson r = {r_partial:.4f} (p = {p_partial:.2e})")
print(f"  → 물리 비대칭성을 제거해도 FTLE가 오차에 추가 정보를 주는가? {'예' if abs(r_partial) > 0.05 else '아니오 (매우 약함)'}")

print(f"\n{'='*70}")
print("분석 완료")
