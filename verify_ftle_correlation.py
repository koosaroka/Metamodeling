import pandas as pd
import numpy as np
import scipy.stats as stats

# Load Baseline errors
df_base = pd.read_csv('Test_errors_xy_baseline.csv')
# Load Focal errors and FTLE
df_focal = pd.read_csv('Test_errors_with_FTLE.csv')

# Merge to ensure consistent ordering based on input variables
cols = ['L1', 'L2', 'm1', 'm2', 'omega1_0', 'omega2_0']
merged = pd.merge(df_base, df_focal, on=cols, suffixes=('_base', '_focal'))

def analyze_correlation(name, err_col):
    corr_p, _ = stats.pearsonr(merged['ftle'], merged[err_col])
    corr_s, _ = stats.spearmanr(merged['ftle'], merged[err_col])
    print(f'[{name}] FTLE vs Mean Error Correlation:')
    print(f'  Pearson : {corr_p:.4f}')
    print(f'  Spearman: {corr_s:.4f}')
    
    p75 = merged['ftle'].quantile(0.75)
    p25 = merged['ftle'].quantile(0.25)
    high_ftle = merged[merged['ftle'] >= p75]
    low_ftle = merged[merged['ftle'] <= p25]
    print(f'  Top 25% FTLE Mean Error: {high_ftle[err_col].mean():.6f}')
    print(f'  Bot 25% FTLE Mean Error: {low_ftle[err_col].mean():.6f}')
    print(f'  Top 25% FTLE Max Error:  {high_ftle[err_col].max():.6f}')
    print(f'  Bot 25% FTLE Max Error:  {low_ftle[err_col].max():.6f}\n')

analyze_correlation('BASELINE', 'prediction_error_base')
analyze_correlation('FOCAL_V4', 'prediction_error_focal')
