import pandas as pd
import numpy as np

# Load data
df_base = pd.read_csv('Test_errors_xy_baseline.csv')
df_focal = pd.read_csv('Test_errors_with_FTLE.csv')

# Merge
cols = ['L1', 'L2', 'm1', 'm2', 'omega1_0', 'omega2_0']
df = pd.merge(df_base, df_focal, on=cols, suffixes=('_base', '_focal'))

# Decile analysis
df['ftle_decile'] = pd.qcut(df['ftle'], 10, labels=False)
summary = df.groupby('ftle_decile').agg({
    'ftle': 'mean',
    'prediction_error_base': ['mean', 'max'],
    'prediction_error_focal': ['mean', 'max']
}).round(4)

print('--- Decile Analysis (0=Easy, 9=Hard) ---')
print(summary)

# Max Error / Worst cases analysis
p99_base = df['prediction_error_base'].quantile(0.99)
worst_base = df[df['prediction_error_base'] >= p99_base]

p99_focal = df['prediction_error_focal'].quantile(0.99)
worst_focal = df[df['prediction_error_focal'] >= p99_focal]

print('\n--- Average FTLE Comparison ---')
print(f"Overall Average FTLE         : {df['ftle'].mean():.4f}")
print(f"FTLE of Top 1% Errors (Base) : {worst_base['ftle'].mean():.4f}")
print(f"FTLE of Top 1% Errors (Focal): {worst_focal['ftle'].mean():.4f}")

# How many of the Top 1% errors belong to the Top 20% FTLE?
p80_ftle = df['ftle'].quantile(0.80)
base_worst_in_high_ftle = (worst_base['ftle'] >= p80_ftle).mean()
print(f"\n[% of Top 1% Base Max Errors that occur in Top 20% FTLE zones]: {base_worst_in_high_ftle*100:.1f}%")
