import pandas as pd
import numpy as np
import glob
import os

path = r"c:/Users/user/Desktop/메타모델링/메타모델링 실습/CDE학회/좌표로 예측/Test_errors*.csv"
files = glob.glob(path)

results = []
for f in files:
    try:
        df = pd.read_csv(f)
        if 'prediction_error' in df.columns:
            e = pd.to_numeric(df['prediction_error'], errors='coerce').dropna().values
            mean_err = e.mean()
            median_err = np.median(e)
            max_err = e.max()
            std_err = e.std()
            p95 = np.percentile(e, 95)
            p99 = np.percentile(e, 99)
            gt_024 = (e > 0.24).mean()
            
            results.append({
                'Model': os.path.basename(f),
                'Mean': mean_err,
                'p95': p95,
                'p99': p99,
                'Max': max_err,
                '>0.24 Ratio': gt_024
            })
    except Exception as e:
        pass

res_df = pd.DataFrame(results).sort_values('>0.24 Ratio')
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)
print(res_df.to_string(index=False))
res_df.to_csv(r"c:/Users/user/Desktop/메타모델링/메타모델링 실습/CDE학회/좌표로 예측/error_summary_advanced.csv", index=False)
