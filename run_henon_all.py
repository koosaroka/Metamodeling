"""
run_henon_all.py
================
Henon-Heiles E2E 파이프라인 통합 실행 스크립트.
step1 -> step2 -> step3 을 순차적으로 실행한다.

Usage:
    python run_henon_all.py
"""
import subprocess
import sys
import os
import time

WORK_DIR = os.path.dirname(os.path.abspath(__file__))

STEPS = [
    ("Step 1: FTLE 계산",       "step1_henon_ftle_calc.py"),
    ("Step 2: 테스트 데이터 생성", "step2_henon_test_data_gen.py"),
    ("Step 3: 학습 파이프라인",    "step3_henon_pipeline.py"),
]


def run_step(label, script):
    path = os.path.join(WORK_DIR, script)
    if not os.path.exists(path):
        print(f"  [ERROR] {script} not found!")
        return False

    print(f"\n{'#'*60}")
    print(f"  {label}")
    print(f"  Script: {script}")
    print(f"{'#'*60}\n")

    t0 = time.time()
    result = subprocess.run(
        [sys.executable, path],
        cwd=WORK_DIR,
    )
    elapsed = time.time() - t0
    m, s = divmod(int(elapsed), 60)
    h, m = divmod(m, 60)

    if result.returncode != 0:
        print(f"\n  [FAIL] {label} (exit code {result.returncode})")
        print(f"  Elapsed: {h}h {m}m {s}s")
        return False

    print(f"\n  [OK] {label} completed in {h}h {m}m {s}s")
    return True


if __name__ == "__main__":
    total_start = time.time()
    print("=" * 60)
    print("  Henon-Heiles E2E Pipeline")
    print("  Steps: FTLE -> Test Data -> Baseline+Proposed Training")
    print("=" * 60)

    for label, script in STEPS:
        ok = run_step(label, script)
        if not ok:
            print(f"\n  Pipeline stopped at: {label}")
            sys.exit(1)

    total = time.time() - total_start
    m, s = divmod(int(total), 60)
    h, m = divmod(m, 60)
    print(f"\n{'='*60}")
    print(f"  ALL DONE!  Total elapsed: {h}h {m}m {s}s")
    print(f"{'='*60}")
    print(f"\n  Output files:")
    print(f"    henon_ftle_values.npy")
    print(f"    data_henon_test/")
    print(f"    results_henon_heiles/scalers_henon.pkl")
    print(f"    results_henon_heiles/best_henon_baseline.pth")
    print(f"    results_henon_heiles/best_henon_proposed.pth")
    print(f"    results_henon_heiles/Test_errors_henon_baseline.csv")
    print(f"    results_henon_heiles/Test_errors_henon_proposed.csv")
