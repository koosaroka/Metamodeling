"""
run_henon_v2.py - 대규모 에농-헤일스 E2E 파이프라인 (300K+ 학습 데이터)
1) 데이터 생성 (13^5 grid)
2) FTLE 계산
3) 테스트 데이터 생성 (기존 step2와 동일)
4) Baseline + Proposed 학습 & 평가
"""
import subprocess, sys, os, time

WORK_DIR = os.path.dirname(os.path.abspath(__file__))

STEPS = [
    ("Step 0: 대규모 학습 데이터 생성 (13^5)", "henon_data_gen_v2.py"),
    ("Step 1: FTLE 계산 (v2 데이터)", "step1_henon_ftle_calc_v2.py"),
    ("Step 2: 테스트 데이터 생성", "step2_henon_test_data_gen.py"),
    ("Step 3: 학습 파이프라인 (v2)", "step3_henon_pipeline_v2.py"),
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
    result = subprocess.run([sys.executable, "-u", path], cwd=WORK_DIR)
    elapsed = time.time() - t0
    m, s = divmod(int(elapsed), 60)
    h, m = divmod(m, 60)
    if result.returncode != 0:
        print(f"\n  [FAIL] {label} (exit code {result.returncode})")
        return False
    print(f"\n  [OK] {label} completed in {h}h {m}m {s}s")
    return True

if __name__ == "__main__":
    total_start = time.time()
    print("=" * 60)
    print("  Henon-Heiles V2 Pipeline (300K+ training data)")
    print("=" * 60)
    for label, script in STEPS:
        if not run_step(label, script):
            print(f"\n  Pipeline stopped at: {label}")
            sys.exit(1)
    total = time.time() - total_start
    m, s = divmod(int(total), 60)
    h, m = divmod(m, 60)
    print(f"\n{'='*60}")
    print(f"  ALL DONE!  Total elapsed: {h}h {m}m {s}s")
    print(f"{'='*60}")
