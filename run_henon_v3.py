"""run_henon_v3.py - 100만 데이터 E2E 파이프라인"""
import subprocess, sys, os, time
WORK_DIR = os.path.dirname(os.path.abspath(__file__))
STEPS = [("Step 0: 데이터 생성 (16^5=1M)", "henon_data_gen_v3.py"),
         ("Step 1: FTLE 계산 (v3)", "step1_henon_ftle_calc_v3.py"),
         ("Step 3: 학습 (v3)", "step3_henon_pipeline_v3.py")]

def run_step(label, script):
    path = os.path.join(WORK_DIR, script)
    print(f"\n{'#'*60}\n  {label}\n{'#'*60}\n")
    t0 = time.time()
    r = subprocess.run([sys.executable, "-u", path], cwd=WORK_DIR)
    e = time.time()-t0; m,s=divmod(int(e),60); h,m=divmod(m,60)
    if r.returncode != 0: print(f"  [FAIL] {label}"); return False
    print(f"  [OK] {label} in {h}h{m}m{s}s"); return True

if __name__ == "__main__":
    t0 = time.time()
    for l,s in STEPS:
        if not run_step(l,s): sys.exit(1)
    e=time.time()-t0; m,s=divmod(int(e),60); h,m=divmod(m,60)
    print(f"\nALL DONE! Total: {h}h{m}m{s}s")
