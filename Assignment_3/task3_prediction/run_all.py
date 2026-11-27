"""Reproduce every Task 3 output in order:  python run_all.py

Steps 01-04b use development data only. Step 05 is the single frozen test
evaluation; rerunning it reproduces identical numbers because every split,
seed and specification is fixed (check logs/test_run_log.md).
"""
import subprocess
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
STEPS = ["01_audit_split.py", "02_iteration1.py", "03_iteration1_figures.py",
         "04_iteration2.py", "04b_iteration2_figures.py", "05_final_test.py",
         "05b_test_figures.py", "06_workflow_diagram.py", "07_extra_candidates.py"]

if __name__ == "__main__":
    t0 = time.time()
    for s in STEPS:
        print(f"\n=== {s} ===", flush=True)
        r = subprocess.run([sys.executable, s], cwd=SRC)
        if r.returncode:
            sys.exit(f"step {s} failed with exit code {r.returncode}")
    print(f"\nall steps finished in {time.time() - t0:.0f}s")
