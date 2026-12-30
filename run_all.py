"""Run the offline analysis in the correct order.

python run_all.py              full analysis
python run_all.py --headline   panel, main result, conditional analysis,
                               robustness checks
"""
from pathlib import Path
import os
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / "outputs" / "logs"
# 17 needs 11; 25 needs 17; 26, 27, 30 and 31 need 25; 28 and 29 come last.
PREPARE = ["01", "10", "11", "17", "25"]
HEADLINE = PREPARE + ["26", "27", "30", "31"]
FULL = PREPARE + ["02", "03", "04", "12", "13", "14", "15", "18", "19", "21",
                  "22", "23", "26", "27", "30", "31", "28", "29"]

steps = HEADLINE if "--headline" in sys.argv[1:] else FULL
LOGS.mkdir(parents=True, exist_ok=True)
env = dict(os.environ, OMP_NUM_THREADS="1", MPLBACKEND="Agg",
           PYTHONIOENCODING="utf-8")
for n in steps:
    script = next((ROOT / "code").glob(f"{n}_*.py"))
    print(f"{script.name:34s}", end="", flush=True)
    t0 = time.time()
    log = LOGS / f"{script.stem}.txt"
    with open(log, "w", encoding="utf-8") as fh:
        rc = subprocess.run([sys.executable, str(script)], cwd=ROOT, env=env,
                            stdin=subprocess.DEVNULL, stdout=fh,
                            stderr=subprocess.STDOUT).returncode
    if rc:
        sys.exit(f"FAILED, see {log}")
    print(f"done  {time.time() - t0:5.0f} s")
print("\nFinished. Next: python code/compare_with_reference.py")
