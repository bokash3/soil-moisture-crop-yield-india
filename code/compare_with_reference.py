"""Compare freshly generated tables with the reference tables of the article.

Usage: python code/compare_with_reference.py
Numeric cells are compared with an absolute tolerance of 0.0015 (values are
quoted to three decimals in the article) or a relative one of 1e-6.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
bad = missing = 0
for ref in sorted((ROOT / "reference_tables").glob("T*.csv")):
    new = ROOT / "outputs" / "tables" / ref.name
    if not new.exists():
        note = "  (needs Earth Engine, script 24)" if ref.name.startswith("T24") else ""
        print(f"not run   {ref.name}{note}")
        missing += 1
        continue
    a, b = pd.read_csv(ref), pd.read_csv(new)
    if a.shape != b.shape or list(a.columns) != list(b.columns):
        print(f"DIFFERS   {ref.name}: shape or columns {a.shape} vs {b.shape}")
        bad += 1
        continue
    worst, ok = 0.0, True
    for c in a.columns:
        if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c]):
            x, y = a[c].to_numpy(float), b[c].to_numpy(float)
            ok &= bool(np.isclose(x, y, atol=0.0015, rtol=1e-6, equal_nan=True).all())
            d = np.abs(x - y)
            worst = max(worst, float(np.nanmax(d)) if np.isfinite(d).any() else 0.0)
        else:
            ok &= bool((a[c].fillna('').astype(str) == b[c].fillna('').astype(str)).all())
    bad += not ok
    print(f"{'ok      ' if ok else 'DIFFERS '}  {ref.name}  max abs difference {worst:.2g}")
print(f"\n{bad} table(s) differ, {missing} not run")
sys.exit(1 if bad else 0)
