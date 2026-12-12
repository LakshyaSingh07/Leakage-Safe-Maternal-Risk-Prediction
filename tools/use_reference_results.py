"""Copies our saved result files to the places where the scripts look for them, but only where you have no file of your own.

This allows the tables and figures to be rebuilt without repeating the long experiments. Usage: python use_reference_results.py <repository folder>
"""
import shutil
import sys
from pathlib import Path

root = Path(sys.argv[1]); ref = root / "reference_results"; n = kept = 0
for f in sorted(p for p in ref.rglob("*") if p.is_file()):
    t = root / f.relative_to(ref)
    if t.exists():
        kept += 1
    else:
        t.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(f, t); n += 1
print(f"{kept} result files of your own kept; {n} missing files taken from reference_results/")
