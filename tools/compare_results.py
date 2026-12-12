"""Compares your results with the reference results of the paper.

Usage: python compare_results.py <your results folder or file> <reference folder or file> [tolerance]
Every number in each reference .json / .csv file is compared with the same number in your file.
"""
import json
import math
import os
import sys

import pandas as pd

mine, ref = sys.argv[1], sys.argv[2]
tol = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-6


def leaves(x, path=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from leaves(v, f"{path}/{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from leaves(v, f"{path}[{i}]")
    else:
        yield path, x


def numbers_json(f):
    return {p: v for p, v in leaves(json.load(open(f))) if isinstance(v, (int, float)) and not isinstance(v, bool)}


def numbers_csv(f):
    d = pd.read_csv(f)
    num = d.select_dtypes("number")
    return {f"row {i} / {c}": v for c in num.columns for i, v in enumerate(num[c].tolist())}


pairs = [(mine, ref)] if os.path.isfile(ref) else [
    (os.path.join(mine, os.path.relpath(os.path.join(dp, f), ref)), os.path.join(dp, f))
    for dp, _, fs in os.walk(ref) for f in sorted(fs) if f.endswith((".json", ".csv"))]
total_bad = 0
for m, r in pairs:
    name = os.path.relpath(r, ref) if os.path.isdir(ref) else os.path.basename(r)
    if not os.path.exists(m):
        print(f"MISSING  {name}  (not produced yet - run the notebook that creates it)")
        continue
    get = numbers_json if r.endswith(".json") else numbers_csv
    a, b = get(m), get(r)
    common = [k for k in b if k in a]
    bad = [(k, a[k], b[k]) for k in common
           if not (math.isnan(b[k]) and math.isnan(a[k])) and abs(a[k] - b[k]) > tol * max(1.0, abs(b[k]))]
    worst = max((abs(x - y) for _, x, y in bad), default=0.0)
    status = "MATCH   " if not bad and len(common) == len(b) else "DIFFERS "
    print(f"{status} {name}: {len(common)}/{len(b)} numbers compared, {len(bad)} differ" + (f" (largest difference {worst:.4g})" if bad else ""))
    for k, x, y in bad[:5]:
        print(f"           {k}: yours {x:.6g}  paper {y:.6g}")
    total_bad += len(bad)
print("\nAll numbers match the paper." if total_bad == 0 else f"\n{total_bad} numbers differ - small differences (e.g. in the 3rd decimal) can come from other CPUs or library builds.")
