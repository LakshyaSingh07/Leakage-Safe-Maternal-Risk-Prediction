"""Check every number in the Springer manuscript and Supplementary Information.

1. Recomputes the new corrected tests (C1/C7) from the R7 fold metrics and the Garg-protocol folds with an independent
   implementation and compares them with results/primary_comparison_corrected_tests.csv.
2. Recomputes the grouped comparator means (C2) from the grouped fold files.
3. Every decimal number in the new documents must occur either in the verified December manuscript
   (313 checks by verify_manuscript.py; its numbers are stored in verified_inputs.json) or among the values of the new result files.
   Numbers that occur in neither are listed with their context.
Usage: python verify_springer.py <final_dir> [folder containing python-docx, if it is not installed]
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

D = Path(sys.argv[1])
if len(sys.argv) > 2:
    sys.path.insert(0, sys.argv[2])
import docx  # noqa: E402

R7 = D / "revision_experiments/R7_dec5_primary_comparison/results"; RES = D / "results"; HERE = D / "manuscript_springer"
fails = 0


def check(cond, msg):
    global fails
    if not cond:
        fails += 1; print("FAIL", msg)


# 1. corrected tests, independent implementation
tests = pd.read_csv(RES / "primary_comparison_corrected_tests.csv"); n_checked = 0
for setting, proto in (("grouped", "5 x 5 profile-grouped"), ("row_level", "10 x 10 row-level")):
    f = R7 / f"r7_{setting}_fold_metrics.csv"
    if not f.exists():
        print("not yet available:", f.name); continue
    d = pd.read_csv(f)
    if (R7 / f"r10_{setting}_fold_metrics.csv").exists():
        d = pd.concat([d, pd.read_csv(R7 / f"r10_{setting}_fold_metrics.csv").drop(columns="mid_factor")], ignore_index=True)
    ref = d[d.method == "Reference class-weighted stack"].sort_values(["repeat", "fold"])
    rho = (ref.test_rows / ref.train_rows).mean()
    for other in d.method.unique():
        if other.startswith("Reference"):
            continue
        o = d[d.method == other].sort_values(["repeat", "fold"])
        for m in ("accuracy", "macro_f1", "macro_auc", "mid_recall", "high_recall"):
            x = ref[m].to_numpy() - o[m].to_numpy(); n = len(x)
            se = x.std(ddof=1) * np.sqrt(1 / n + rho); tt = x.mean() / se; p = 2 * stats.t.sf(abs(tt), n - 1); h = stats.t.ppf(0.975, n - 1) * se
            r = tests[(tests.protocol == proto) & (tests.comparison == f"reference - {other}") & (tests.metric == m)].iloc[0]
            check(np.allclose([r.difference, r.ci_low, r.ci_high, r.p], [x.mean(), x.mean() - h, x.mean() + h, p], atol=1e-6), f"{proto} {other} {m}"); n_checked += 1
print("corrected tests recomputed:", n_checked)

# 2. grouped comparators
gc = pd.read_csv(RES / "grouped_comparators.csv")
for proto, fn in (("Grouped unique, n = 452", "grouped_unique_folds.csv"), ("Garg-style grouped, n = 1,014", "grouped_garg_folds.csv")):
    g = pd.read_csv(D / "analysis/results/grouped_cv" / fn)
    for k, lab in (("A", "Published ensemble"), ("S", "Plain stacking")):
        r = gc[(gc.protocol == proto) & (gc.model == lab)].iloc[0]
        check(np.isclose(r.mid_recall_mean, g[g.method == k].mid_recall.mean()) and np.isclose(r.accuracy_std, g[g.method == k].accuracy.std()), f"grouped comparator {proto} {lab}")


# 3. every number in the new documents
def doc_text(path):
    d = docx.Document(str(path)); parts = [p.text for p in d.paragraphs]
    for t in d.tables:
        for row in t.rows:
            parts += [c.text for c in row.cells]
    return "\n".join(parts).replace("−", "-")


NUM = re.compile(r"(?<![\w.])-?\d+(?:,\d{3})*\.\d+")
allowed = set(json.load(open(HERE / "verified_inputs.json", encoding="utf-8"))["verified_numbers"])


def add(x):
    if isinstance(x, (int, float, np.floating, np.integer)) and np.isfinite(x):
        for k in (1, 2, 3):
            allowed.add(f"{abs(x):.{k}f}"); allowed.add(f"{abs(100 * x):.{k}f}")


for f in ["primary_comparison_corrected_tests.csv", "grouped_comparators.csv", "decision_curve_uncertainty.csv", "related_cohort_recalibration.csv"]:
    for v in pd.read_csv(RES / f).select_dtypes("number").to_numpy().ravel():
        add(v)
for v in pd.read_csv(D / "revision_experiments/E3_repeated_cv/results/e3_nadeau_bengio_tests.csv").select_dtypes("number").to_numpy().ravel():
    add(v)
for v in pd.read_csv(D / "revision_experiments/E3_repeated_cv/results/e3_summary.csv").select_dtypes("number").to_numpy().ravel():
    add(v)
for v in pd.read_csv(D / "revision_experiments/E5_shap_nearduplicate/results/e5_background_summary.csv").select_dtypes("number").to_numpy().ravel():
    add(v)
for f in R7.glob("r10_*_fold_metrics.csv"):   # tuned medium-risk factors (R10)
    for v in pd.read_csv(f).select_dtypes("number").to_numpy().ravel():
        add(v)
    fac = pd.read_csv(f).mid_factor
    for v in (fac.median(), fac.min(), fac.max(), fac.mean()):
        add(v)
j11 = R7 / "r11_enlarged_background.json"
if j11.exists():
    def walk11(o):
        if isinstance(o, dict):
            [walk11(v) for v in o.values()]
        elif isinstance(o, list):
            [walk11(v) for v in o]
        elif isinstance(o, (int, float)):
            add(o)
    walk11(json.load(open(j11)))
j = R7 / "r8_background_stability.json"
if j.exists():
    def walk(o):
        if isinstance(o, dict):
            [walk(v) for v in o.values()]
        elif isinstance(o, list):
            [walk(v) for v in o]
        else:
            add(o)
    walk(json.load(open(j)))
    prof = pd.read_csv(R7 / "r8_clinically_normal_profiles.csv")
    for c in ("Age", "SystolicBP", "DiastolicBP", "BS", "BodyTemp", "HeartRate"):
        for v in (prof[c].min(), prof[c].median(), prof[c].max()):
            allowed.add(f"{v:g}")
# fixed constants of the methods (thresholds, settings, criteria) that are not results
allowed |= {"0.02778", "0.0367", "0.11", "7.8", "100.4", "0.05", "0.40", "0.10", "0.15", "0.20", "0.25", "0.30", "0.35", "0.5", "1.8", "0.6", "0.02", "0.442", "2.5", "0.8", "8.0",
            "12.0", "16.0", "6.4", "1.0", "0.01"}
P = "paper/Maternal_Risk_Reproduction_Study"   # names in the public repository
S = "paper/springer_format/Maternal_Risk_Reproduction_Study_Springer"
for name, alt in (("Maternal_Risk_Springer.docx", S + ".docx"), ("Maternal_Risk_Supplementary_Information.docx", S + "_Supplementary_Information.docx"), ("Response_to_third_review.docx", None),
                  ("Maternal_Risk_IEEE.docx", P + ".docx"),
                  ("Maternal_Risk_IEEE_Supplementary_Information.docx", P + "_Supplementary_Information.docx"),
                  ("Response_to_third_review_IEEE.docx", None),
                  ("Maternal_Risk_JBHI.docx", "manuscript_jbhi/Maternal_Risk_JBHI.docx"),
                  ("Maternal_Risk_JBHI_Supplementary_Information.docx", "manuscript_jbhi/Maternal_Risk_JBHI_Supplementary_Information.docx")):
    path = (D / "manuscript_jbhi" / name) if name.startswith("Maternal_Risk_JBHI") else (HERE / name if (HERE / name).exists() else (D / alt if alt else None))
    if path is None or not path.exists():
        continue
    txt = doc_text(path); unknown = []
    for m in NUM.finditer(txt):
        if txt[:m.start()].endswith(chr(10)) and re.match(r" [A-Z]", txt[m.end():m.end() + 2]):
            continue  # section number of a heading
        s = m.group(0).lstrip("-")
        if s not in allowed and s.replace(",", "") not in allowed:
            unknown.append((s, txt[max(0, m.start() - 60):m.end() + 20].replace("\n", " ")))
    print(f"{name}: {len(NUM.findall(txt))} numbers, {len(unknown)} not found in the verified manuscript or the result files")
    for s, ctx in unknown:
        fails += 1; print("   ", s, "|", ctx)
print("FAILURES:", fails)
