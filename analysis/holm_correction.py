"""Holm-adjusted p-values for the families of tests reported in the paper.

Family 1 - internal single-split comparisons of the class-weighted reference (earlier manuscript version; the final paper uses corrected repeated-CV tests).
Family 2 - external comparison with the published ensemble trained as in the paper: all six tests.
Family 3 - grouped-CV robustness check (unique records): all Wilcoxon and McNemar tests of W vs S and W vs A.
Usage: python -I holm_correction.py <final_dir>
"""
import json
import os
import sys

FINAL = sys.argv[1]
J = lambda *p: json.load(open(os.path.join(FINAL, *p)))


def holm(ps):
    names = list(ps)
    order = sorted(names, key=lambda k: ps[k])
    m, adj, run = len(order), {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * ps[k]))
        adj[k] = run
    return {k: {"raw": ps[k], "holm": adj[k]} for k in names}


g3 = J("analysis", "results", "gap_evidence", "gap3_significance.json")
ws, wa = g3["W vs S (true stacking)"], g3["W vs A (authors' ensemble (clean data))"]
fam1 = {
    "vsS mid recall (Wilcoxon)": ws["mid_recall"]["wilcoxon p (10 folds)"],
    "vsS mid detection (McNemar)": ws["McNemar on true mid-risk records"]["exact p"],
    "vsS high recall (Wilcoxon)": ws["high_recall"]["wilcoxon p (10 folds)"],
    "vsS macro F1 (Wilcoxon)": ws["macro_f1"]["wilcoxon p (10 folds)"],
    "vsS accuracy (Wilcoxon)": ws["accuracy"]["wilcoxon p (10 folds)"],
    "vsA accuracy (Wilcoxon)": wa["accuracy"]["wilcoxon p (10 folds)"],
    "vsA macro F1 (Wilcoxon)": wa["macro_f1"]["wilcoxon p (10 folds)"],
    "vsA high recall (Wilcoxon)": wa["high_recall"]["wilcoxon p (10 folds)"],
    "vsA high detection (McNemar)": wa["McNemar on true high-risk records"]["exact p"],
}
e = J("external_validation", "results", "external_significance.json")["D vs A"]
fam2 = {"AUC": e["AUC"]["p (two-sided)"], "Accuracy": e["Accuracy"]["p (two-sided)"], "High-risk recall": e["High-risk recall"]["p (two-sided)"],
        "F1 (high)": e["F1 (high)"]["p (two-sided)"], "McNemar overall": e["McNemar (overall correctness)"]["p (exact)"],
        "McNemar high-risk": e["McNemar (detection of true high-risk)"]["p (exact)"]}
out = {"family1_internal": holm(fam1), "family2_external_vs_published": holm(fam2)}
gp = os.path.join(FINAL, "analysis", "results", "grouped_cv", "grouped_unique_tests.json")
if os.path.exists(gp):
    gt = json.load(open(gp))["tests"]
    fam3 = {}
    for comp, t in gt.items():
        for m in ["accuracy", "macro_f1", "mid_recall", "high_recall"]:
            fam3[f"{comp} {m} (Wilcoxon)"] = t[m]["wilcoxon_p"]
        fam3[f"{comp} mid (McNemar)"] = t["McNemar mid"]["exact_p"]
        fam3[f"{comp} high (McNemar)"] = t["McNemar high"]["exact_p"]
    out["family3_grouped_unique"] = holm(fam3)
json.dump(out, open(os.path.join(FINAL, "analysis", "results", "holm_adjusted.json"), "w"), indent=1)
for fam, d in out.items():
    print(f"\n== {fam}")
    for k, v in d.items():
        print(f"  {k:40s} raw {v['raw']:.4f}   Holm {v['holm']:.4f}")
