"""Compare every numeric result table of the final manuscript, and the main numbers in the text, with values recomputed from saved folds/predictions.

Usage: python -X utf8 verify_manuscript.py <final_dir> <docx>      (pandas, scipy, scikit-learn; no model is trained)
"""
import json
import re
import sys
import zipfile
from decimal import Decimal
from pathlib import Path
from xml.etree import ElementTree as E

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

D = Path(sys.argv[1]); W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
body = E.fromstring(zipfile.ZipFile(sys.argv[2]).read("word/document.xml")).find(W + "body")
tx = lambda e: "".join(t.text or "" for t in e.iter(W + "t"))
T = [[[tx(c) for c in r.findall(W + "tc")] for r in t.findall(W + "tr")] for t in body.iter(W + "tbl")]
TEXT = "\n".join(tx(p) for p in body.iter(W + "p"))
ok = bad = 0


def num(where, shown, true, tol=0.0):
    """Correct if the true value lies within half a unit of the last printed digit."""
    global ok, bad
    s = shown.replace("−", "-").replace("+", "").replace(",", ""); half = 0.5 * 10 ** Decimal(s).as_tuple().exponent
    if abs(float(s) - true) <= half + 1e-7 + tol:
        ok += 1
    else:
        bad += 1; print(f"  MISMATCH {where}: paper {shown}, recomputed {true:.5f}")


def ms(where, cell, v):
    a, b = cell.split("±"); num(where + " mean", a.strip(), np.mean(v)); num(where + " sd", b.strip(), np.std(v, ddof=1))


def say(where, phrase, cond):
    global ok, bad
    if phrase not in TEXT:
        bad += 1; print("  NOT IN TEXT", where, "|", phrase)
    elif not cond:
        bad += 1; print("  MISMATCH", where, "|", phrase)
    else:
        ok += 1


loc = lambda p: D / p if (D / p).exists() else D / "reference_results" / p     # public repository: saved results
rd = lambda p: pd.read_csv(loc(p))
E1, E2, E3, E4, E5 = (f"revision_experiments/{n}/results/" for n in ("E1_ablation", "E2_grouped_iss", "E3_repeated_cv", "E4_calibration_clinical", "E5_shap_nearduplicate"))

# ---- Table II
t2, t3 = rd("reproduction/table2_comparison.csv"), rd("reproduction/table3_comparison.csv")
for r in T[1][1:8]:
    name = re.sub("[a-c]$", "", r[0]) if r[0][:-1].lower().endswith(("tree", "forest")) else r[0]
    k = {"Gaussian naive Bayes": "LR–Gaussian NB"}.get(name, name)
    for t, pc, oc, n in ((t3, 1, 2, "Tab3"), (t2, 3, 4, "Tab2")):
        s = t[t["Paper model"].str.lower() == k.lower()]; num(f"II {name} {n} paper", re.sub("[a-c]$", "", r[pc]), s["Paper acc (%)"].iloc[0])
        hit = s[np.isclose(s["Our acc (%)"], float(re.sub("[a-c]$", "", r[oc])))]
        ok += len(hit) > 0; bad += len(hit) == 0
        print("  II", name, n, r[oc], "<-", list(hit["Our configuration"]))

# ---- Tables III and IV
pb = rd("analysis/results/partB_cv_folds.csv"); g3 = rd("analysis/results/gap3_mid_risk_folds.csv"); e1 = rd(E1 + "e1_fold_metrics.csv")
nm = {"Weighted ensemble": "Weighted ensemble (authors)", "Published ensemble": "Weighted ensemble (authors)"}
for r in T[2][1:]:
    for d, a, m in (("orig", 1, 3), ("de-dup", 2, 4)):
        s = pb[pb.data.str.startswith(d) & (pb.model == nm.get(r[0], r[0]))]; assert len(s) == 10
        num(f"III {r[0]} {d} acc", r[a], s.accuracy.mean() * 100); num(f"III {r[0]} {d} mid", r[m], s["mid risk_recall"].mean())
iss = e1[e1.method.str.startswith("ISS")]
for r in T[3][1:]:
    if r[0].startswith("ISS"):
        s = iss
    elif r[0].startswith("Class"):
        s = g3[g3.method == "Stacking + class-weighted meta-learner"]
    elif r[0].startswith("Plain"):
        s = g3[g3.method == "Stacking (logistic meta-learner)"]
    else:
        s = pb[pb.data.str.startswith("de-dup") & (pb.model == nm.get(r[0], r[0]))].rename(columns={"mid risk_recall": "mid_recall", "high risk_recall": "high_recall"})
    assert len(s) == 10, r[0]
    for c, k in enumerate(("accuracy", "macro_f1", "macro_auc", "mid_recall", "high_recall"), 1):
        ms(f"IV {r[0]} {k}", r[c], s[k])

# ---- Table V, from fold metrics and stored predictions
f = rd(E3 + "e3_fold_metrics.csv"); p = rd(E3 + "e3_pooled_predictions.csv")
K = {"accuracy": "accuracy", "macro-F1": "macro_f1", "macro-AUC": "macro_auc", "medium R.": "mid_recall", "high R.": "high_recall"}
for (st, rep, fo), d in p.groupby(["setting", "repeat", "fold"]):
    for pre, c in (("Ref", "reference_prediction"), ("ISS", "iss_prediction")):
        a = f[(f.setting == st) & (f.repeat == rep) & (f.fold == fo) & f.method.str.startswith(pre)].iloc[0]; y = d.true_label
        got = ((d[c] == y).mean(), f1_score(y, d[c], average="macro"), (d[c] == 1)[y == 1].mean(), (d[c] == 2)[y == 2].mean())
        assert np.allclose(got, a[["accuracy", "macro_f1", "mid_recall", "high_recall"]].astype(float)), (st, rep, fo, pre)
print(f"  repeated-CV fold metrics equal those recomputed from {len(p)} stored predictions")
for r in T[4][1:]:
    st = "row_level" if r[0].startswith("10") else "grouped"; k = K[r[0].split(": ")[1]]; a = f[f.setting == st]
    A = a[a.method.str.startswith("ISS")].set_index(["repeat", "fold"]); B = a[a.method.str.startswith("Ref")].set_index(["repeat", "fold"]).loc[A.index]
    d = A[k] - B[k]; n = len(d); se = np.sqrt(d.var(ddof=1) * (1 / n + (A.test_rows / (452 - A.test_rows)).mean())); tc = stats.t.ppf(.975, n - 1)
    for w, sh, v in zip(("diff", "lo", "hi"), re.match(r"(\S+) \[(\S+), (\S+)\]", r[1]).groups(), (d.mean(), d.mean() - tc * se, d.mean() + tc * se)):
        num(f"V {r[0]} {w}", sh, v, 1e-5)
    num(f"V {r[0]} p", r[2], 2 * stats.t.sf(abs(d.mean() / se), n - 1), 1e-4)
    if "vs" in r[3]:
        z = p[p.setting == st]; z = z if k == "accuracy" else z[z.true_label == (1 if k == "mid_recall" else 2)]
        i, j = z.iss_prediction == z.true_label, z.reference_prediction == z.true_label; x, y = int((i & ~j).sum()), int((~i & j).sum()); pv = stats.binomtest(x, x + y).pvalue
        c = r[3].split("; "); say("V McNemar " + r[0], r[3], c[0] == f"{x} vs {y}" and (pv < .001 if c[1] == "<0.001" else abs(pv - float(c[1])) <= .00051))
for st, n, a, b in (("row_level", "Ref", "0.326", "0.137"), ("row_level", "ISS", "0.387", "0.134"), ("grouped", "Ref", "0.339", "0.118"), ("grouped", "ISS", "0.361", "0.119")):
    v = f[(f.setting == st) & f.method.str.startswith(n)].mid_recall; say(f"IV-C {st} {n}", f"{a} ± {b}", abs(v.mean() - float(a)) < .00051 and abs(v.std() - float(b)) < .00051)
say("IV-D grouped F1", "macro-F1 0.649", abs(f[(f.setting == "grouped") & f.method.str.startswith("Ref")].macro_f1.mean() - .649) < .00051)

# ---- Table VI
gu, gg = rd(E2 + "e2_unique_fold_metrics.csv"), rd(E2 + "e2_garg_fold_metrics.csv")
for r in T[5][1:]:
    s = e1 if r[0].startswith("Initial") else gu if r[0].startswith("Grouped") else gg; s = s[s.method.str.startswith("Reference" if r[1] == "Reference" else "ISS")]
    for c, k in enumerate(("accuracy", "macro_f1", "mid_recall"), 2):
        ms(f"VI {r[0]} {r[1]} {k}", r[c], s[k])

# ---- Table VII from raw SHAP lines and masking draws
L = rd(E5 + "e5_safety_rule_lines.csv"); pr = rd(E4 + "e4_probabilities.csv"); I = pr[pr.setting == "internal_oof"]
ref = I[I.method.str.startswith("Ref")].sort_values("source_row_index").reset_index(drop=True); isp = I[I.method.str.startswith("ISS")].sort_values("source_row_index").reset_index(drop=True)
wrong = (ref.predicted_label != ref.true_label).values; base = None
say("overall error", "27.4%", wrong.sum() == 124)
for r, b in zip(T[6][1:5], ("sample_50", "sample_100", "all_452", "clinically_normal_40")):
    l = L[L.background == b]; c = sorted(l[l.rule_changed_line].record.unique()); e = int(wrong[c].sum()); t = l[l.top3_feature].groupby("record").feature.agg(frozenset)
    base = t if base is None else base; d = int((t != base).sum())
    want = f"afety rule on {len(c)}/452 cards ({len(c) / 4.52:.1f}%); {e}/{len(c)} ({100 * e / len(c):.1f}%) misclassified"
    say("VII " + b, want if b == "sample_50" else f"Top-3 reasons differ on {d}/452 cards ({d / 4.52:.1f}%). S" + want, want in r[1])
fd = rd(E5 + "e5_faithfulness_random_draws.csv")
for i, r in enumerate(T[6][5:8], 1):
    d = fd[fd.masked_top_k == i]; m = re.search(r"(0\.\d+) vs (0\.\d+)", r[1]); num(f"VII top{i}", m[1], d.groupby("record").top_abs_change.first().mean()); num(f"VII random{i}", m[2], d.random_abs_change.mean())
d1 = fd[fd.masked_top_k == 1]; x = d1.groupby("record").agg(t=("top_abs_change", "first"), r=("random_abs_change", "mean"))
say("99.3%", "99.3% of the records", round(100 * (x.t > x.r).mean(), 1) == 99.3)
say("random draws", "median change of 0.027 (2.5th–97.5th percentile 0.001–0.347)", d1.random_abs_change.quantile([.025, .5, .975]).round(3).tolist() == [.001, .027, .347])
s5 = L[(L.background == "sample_50") & L.rule_changed_line].feature.value_counts()
say("rule sentences", "55 concern blood sugar, 12 age, and 2 diastolic", (s5["BS"], s5["Age"], s5["DiastolicBP"], s5.sum()) == (55, 12, 2, 69))

# ---- Table VIII from stored probabilities
N = rd(E5 + "e5_related_near_duplicate_records.csv"); rel = pr[pr.setting == "related_cohort"]; hi = (N["Risk Level"] == "High").values
for r in T[8][1:]:
    s = rel[rel.method.str.startswith("Ref" if r[0].startswith("Ref") else "ISS")].reset_index(drop=True); y = (s.true_label > 0).astype(int).values; assert (y == hi).all()
    keep = ~N.near_duplicate_within_tolerance.values if "after" in r[0] else np.ones(900, bool); y, s = y[keep], s[keep]; assert str(len(y)) in r[0]
    tn, fp, fn, tp = confusion_matrix(y, s[["p_low", "p_mid", "p_high"]].values.argmax(1) == 2).ravel()
    for c, v in enumerate((roc_auc_score(y, s.p_high), (tp + tn) / len(y), tp / (tp + fn), tn / (tn + fp), 2 * tp / (2 * tp + fp + fn)), 1):
        num(f"VIII {r[0]} col{c}", r[c], v)

# ---- Table IX
names = ["Reference", "Nested", "Engineered", "Six-model", "Sigmoid", "Conflict", "Sequential: nested", "Sequential: tuning", "ISS"]
for r, n in zip(T[9][1:], names):
    s = e1[e1.method.str.startswith(n)]; assert len(s) == 10, n
    for c, k in enumerate(("macro_f1", "mid_recall", "high_recall"), 1):
        ms(f"IX {r[0]} {k}", r[c], s[k])


# ---- Table X
def cal(y, q):
    z = np.clip(q, 1e-6, 1 - 1e-6); z = np.log(z / (1 - z))
    return minimize(lambda b: (np.logaddexp(0, b[0] + b[1] * z) - y * (b[0] + b[1] * z)).sum(), [0, 1], tol=1e-10).x


X = T[10]
for c, (s, rr) in enumerate(((ref, rel[rel.method.str.startswith("Ref")]), (isp, rel[rel.method.str.startswith("ISS")])), 1):
    P = s[["p_low", "p_mid", "p_high"]].values; y = s.true_label.values; h = (y == 2) * 1; a, b = cal(h, P[:, 2])
    num("X Brier int", X[1][c], ((P[:, 2] - h) ** 2).mean()); num("X a int", X[2][c], a, 2e-4); num("X b int", X[3][c], b, 2e-4); num("X multi", X[4][c], ((P - np.eye(3)[y]) ** 2).sum(1).mean())
    y2 = (rr.true_label > 0).astype(int).values; ph = rr.p_high.values; a, b = cal(y2, ph); num("X Brier rel", X[5][c], ((ph - y2) ** 2).mean()); num("X a rel", X[6][c], a, 2e-4); num("X b rel", X[7][c], b, 2e-4)
    say("mean P(high)", "the mean P(high) is 0.33 for each model against an observed proportion of 0.44", round(ph.mean(), 2) == .33 and round(y2.mean(), 2) == .44)
    u = P[:, 1] + P[:, 2]; g = y > 0; best = max(((u >= t)[g].mean(), t) for t in np.unique(u) if (u < t)[~g].mean() >= .8); num("X sens80", X[8][c], best[0]); num("X threshold", X[9][c], best[1])
    cm = confusion_matrix(y, P.argmax(1)); say("X confusion", X[10][c], X[10][c].replace(" ", "") == "/".join(",".join(map(str, w)) for w in cm))
    nb = lambda t: ((u >= t) & g).mean() - ((u >= t) & ~g).mean() * t / (1 - t); al = lambda t: g.mean() - (1 - g.mean()) * t / (1 - t)
    gain = [float(t) for t in np.round(np.arange(.05, .401, .01), 2) if nb(t) > max(al(t), 0) + 1e-9]
    print("  net benefit at .10/.20/.30:", [round(float(nb(t)), 4) for t in (.1, .2, .3)], "refer all:", [round(float(al(t)), 4) for t in (.1, .2, .3)], "| better than both defaults at:", gain)

# ---- data counts and remaining text numbers
u = rd("dataset/Maternal Health Risk Data Set.csv"); v = list(u.columns[:6]); lc = u.columns[6]; d = u.drop_duplicates(); g = d.groupby(v)[lc].transform("nunique") > 1
say("rows", "1,014 records", len(u) == 1014); say("unique", "452 unique rows (234 low, 106 mid, and 112 high)", d[lc].value_counts().to_dict() == {"low risk": 234, "high risk": 112, "mid risk": 106})
say("conflicts", "71 records form 35 groups", g.sum() == 71 and d[g].groupby(v).ngroups == 35); say("mid conflicts", "30 (28%)", (g & (d[lc] == "mid risk")).sum() == 30)
say("ceiling", "at most 92.0%", round(100 * d.groupby(v)[lc].agg(lambda s: s.value_counts().iloc[0]).sum() / 452, 1) == 92.0)
say("low recall shift", "0.936 to 0.871", [round(g3[g3.method == m].low_recall.mean(), 3) for m in ("Stacking (logistic meta-learner)", "Stacking + class-weighted meta-learner")] == [.936, .871])
js = loc("clinical_constraints/results/clinical_results.json").read_text(encoding="utf-8"); print("  CCOS shares:", sorted(set(re.findall(r"0\.(?:573|82[67])\d*", js))))
g2 = loc("analysis/results/gap_evidence/gap2_explanation_checks.json").read_text(encoding="utf-8"); print("  Spearman:", re.findall(r'"Spearman\(value, SHAP\)": ([-\d.]+),\s*"p": ([-\d.e]+)', g2))
print(f"\nchecks passed: {ok}; failed: {bad}")
