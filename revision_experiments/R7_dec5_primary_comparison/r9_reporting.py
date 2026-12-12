"""R9 (third re-review): tables from saved predictions only; no model is fitted.

C1  Nadeau-Bengio corrected tests, class-weighted reference minus each comparator, on the R7 folds (10 x 10 row-level, 5 x 5 grouped)
    and on the 15 folds of the protocol of Garg et al. (analysis/results/grouped_cv/grouped_garg_folds.csv).
C2  Profile-grouped means for the published ensemble and plain stacking (10-fold grouped, seed 11; Garg protocol).
C8  Decision curves with 95% bootstrap bands (E4 out-of-fold probabilities, 2,000 record resamples) and from the 10 x 10 repeated-CV
    out-of-fold probabilities (mean and range over the 10 repetitions); referrals per 100 women.
C9  Intercept-only recalibration of P(high) on the related cohort.
R10 If present, plain stacking with a tuned medium-risk threshold (run_r10_tuned_threshold.py) is added to the C1 tests.
Usage: python -I r9_reporting.py <final_dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit
from scipy.stats import t as student_t
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

D = Path(sys.argv[1]); R7 = D / "revision_experiments/R7_dec5_primary_comparison/results"; OUT = D / "results"
REF = "Reference class-weighted stack"
MET = ["accuracy", "macro_f1", "macro_auc", "mid_recall", "high_recall"]


def corrected(diff, ratio):
    n = len(diff); m = diff.mean(); sd = diff.std(ddof=1); se = np.sqrt((1 / n + ratio) * sd ** 2); tc = student_t.ppf(.975, n - 1)
    p = 2 * student_t.sf(abs(m / se), n - 1) if se > 0 else 1.0
    return {"difference": m, "ci_low": m - tc * se, "ci_high": m + tc * se, "p": p, "n_resamples": n}


rows = []
for setting in ("row_level", "grouped"):
    f = R7 / f"r7_{setting}_fold_metrics.csv"
    if not f.exists():
        print("missing", f); continue
    d = pd.read_csv(f)
    f10 = R7 / f"r10_{setting}_fold_metrics.csv"   # R10: plain stacking with a tuned medium-risk threshold, same folds
    if f10.exists():
        d = pd.concat([d, pd.read_csv(f10).drop(columns="mid_factor")], ignore_index=True)
    ratio = (d.test_rows / d.train_rows).drop_duplicates().mean() if False else (d[d.method == REF].test_rows / d[d.method == REF].train_rows).mean()
    piv = {m: d.pivot(index=["repeat", "fold"], columns="method", values=m) for m in MET}
    for other in [c for c in piv["accuracy"].columns if c != REF]:
        for m in MET:
            rows.append({"protocol": {"row_level": "10 x 10 row-level", "grouped": "5 x 5 profile-grouped"}[setting], "comparison": f"reference - {other}", "metric": m,
                         "reference_mean": piv[m][REF].mean(), "comparator_mean": piv[m][other].mean(), **corrected((piv[m][REF] - piv[m][other]).to_numpy(), ratio)})
# protocol of Garg et al.: 1,014 rows, StratifiedGroupKFold(5) with seeds 7, 21, 42
u = pd.read_csv(D / "dataset/Maternal Health Risk Data Set.csv"); F = list(u.columns[:6]); X = u[F].to_numpy(float)
y = u.RiskLevel.map({"low risk": 0, "mid risk": 1, "high risk": 2}).to_numpy(); g = pd.factorize(pd.Series([tuple(r) for r in X]))[0]
sizes = [(len(tr), len(te)) for s in (7, 21, 42) for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=s).split(X, y, g)]
ratio = np.mean([te / tr for tr, te in sizes])
gg = pd.read_csv(D / "analysis/results/grouped_cv/grouped_garg_folds.csv")
assert len(gg[gg.method == "W"]) == 15 and np.allclose(gg[gg.method == "W"].accuracy.mean(), 0.6696828042699952)
name = {"S": "Plain stacking", "A": "Published ensemble", "XGB_garg": "XGBoost of Garg et al."}
for other in ("S", "A", "XGB_garg"):
    for m in MET:
        a = gg[gg.method == "W"].sort_values("fold")[m].to_numpy(); b = gg[gg.method == other].sort_values("fold")[m].to_numpy()
        rows.append({"protocol": "Garg et al., 3 x 5 grouped, 1,014 rows", "comparison": f"reference - {name[other]}", "metric": m, "reference_mean": a.mean(), "comparator_mean": b.mean(), **corrected(a - b, ratio)})
tests = pd.DataFrame(rows); tests.round(8).to_csv(OUT / "primary_comparison_corrected_tests.csv", index=False)
print(tests[tests.metric.isin(["mid_recall", "macro_f1", "high_recall"])].round(3).to_string())

# C2: grouped means of the published ensemble and plain stacking (same folds as Table VI)
gu = pd.read_csv(D / "analysis/results/grouped_cv/grouped_unique_folds.csv"); c2 = []
for proto, t in (("Grouped unique, n = 452", gu), ("Garg-style grouped, n = 1,014", gg)):
    for k, lab in (("A", "Published ensemble"), ("S", "Plain stacking")):
        s = t[t.method == k]; c2.append({"protocol": proto, "model": lab, **{f"{m}_{st}": getattr(s[m], st)() for m in ("accuracy", "macro_f1", "mid_recall") for st in ("mean", "std")}})
pd.DataFrame(c2).round(8).to_csv(OUT / "grouped_comparators.csv", index=False); print(pd.DataFrame(c2).round(3).to_string())

# C8: decision curves with uncertainty
TH = np.round(np.arange(0.05, 0.401, 0.01), 2)
nb = lambda yy, u, t: ((u >= t) & yy).mean() - ((u >= t) & ~yy).mean() * t / (1 - t)
e4 = pd.read_csv(D / "revision_experiments/E4_calibration_clinical/results/e4_probabilities.csv"); I = e4[e4.setting == "internal_oof"]
rng = np.random.default_rng(11); B = [rng.integers(0, 452, 452) for _ in range(2000)]; rows = []
for meth, lab in ((REF, "Class-weighted reference"), (None, "ISS")):
    s = I[I.method == meth] if meth else I[I.method.str.startswith("ISS")]; s = s.sort_values("source_row_index")
    yy = (s.true_label > 0).to_numpy(); u = (s.p_mid + s.p_high).to_numpy()
    for t in TH:
        bm = np.array([nb(yy[b], u[b], t) for b in B]); ba = np.array([yy[b].mean() - (1 - yy[b].mean()) * t / (1 - t) for b in B]); d = bm - np.maximum(ba, 0)
        rows.append({"source": "E4 single split", "model": lab, "threshold": t, "net_benefit": nb(yy, u, t), "nb_low": np.percentile(bm, 2.5), "nb_high": np.percentile(bm, 97.5),
                     "treat_all": yy.mean() - (1 - yy.mean()) * t / (1 - t), "gain_over_best_default": nb(yy, u, t) - max(yy.mean() - (1 - yy.mean()) * t / (1 - t), 0),
                     "gain_low": np.percentile(d, 2.5), "gain_high": np.percentile(d, 97.5), "referrals_per_100": 100 * (u >= t).mean(),
                     "detected_per_100": 100 * ((u >= t) & yy).mean(), "missed_per_100": 100 * ((u < t) & yy).mean()})
pr = R7 / "r7_row_level_probabilities.csv"
if pr.exists():
    p7 = pd.read_csv(pr)
    for meth in (REF, "Plain stacking", "Published ensemble", "Logistic regression, class-weighted"):
        s = p7[p7.method == meth]
        for t in TH:
            v = [nb((r.true_label > 0).to_numpy(), (r.p_mid + r.p_high).to_numpy(), t) for _, r in s.groupby("repeat")]
            al = [((r.true_label > 0).mean() - (1 - (r.true_label > 0).mean()) * t / (1 - t)) for _, r in s.groupby("repeat")]
            rows.append({"source": "10 x 10 repeated CV", "model": meth, "threshold": t, "net_benefit": np.mean(v), "nb_low": np.min(v), "nb_high": np.max(v), "treat_all": np.mean(al),
                         "gain_over_best_default": np.mean(np.array(v) - np.maximum(al, 0)), "referrals_per_100": 100 * np.mean([(r.p_mid + r.p_high >= t).mean() for _, r in s.groupby("repeat")])})
dc = pd.DataFrame(rows); dc.round(6).to_csv(OUT / "decision_curve_uncertainty.csv", index=False)
print(dc[dc.threshold.isin([0.1, 0.2, 0.3])].round(3).to_string())

# C9: intercept-only recalibration on the related cohort
rel = e4[e4.setting == "related_cohort"]; rows = []
for meth, lab in ((REF, "Class-weighted reference"), (None, "ISS")):
    s = rel[rel.method == meth] if meth else rel[rel.method.str.startswith("ISS")]
    yy = (s.true_label > 0).to_numpy().astype(int); p = np.clip(s.p_high.to_numpy(), 1e-6, 1 - 1e-6); z = logit(p)
    a = brentq(lambda c: expit(z + c).mean() - yy.mean(), -10, 10); q = expit(z + a)
    for name_, v, cut in (("original, argmax class", p, None), ("original, P(high) >= 0.5", p, .5), ("intercept-recalibrated, P(high) >= 0.5", q, .5)):
        h = (s[["p_low", "p_mid", "p_high"]].to_numpy().argmax(1) == 2) if cut is None else (v >= cut)
        tp = (h & (yy == 1)).sum(); tn = (~h & (yy == 0)).sum()
        rows.append({"model": lab, "version": name_, "intercept_shift": a if "recal" in name_ else 0.0, "mean_p_high": v.mean(), "observed": yy.mean(), "brier": ((v - yy) ** 2).mean(),
                     "auc": roc_auc_score(yy, v), "sensitivity": tp / yy.sum(), "specificity": tn / (1 - yy).sum()})
c9 = pd.DataFrame(rows); c9.round(6).to_csv(OUT / "related_cohort_recalibration.csv", index=False); print(c9.round(3).to_string())
