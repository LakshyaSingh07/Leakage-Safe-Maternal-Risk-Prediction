"""Experiment: clinically constrained ordinal stacking (CCOS, model M) vs the current class-weighted stacking (model W).

PRE-DECLARED ADOPTION RULE (fixed before running; not changed afterwards)
  M replaces W only if BOTH hold:
   (a) clinical direction: pooled over all clinically abnormal readings (SBP >= 140, DBP >= 90, BS >= 7.8, temperature
       >= 100.4 F, heart rate > 100, age < 20 or >= 35), the share whose exact SHAP value for P(high) is positive is
       >= 0.90 for the final M model AND higher than for the final W model;
   (b) under profile-grouped 10-fold CV on the 452 unique records, neither medium-risk recall nor high-risk recall of M is
       significantly lower than that of W (two-sided Wilcoxon over folds, p < 0.05 with a lower mean = failure).
  The external dataset is used once, after the decision, and its result is reported whatever it is.

Usage: python -I run_clinical.py <UCI csv> <external csv> <current model.joblib> <out_dir>
"""
import json
import os
import sys
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import shap
from catboost import CatBoostClassifier
from scipy.stats import binomtest, kendalltau, spearmanr, wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from clinical_model import ClinicalOrdinalStack  # noqa: E402

uci_csv, ext_csv, cur_model, out = sys.argv[1:5]
os.makedirs(out, exist_ok=True)
SEED = 11
F = ["Age", "SystolicBP", "DiastolicBP", "BS", "BodyTemp", "HeartRate"]
ORDER = ["low risk", "mid risk", "high risk"]
raw = pd.read_csv(uci_csv)
df = raw.drop_duplicates().reset_index(drop=True)
X = df[F].to_numpy(dtype=float)
y = df["RiskLevel"].map({c: i for i, c in enumerate(ORDER)}).to_numpy()
groups = pd.factorize(pd.Series([tuple(r) for r in X]))[0]
n = len(y)
LOG = {"rule": __doc__.split("PRE-DECLARED ADOPTION RULE")[1].split("Usage:")[0].strip()}
t0 = time.time()
tick = lambda s: print(f"[{(time.time() - t0) / 60:5.1f} min] {s}", flush=True)


def base():
    return [CatBoostClassifier(iterations=1111, learning_rate=0.02778, depth=10, loss_function="MultiClass",
                               verbose=False, random_state=SEED, thread_count=4),
            XGBClassifier(max_depth=10, random_state=SEED, n_jobs=4),
            RandomForestClassifier(n_estimators=205, max_leaf_nodes=8, max_features="sqrt", max_depth=14, random_state=SEED, n_jobs=4)]


def fit_W(Xtr, ytr, gtr=None):
    """Current model: class-weighted stacking (inner CV grouped when groups are given)."""
    if gtr is not None:
        inner = StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(Xtr, ytr, gtr)
    else:
        inner = StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xtr, ytr)
    Z = np.zeros((len(ytr), 9))
    for a, b in inner:
        for j, m in enumerate(base()):
            Z[b, 3 * j:3 * j + 3] = m.fit(Xtr[a], ytr[a]).predict_proba(Xtr[b])
    full = [m.fit(Xtr, ytr) for m in base()]
    meta = LogisticRegression(max_iter=5000, class_weight="balanced").fit(Z, ytr)

    class _W:
        def predict_proba(self, Xq):
            return meta.predict_proba(np.hstack([m.predict_proba(Xq) for m in full]))
    return _W()


def metrics(yt, P):
    pr = P.argmax(1)
    rec = recall_score(yt, pr, labels=[0, 1, 2], average=None, zero_division=0)
    return {"accuracy": accuracy_score(yt, pr), "macro_f1": f1_score(yt, pr, average="macro"),
            "macro_auc": roc_auc_score(yt, P, multi_class="ovr"), "low_recall": rec[0], "mid_recall": rec[1], "high_recall": rec[2]}


# ---------------------------------------------------------------- 0. monotonicity check of M
M0 = ClinicalOrdinalStack().fit(X, y)
rng = np.random.default_rng(SEED)
viol = 0
for j in range(1, 6):                                   # SBP, DBP, BS, temperature, heart rate
    Xa = X[rng.integers(0, n, 300)].copy()
    lo, hi = X[:, j].min(), X[:, j].max()
    grid = np.linspace(lo, hi, 25)
    for r in Xa:
        R = np.repeat(r[None], 25, 0); R[:, j] = grid
        viol += int(np.sum(np.diff(M0.predict_proba(R)[:, 2]) < -1e-9))
LOG["monotonicity violations of P(high) (5 features x 300 records x 25-step grids)"] = viol
tick(f"monotonicity check: {viol} violations")

# ---------------------------------------------------------------- 1. profile-grouped CV (primary) : W and M
splits = list(StratifiedGroupKFold(10, shuffle=True, random_state=SEED).split(X, y, groups))
rows, oof = [], {"W": np.zeros(n, int), "M": np.zeros(n, int)}
fold_M = []
for k, (tr, te) in enumerate(splits):
    PW = fit_W(X[tr], y[tr], groups[tr]).predict_proba(X[te])
    mM = ClinicalOrdinalStack(groups=groups[tr]).fit(X[tr], y[tr]); fold_M.append(mM)
    PM = mM.predict_proba(X[te])
    for name, P in (("W", PW), ("M", PM)):
        rows.append({"protocol": "grouped", "fold": k, "method": name, **metrics(y[te], P)})
        oof[name][te] = P.argmax(1)
    tick(f"grouped fold {k + 1}/10")
# ---------------------------------------------------------------- 2. row-level CV (original main protocol): M vs saved W
saved = pd.read_csv(os.path.join(os.path.dirname(HERE), "analysis", "results", "gap_evidence", "oof_predictions.csv"))
oof_row = {"W": saved.pred_W.to_numpy(), "M": np.zeros(n, int)}
assert np.array_equal(saved.y.to_numpy(), y)
for k, (tr, te) in enumerate(StratifiedKFold(10, shuffle=True, random_state=SEED).split(X, y)):
    assert np.array_equal(np.sort(np.where(saved.fold == k)[0]), np.sort(te))
    PM = ClinicalOrdinalStack().fit(X[tr], y[tr]).predict_proba(X[te])
    oof_row["M"][te] = PM.argmax(1)
    rows.append({"protocol": "row", "fold": k, "method": "M", **metrics(y[te], PM)})
tick("row-level CV done")
cv = pd.DataFrame(rows)
w_row = pd.read_csv(os.path.join(os.path.dirname(HERE), "analysis", "results", "gap3_mid_risk_folds.csv"))
w_row = w_row[w_row.method == "Stacking + class-weighted meta-learner"].assign(protocol="row", method="W")
cv = pd.concat([cv, w_row[cv.columns.intersection(w_row.columns)]], ignore_index=True)
cv.to_csv(os.path.join(out, "cv_folds.csv"), index=False)
LOG["cv_means"] = cv.groupby(["protocol", "method"])[["accuracy", "macro_f1", "macro_auc", "low_recall", "mid_recall", "high_recall"]].mean().round(4).reset_index().to_dict("records")


def compare(protocol, o):
    res = {}
    for m in ["accuracy", "macro_f1", "macro_auc", "mid_recall", "high_recall"]:
        a = cv[(cv.protocol == protocol) & (cv.method == "M")].sort_values("fold")[m].to_numpy()
        b = cv[(cv.protocol == protocol) & (cv.method == "W")].sort_values("fold")[m].to_numpy()
        res[m] = {"M": float(a.mean()), "W": float(b.mean()), "diff": float(a.mean() - b.mean()),
                  "wilcoxon_p": float(wilcoxon(a, b).pvalue) if not np.allclose(a, b) else 1.0}
    for cls, lab in [(1, "mid"), (2, "high")]:
        idx = y == cls
        cm, cw = o["M"][idx] == cls, o["W"][idx] == cls
        b1, c1 = int(np.sum(cm & ~cw)), int(np.sum(~cm & cw))
        res[f"McNemar {lab}"] = {"only M": b1, "only W": c1, "exact_p": float(binomtest(b1, b1 + c1).pvalue) if b1 + c1 else 1.0}
    return res


LOG["grouped_M_vs_W"] = compare("grouped", oof)
LOG["row_M_vs_W"] = compare("row", oof_row)

# ---------------------------------------------------------------- 3. explanation checks
background = shap.sample(pd.DataFrame(X, columns=F), 50, random_state=SEED).to_numpy()


def shap_high(model, Xq):
    ex = shap.explainers.Exact(lambda d: model.predict_proba(np.asarray(d))[:, 2], shap.maskers.Independent(background, max_samples=50))
    return ex(Xq).values


final_M = ClinicalOrdinalStack().fit(X, y)
joblib.dump(final_M, os.path.join(out, "ccos_model.joblib"))
final_W = joblib.load(cur_model)
ABN = {"SystolicBP": X[:, 1] >= 140, "DiastolicBP": X[:, 2] >= 90, "BS": X[:, 3] >= 7.8, "BodyTemp": X[:, 4] >= 100.4,
       "HeartRate": X[:, 5] > 100, "Age": (X[:, 0] < 20) | (X[:, 0] >= 35)}


def explanation_report(model, S):
    rep, pos, tot = {}, 0, 0
    for j, f in enumerate(F):
        ab = ABN[f]
        if ab.any():
            pos += int(np.sum(S[ab, j] > 0)); tot += int(ab.sum())
        rep[f] = {"abnormal": int(ab.sum()), "share_positive": float(np.mean(S[ab, j] > 0)) if ab.any() else None,
                  "spearman": float(spearmanr(X[:, j], S[:, j])[0])}
    top3 = np.argsort(-np.abs(S), 1)[:, :3]
    fired = np.array([any(ABN[F[j]][r] and S[r, j] <= 0 for j in top3[r]) for r in range(n)])
    lines = sum(int(ABN[F[j]][r] and S[r, j] <= 0) for r in range(n) for j in top3[r])
    p = model.predict_proba(X)[:, 2]
    faith, B = {}, len(background)
    for kk in (1, 2, 3):
        rr = np.random.default_rng(SEED)
        sets = []                                # per record: top-k SHAP features, then five random draws
        for r in range(n):
            sets.append((r, list(np.argsort(-np.abs(S[r]))[:kk])))
            sets += [(r, list(rr.choice(6, kk, replace=False))) for _ in range(5)]
        Xm = np.repeat(X[[r for r, _ in sets]], B, 0)
        for i, (_, fs) in enumerate(sets):
            Xm[i * B:(i + 1) * B][:, fs] = background[:, fs]
        m = model.predict_proba(Xm)[:, 2].reshape(len(sets), B).mean(1).reshape(n, 6)   # one batched prediction
        dt, dr = np.abs(p - m[:, 0]), np.abs(p[:, None] - m[:, 1:]).mean(1)
        faith[f"top{kk}"] = {"shap_ranked": float(dt.mean()), "random": float(dr.mean()), "share_top_gt_random": float(np.mean(dt > dr)),
                             "wilcoxon_p": float(wilcoxon(dt, dr).pvalue)}
    return {"pooled_share_positive_abnormal": pos / tot, "abnormal_readings": tot, "by_feature": rep,
            "safety_rule_cards": float(fired.mean()), "safety_rule_lines": lines, "faithfulness": faith,
            "global_importance": dict(zip(F, np.abs(S).mean(0).round(4).tolist()))}


S_M = shap_high(final_M, X); np.save(os.path.join(out, "shap_M.npy"), S_M)
tick("SHAP final M done")
S_W = np.load(os.path.join(os.path.dirname(HERE), "analysis", "results", "gap_evidence", "shap_final_model.npy"))
LOG["explanations_M"] = explanation_report(final_M, S_M)
LOG["explanations_W"] = explanation_report(final_W, S_W)
tick("explanation reports done")
SF = np.array([shap_high(m, X) for m in fold_M])              # stability of M across the 10 grouped fold models
gi = np.abs(SF).mean(1); ranks = np.argsort(np.argsort(-gi, 1), 1)
taus = [kendalltau(ranks[i], ranks[j])[0] for i in range(10) for j in range(i + 1, 10)]
same_top = np.mean([len({int(np.argmax(np.abs(SF[k, r]))) for k in range(10)}) == 1 for r in range(n)])
LOG["stability_M"] = {"kendall_tau_mean": float(np.mean(taus)), "kendall_tau_min": float(np.min(taus)), "same_first_reason_all_models": float(same_top)}
tick("stability done")

# ---------------------------------------------------------------- 4. decision by the pre-declared rule
eM, eW = LOG["explanations_M"]["pooled_share_positive_abnormal"], LOG["explanations_W"]["pooled_share_positive_abnormal"]
g = LOG["grouped_M_vs_W"]
worse = lambda m: g[m]["diff"] < 0 and g[m]["wilcoxon_p"] < 0.05
crit_a = eM >= 0.90 and eM > eW
crit_b = not worse("mid_recall") and not worse("high_recall")
LOG["decision"] = {"criterion_a_clinical_direction": {"M": eM, "W": eW, "passed": bool(crit_a)},
                   "criterion_b_no_significant_loss": {"mid_recall": g["mid_recall"], "high_recall": g["high_recall"], "passed": bool(crit_b)},
                   "adopt_M": bool(crit_a and crit_b)}
tick(f"DECISION: adopt M = {crit_a and crit_b}  (a={crit_a}, b={crit_b})")

# ---------------------------------------------------------------- 5. single external test (after the decision)
ext = pd.read_csv(ext_csv).rename(columns={"Systolic BP": "SystolicBP", "Diastolic": "DiastolicBP", "Body Temp": "BodyTemp", "Heart Rate": "HeartRate"})
ext = ext.dropna(subset=F + ["Risk Level"])
ext = ext[(ext.Age >= 10) & (ext.Age <= 60)].drop_duplicates(subset=F + ["Risk Level"])
keys = set(map(tuple, raw[F].to_numpy().tolist()))
ext = ext[[tuple(r) not in keys for r in ext[F].to_numpy().tolist()]]
Xe = ext[F].to_numpy(dtype=float); yb = (ext["Risk Level"].str.strip().str.lower() == "high").astype(int).to_numpy()
PE = {"M": final_M.predict_proba(Xe), "W": final_W.predict_proba(Xe)}


def ext_scores(P):
    d = (P.argmax(1) == 2).astype(int)
    tn = int(np.sum((d == 0) & (yb == 0))); fp = int(np.sum((d == 1) & (yb == 0)))
    return {"AUC": roc_auc_score(yb, P[:, 2]), "Accuracy": accuracy_score(yb, d), "High-risk recall": recall_score(yb, d),
            "Specificity": tn / (tn + fp), "F1 (high)": f1_score(yb, d)}


LOG["external_n"] = int(len(yb))
LOG["external"] = {k: ext_scores(P) for k, P in PE.items()}
idx = [np.random.default_rng(SEED).integers(0, len(yb), len(yb)) for _ in range(1)]
rb = np.random.default_rng(SEED); boots = [rb.integers(0, len(yb), len(yb)) for _ in range(2000)]
fns = {"AUC": lambda i, P: roc_auc_score(yb[i], P[i, 2]), "Accuracy": lambda i, P: accuracy_score(yb[i], P[i].argmax(1) == 2),
       "High-risk recall": lambda i, P: recall_score(yb[i], P[i].argmax(1) == 2), "F1 (high)": lambda i, P: f1_score(yb[i], P[i].argmax(1) == 2)}
sig = {}
for m, fn in fns.items():
    d = np.array([fn(i, PE["M"]) - fn(i, PE["W"]) for i in boots])
    allv = np.arange(len(yb))
    sig[m] = {"diff (M - W)": float(fn(allv, PE["M"]) - fn(allv, PE["W"])), "95% CI": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
              "p": float(min(1, 2 * min(np.mean(d <= 0), np.mean(d >= 0))))}
hi = yb == 1
dm, dw = PE["M"].argmax(1)[hi] == 2, PE["W"].argmax(1)[hi] == 2
b1, c1 = int(np.sum(dm & ~dw)), int(np.sum(~dm & dw))
sig["McNemar high-risk"] = {"only M": b1, "only W": c1, "p": float(binomtest(b1, b1 + c1).pvalue) if b1 + c1 else 1.0}
ps = {k: (v["p"]) for k, v in sig.items()}
order = sorted(ps, key=ps.get); run = 0.0
for i, k in enumerate(order):
    run = max(run, min(1.0, (len(order) - i) * ps[k])); sig[k]["holm"] = run
LOG["external_M_vs_W"] = sig
json.dump(LOG, open(os.path.join(out, "clinical_results.json"), "w"), indent=1, default=float)
print(json.dumps({k: LOG[k] for k in ["cv_means", "grouped_M_vs_W", "row_M_vs_W", "decision", "external", "external_M_vs_W", "stability_M"]}, indent=1, default=float))
print(json.dumps({"M": {k: LOG["explanations_M"][k] for k in ["pooled_share_positive_abnormal", "safety_rule_cards", "by_feature", "faithfulness"]},
                  "W": {k: LOG["explanations_W"][k] for k in ["pooled_share_positive_abnormal", "safety_rule_cards"]}}, indent=1, default=float))
tick("done")
