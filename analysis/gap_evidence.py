"""Measured evidence for Gap 2 (explanations) and Gap 3 (medium-risk detection).

Usage: python -I gap_evidence.py <UCI csv> <final model.joblib> <out_dir>

Same data (452 unique UCI records) and the same outer stratified 10-fold CV (random_state=11) as all earlier results.
For every outer fold the three base models (authors' settings) are fitted, out-of-fold probabilities (inner 5-fold)
train the logistic meta-learners, and per-record test predictions are kept for
  A. authors' weighted ensemble (weights = training accuracy)
  S. true stacking (plain logistic meta-learner)
  W. class-weighted stacking (proposed, class_weight='balanced')

Gap 3: paired tests on the pooled out-of-fold predictions (exact McNemar on true medium-risk and true high-risk
records, paired bootstrap of recall / macro F1) and Wilcoxon over the 10 folds; label-overlap ceiling of the data.
Gap 2: exact SHAP values (6 features -> all 64 coalitions, 50 background records) toward HIGH risk
  - stability: the same 452 records explained by each of the 10 fold models (top-3 agreement, rank correlation)
  - clinical consistency of the final model's explanations (direction for abnormal values, value-SHAP correlation)
  - safety-rule trigger rate
  - faithfulness: masking the top-k SHAP features changes P(high) more than masking k random features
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
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
csv, model_path, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
SEED = 11
F = ["Age", "SystolicBP", "DiastolicBP", "BS", "BodyTemp", "HeartRate"]
ORDER = ["low risk", "mid risk", "high risk"]
df = pd.read_csv(csv).drop_duplicates().reset_index(drop=True)
X = df[F].to_numpy(dtype=float)
y = df["RiskLevel"].map({c: i for i, c in enumerate(ORDER)}).to_numpy()
n = len(y)


def base():
    return [CatBoostClassifier(iterations=1111, learning_rate=0.02778, depth=10, loss_function="MultiClass",
                               verbose=False, random_state=SEED, thread_count=4),
            XGBClassifier(max_depth=10, random_state=SEED, n_jobs=4),
            RandomForestClassifier(n_estimators=205, max_leaf_nodes=8, max_features="sqrt", max_depth=14,
                                   random_state=SEED, n_jobs=4)]


class FoldStack:
    """Fitted base models + meta-learner; predict_proba works like sklearn's StackingClassifier."""

    def __init__(self, models, meta):
        self.models, self.meta = models, meta

    def predict_proba(self, Xq):
        return self.meta.predict_proba(np.hstack([m.predict_proba(Xq) for m in self.models]))


# ============ 1. outer 10-fold CV, per-record predictions ============
P = {k: np.zeros((n, 3)) for k in "ASW"}
fold_of = np.zeros(n, int)
fold_models = []
t0 = time.time()
for k, (tr, te) in enumerate(StratifiedKFold(10, shuffle=True, random_state=SEED).split(X, y)):
    fold_of[te] = k
    Z_tr = np.zeros((len(tr), 9))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X[tr], y[tr]):
        for j, m in enumerate(base()):
            Z_tr[b, 3 * j:3 * j + 3] = m.fit(X[tr][a], y[tr][a]).predict_proba(X[tr][b])
    full = [m.fit(X[tr], y[tr]) for m in base()]
    Z_te = np.hstack([m.predict_proba(X[te]) for m in full])
    w = np.array([accuracy_score(y[tr], np.ravel(m.predict(X[tr]))) for m in full])
    w = w / w.sum()
    P["A"][te] = sum(wi * Z_te[:, 3 * j:3 * j + 3] for j, wi in enumerate(w))
    P["S"][te] = LogisticRegression(max_iter=5000).fit(Z_tr, y[tr]).predict_proba(Z_te)
    meta_w = LogisticRegression(max_iter=5000, class_weight="balanced").fit(Z_tr, y[tr])
    P["W"][te] = meta_w.predict_proba(Z_te)
    fold_models.append(FoldStack(full, meta_w))
    print(f"CV fold {k + 1}/10 ({(time.time() - t0) / 60:.1f} min)", flush=True)

pred = {k: v.argmax(1) for k, v in P.items()}
pd.DataFrame({"fold": fold_of, "y": y, **{f"pred_{k}": v for k, v in pred.items()}}).to_csv(os.path.join(out, "oof_predictions.csv"), index=False)


def fold_metric(k, fn):
    return np.array([fn(y[fold_of == f], pred[k][fold_of == f]) for f in range(10)])


mid_rec = lambda yt, yp: recall_score(yt, yp, labels=[1], average=None, zero_division=0)[0]
high_rec = lambda yt, yp: recall_score(yt, yp, labels=[2], average=None, zero_division=0)[0]
mf1 = lambda yt, yp: f1_score(yt, yp, average="macro")
METRICS = {"mid_recall": mid_rec, "high_recall": high_rec, "macro_f1": mf1, "accuracy": accuracy_score}

gap3 = {"fold_means": {k: {m: float(fold_metric(k, fn).mean()) for m, fn in METRICS.items()} for k in "ASW"}}
rng = np.random.default_rng(SEED)
boot = [rng.integers(0, n, n) for _ in range(2000)]
names = {"A": "authors' ensemble (clean data)", "S": "true stacking", "W": "class-weighted stacking"}
for other in ["S", "A"]:
    res = {}
    for m, fn in METRICS.items():
        a, b = fold_metric("W", fn), fold_metric(other, fn)
        d = np.array([fn(y[i], pred["W"][i]) - fn(y[i], pred[other][i]) for i in boot])
        res[m] = {"W": float(fn(y, pred["W"])), other: float(fn(y, pred[other])),
                  "pooled diff": float(fn(y, pred["W"]) - fn(y, pred[other])),
                  "bootstrap 95% CI": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                  "bootstrap p": float(min(1, 2 * min(np.mean(d <= 0), np.mean(d >= 0)))),
                  "wilcoxon p (10 folds)": float(wilcoxon(a, b).pvalue) if not np.allclose(a, b) else 1.0,
                  "folds W better / equal / worse": [int(np.sum(a > b + 1e-12)), int(np.sum(np.isclose(a, b))), int(np.sum(a < b - 1e-12))]}
    for cls, lab in [(1, "mid"), (2, "high")]:
        idx = y == cls
        cw, co = pred["W"][idx] == cls, pred[other][idx] == cls
        b1, c1 = int(np.sum(cw & ~co)), int(np.sum(~cw & co))
        res[f"McNemar on true {lab}-risk records"] = {"n": int(idx.sum()), "only W detects": b1, f"only {other} detects": c1,
                                                      "exact p": float(binomtest(b1, b1 + c1).pvalue) if b1 + c1 else 1.0}
    gap3[f"W vs {other} ({names[other]})"] = res

# where do true medium-risk records go?
gap3["true mid-risk predicted as [low, mid, high]"] = {names[k]: np.bincount(pred[k][y == 1], minlength=3).tolist() for k in "ASW"}
# label-overlap ceiling: records with identical vital signs but different labels
g = df.groupby(F)["RiskLevel"]
conf = df[g.transform("nunique") > 1]
best_possible = int(df.groupby(F)["RiskLevel"].agg(lambda s: s.value_counts().iloc[0]).sum())
gap3["label overlap"] = {"records in conflicting groups": int(len(conf)), "conflicting vital-sign groups": int(conf.groupby(F).ngroups),
                         "of which mid-risk": int((conf.RiskLevel == "mid risk").sum()),
                         "accuracy ceiling of any model": best_possible / n,
                         "mid-risk records": int((y == 1).sum())}
json.dump(gap3, open(os.path.join(out, "gap3_significance.json"), "w"), indent=1)
print(json.dumps(gap3, indent=1), flush=True)

# ============ 2. Gap 2: SHAP evidence ============
background = shap.sample(pd.DataFrame(X, columns=F), 50, random_state=SEED).to_numpy()


def shap_high(model, Xq):
    ex = shap.explainers.Exact(lambda d: model.predict_proba(np.asarray(d))[:, 2], shap.maskers.Independent(background, max_samples=50))
    return ex(Xq).values                                     # (records, 6) contributions toward P(high)


# 2a. stability across the 10 fold models (same 452 records explained by each)
S_folds = []
for k, m in enumerate(fold_models):
    S_folds.append(shap_high(m, X))
    print(f"SHAP fold model {k + 1}/10 ({(time.time() - t0) / 60:.1f} min)", flush=True)
S_folds = np.array(S_folds)                                  # (10, n, 6)
np.save(os.path.join(out, "shap_fold_models.npy"), S_folds)
glob_imp = np.abs(S_folds).mean(1)                           # (10, 6)
ranks = np.argsort(np.argsort(-glob_imp, 1), 1)
taus = [kendalltau(ranks[i], ranks[j])[0] for i in range(10) for j in range(i + 1, 10)]
top1 = [F[i] for i in glob_imp.argmax(1)]
top3 = [set(np.argsort(-S_folds[k, r] ** 2)[:3]) for k in range(10) for r in range(n)]
top3 = np.array(top3, dtype=object).reshape(10, n)
jacc = np.array([[len(top3[i, r] & top3[j, r]) / len(top3[i, r] | top3[j, r]) for i in range(10) for j in range(i + 1, 10)] for r in range(n)])
same_top1 = np.array([len({int(np.argmax(np.abs(S_folds[k, r]))) for k in range(10)}) == 1 for r in range(n)])
sign_agree = np.mean(np.sign(S_folds[:, :, :]) == np.sign(np.median(S_folds, 0))[None], 0)   # (n, 6)
big = np.abs(np.median(S_folds, 0)) >= 0.02                   # contributions of at least 2 percentage points
gap2 = {"stability (10 fold models, 452 records)": {
    "global importance per fold (mean |SHAP|)": pd.DataFrame(glob_imp, columns=F).round(4).to_dict("records"),
    "most important feature in each fold": top1,
    "global ranking Kendall tau, mean over 45 fold pairs": float(np.mean(taus)), "min tau": float(np.min(taus)),
    "per-record top-3 Jaccard, mean": float(jacc.mean()),
    "records whose top feature is the same in all 10 models": float(same_top1.mean()),
    "direction agreement for contributions >= 0.02": float(sign_agree[big].mean())}}

# 2b-2d use the final (saved) model, as in the explanation cards
final = joblib.load(model_path)
S = shap_high(final, X)
np.save(os.path.join(out, "shap_final_model.npy"), S)
p_high = final.predict_proba(X)[:, 2]
base_val = float(np.mean(final.predict_proba(background)[:, 2]))
gap2["additivity check: max |base + sum(SHAP) - P(high)|"] = float(np.max(np.abs(base_val + S.sum(1) - p_high)))

ABN = {"SystolicBP": X[:, 1] >= 140, "DiastolicBP": X[:, 2] >= 90, "BS": X[:, 3] >= 7.8, "BodyTemp": X[:, 4] >= 100.4,
       "HeartRate": X[:, 5] > 100, "Age": (X[:, 0] < 20) | (X[:, 0] >= 35)}
cons = {}
for j, f in enumerate(F):
    ab = ABN[f]
    rho, p = spearmanr(X[:, j], S[:, j])
    cons[f] = {"abnormal records": int(ab.sum()),
               "abnormal -> SHAP pushes toward high (share)": float(np.mean(S[ab, j] > 0)) if ab.any() else None,
               "normal -> mean SHAP": float(S[~ab, j].mean()), "abnormal -> mean SHAP": float(S[ab, j].mean()) if ab.any() else None,
               "Spearman(value, SHAP)": float(rho), "p": float(p)}
gap2["clinical consistency (final model)"] = cons

top3_final = np.argsort(-np.abs(S), 1)[:, :3]
trig = np.array([any(ABN[F[j]][r] and S[r, j] <= 0 for j in top3_final[r]) for r in range(n)])
trig_items = sum(int(ABN[F[j]][r] and S[r, j] <= 0) for r in range(n) for j in top3_final[r])
by_feat = {f: int(sum(ABN[f][r] and S[r, F.index(f)] <= 0 and F.index(f) in top3_final[r] for r in range(n))) for f in F}
gap2["safety rule"] = {"cards where the rule fires": float(trig.mean()), "cards": n, "lines changed": trig_items,
                       "lines in total": 3 * n, "by feature": by_feat}


def masked_means(sets):
    """Mean P(high) over the background records after masking, for each (record, feature set); one batched prediction."""
    B = len(background)
    Xm = np.repeat(X[[r for r, _ in sets]], B, 0)
    for i, (_, fs) in enumerate(sets):
        Xm[i * B:(i + 1) * B][:, fs] = background[:, fs]
    return final.predict_proba(Xm)[:, 2].reshape(len(sets), B).mean(1)


faith = {}
rng = np.random.default_rng(SEED)
for kk in [1, 2, 3]:
    sets = []                                    # per record: the top-k SHAP features, then five random draws (same order as before)
    for r in range(n):
        sets.append((r, list(np.argsort(-np.abs(S[r]))[:kk])))
        sets += [(r, list(rng.choice(6, kk, replace=False))) for _ in range(5)]
    m = masked_means(sets).reshape(n, 6)
    d_top = np.abs(p_high - m[:, 0])
    d_rand = np.abs(p_high[:, None] - m[:, 1:]).mean(1)
    faith[f"mask top-{kk}"] = {"mean |change in P(high)| top-SHAP": float(d_top.mean()), "random features": float(d_rand.mean()),
                               "records where top > random": float(np.mean(d_top > d_rand)), "wilcoxon p": float(wilcoxon(d_top, d_rand).pvalue)}
gap2["faithfulness (masking test)"] = faith
json.dump(gap2, open(os.path.join(out, "gap2_explanation_checks.json"), "w"), indent=1)
print(json.dumps(gap2, indent=1))
print(f"done ({(time.time() - t0) / 60:.1f} min)")
