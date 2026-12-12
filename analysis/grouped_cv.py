"""Robustness check: profile-grouped cross-validation (records with identical vital signs never cross folds).

Setting "unique": the 452 unique UCI records, StratifiedGroupKFold(10, shuffle, random_state=11), grouped by the six
                  vital signs; the stacking meta-learners use grouped inner 5-fold CV as well.
Setting "garg":   protocol of Garg et al. (2026): all 1,014 rows, StratifiedGroupKFold(5) with shuffle seeds 7, 21, 42
                  (15 folds), grouped by the six vital signs; includes their XGBoost configuration.
Models: their XGBoost (garg only), the authors' weighted ensemble (A), true stacking (S), class-weighted stacking (W).
Usage: python -I grouped_cv.py <UCI csv> <unique|garg> <out_dir>
"""
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.stats import binomtest, wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
csv, setting, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
SEED = 11
F = ["Age", "SystolicBP", "DiastolicBP", "BS", "BodyTemp", "HeartRate"]
ORDER = ["low risk", "mid risk", "high risk"]
df = pd.read_csv(csv)
if setting == "unique":
    df = df.drop_duplicates().reset_index(drop=True)
X = df[F].to_numpy(dtype=float)
y = df["RiskLevel"].map({c: i for i, c in enumerate(ORDER)}).to_numpy()
groups = pd.factorize(pd.Series([tuple(r) for r in X]))[0]
n = len(y)


def base():
    return [CatBoostClassifier(iterations=1111, learning_rate=0.02778, depth=10, loss_function="MultiClass",
                               verbose=False, random_state=SEED, thread_count=4),
            XGBClassifier(max_depth=10, random_state=SEED, n_jobs=4),
            RandomForestClassifier(n_estimators=205, max_leaf_nodes=8, max_features="sqrt", max_depth=14,
                                   random_state=SEED, n_jobs=4)]


def garg_xgb():  # configuration reported in Garg et al., Table 3
    return XGBClassifier(n_estimators=120, max_depth=4, learning_rate=0.06, subsample=0.9, colsample_bytree=0.9,
                         random_state=SEED, n_jobs=4)


def scores(yt, P):
    pred = P.argmax(1)
    rec = recall_score(yt, pred, labels=[0, 1, 2], average=None, zero_division=0)
    return {"accuracy": accuracy_score(yt, pred), "macro_f1": f1_score(yt, pred, average="macro"),
            "macro_auc": roc_auc_score(yt, P, multi_class="ovr"), "low_recall": rec[0], "mid_recall": rec[1], "high_recall": rec[2]}


splits = []
if setting == "unique":
    splits = [(0, tr, te) for tr, te in StratifiedGroupKFold(10, shuffle=True, random_state=SEED).split(X, y, groups)]
else:
    for s in (7, 21, 42):
        splits += [(s, tr, te) for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=s).split(X, y, groups)]

rows, oof = [], {k: {} for k in ["XGB_garg", "A", "S", "W"]}
t0 = time.time()
for k, (seed, tr, te) in enumerate(splits):
    assert not set(groups[tr]) & set(groups[te])
    Z_tr = np.zeros((len(tr), 9))
    inner = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
    for a, b in inner.split(X[tr], y[tr], groups[tr]):
        for j, m in enumerate(base()):
            Z_tr[b, 3 * j:3 * j + 3] = m.fit(X[tr][a], y[tr][a]).predict_proba(X[tr][b])
    full = [m.fit(X[tr], y[tr]) for m in base()]
    Z_te = np.hstack([m.predict_proba(X[te]) for m in full])
    w = np.array([accuracy_score(y[tr], np.ravel(m.predict(X[tr]))) for m in full]); w = w / w.sum()
    P = {"A": sum(wi * Z_te[:, 3 * j:3 * j + 3] for j, wi in enumerate(w)),
         "S": LogisticRegression(max_iter=5000).fit(Z_tr, y[tr]).predict_proba(Z_te),
         "W": LogisticRegression(max_iter=5000, class_weight="balanced").fit(Z_tr, y[tr]).predict_proba(Z_te)}
    if setting == "garg":
        P["XGB_garg"] = garg_xgb().fit(X[tr], y[tr]).predict_proba(X[te])
    for name, p in P.items():
        rows.append({"repeat_seed": seed, "fold": k, "method": name, **scores(y[te], p)})
        oof[name].setdefault(seed, np.zeros(n, int))[te] = p.argmax(1)
    print(f"{setting} fold {k + 1}/{len(splits)} ({(time.time() - t0) / 60:.1f} min)", flush=True)

cv = pd.DataFrame(rows)
cv.to_csv(os.path.join(out, f"grouped_{setting}_folds.csv"), index=False)
summ = cv.groupby("method")[["accuracy", "macro_f1", "macro_auc", "low_recall", "mid_recall", "high_recall"]].agg(["mean", "std"])
summ.columns = [f"{a}_{b}" for a, b in summ.columns]
summ.reset_index().to_csv(os.path.join(out, f"grouped_{setting}_summary.csv"), index=False)

# paired tests of W against each comparator (per-fold Wilcoxon; pooled McNemar per repeat, summed over repeats)
res = {"n_records": n, "n_folds": len(splits), "summary": summ.round(4).reset_index().to_dict("records"), "tests": {}}
for other in [m for m in ["S", "A", "XGB_garg"] if m in cv.method.unique()]:
    t = {}
    for m in ["accuracy", "macro_f1", "mid_recall", "high_recall", "macro_auc"]:
        a = cv[cv.method == "W"].sort_values("fold")[m].to_numpy()
        b = cv[cv.method == other].sort_values("fold")[m].to_numpy()
        t[m] = {"W": float(a.mean()), other: float(b.mean()), "diff": float(a.mean() - b.mean()),
                "wilcoxon_p": float(wilcoxon(a, b).pvalue) if not np.allclose(a, b) else 1.0,
                "folds W better/equal/worse": [int(np.sum(a > b + 1e-12)), int(np.sum(np.isclose(a, b))), int(np.sum(a < b - 1e-12))]}
    for cls, lab in [(1, "mid"), (2, "high")]:
        seed = 42 if setting == "garg" else 0      # one complete out-of-fold prediction per record (no repeats pooled)
        idx = y == cls
        cw, co = oof["W"][seed][idx] == cls, oof[other][seed][idx] == cls
        b1, c1 = int(np.sum(cw & ~co)), int(np.sum(~cw & co))
        t[f"McNemar {lab}"] = {"only W": b1, f"only {other}": c1, "exact_p": float(binomtest(b1, b1 + c1).pvalue) if b1 + c1 else 1.0}
    res["tests"][f"W vs {other}"] = t
json.dump(res, open(os.path.join(out, f"grouped_{setting}_tests.json"), "w"), indent=1)
print(summ[["accuracy_mean", "macro_f1_mean", "macro_auc_mean", "mid_recall_mean", "high_recall_mean"]].round(3).to_string())
print(json.dumps(res["tests"], indent=1))
print("done")
