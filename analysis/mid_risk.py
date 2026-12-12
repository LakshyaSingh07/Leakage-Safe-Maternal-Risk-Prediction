"""Gap 3 - Improving detection of medium-risk cases (UCI data, duplicates removed).

Usage: python -I mid_risk.py <path/to/Maternal Health Risk Data Set.csv> <results_dir>

Same outer stratified 10-fold CV (random_state=11) and the same base models as analysis.py.
For each outer fold the three base models (CatBoost, XGBoost, random forest) produce out-of-fold
probabilities on the training part (inner 5-fold) and probabilities on the test part; the meta-level
variants below are then trained on these probabilities only (no information from the test fold).

  Stacking (logistic meta-learner)            - baseline from Chapter 8
  Stacking + class-weighted meta-learner      - class_weight='balanced'
  Stacking + tuned medium-risk threshold      - mid-risk probability multiplied by a factor chosen
                                                 on inner out-of-fold predictions (max macro F1)
  Ordinal stacking (low < mid < high)         - Frank & Hall: two binary logistic models
  Stacking with class-balanced base models    - balanced weights in CatBoost, XGBoost and random forest
"""
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
csv_path, out = sys.argv[1], sys.argv[2]
SEED = 11
FEATURES = ["Age", "SystolicBP", "DiastolicBP", "BS", "BodyTemp", "HeartRate"]
ORDER = ["low risk", "mid risk", "high risk"]          # ordinal order, encoded 0 / 1 / 2
df = pd.read_csv(csv_path).drop_duplicates().reset_index(drop=True)
X = df[FEATURES].to_numpy()
y = df["RiskLevel"].map({c: i for i, c in enumerate(ORDER)}).to_numpy()
LOW, MID, HIGH = 0, 1, 2


def base_models(balanced):
    cat = CatBoostClassifier(iterations=1111, learning_rate=0.02778, depth=10, loss_function="MultiClass", verbose=False,
                             random_state=SEED, thread_count=4, auto_class_weights="Balanced" if balanced else None)
    xgb = XGBClassifier(max_depth=10, random_state=SEED, n_jobs=4)
    rf = RandomForestClassifier(n_estimators=205, max_leaf_nodes=8, max_features="sqrt", max_depth=14, random_state=SEED,
                                n_jobs=4, class_weight="balanced" if balanced else None)
    return [("cat", cat, False), ("xgb", xgb, balanced), ("rf", rf, False)]  # flag: XGBoost needs sample weights


def fit(model, Xa, ya, use_weights):
    if use_weights:
        model.fit(Xa, ya, sample_weight=compute_sample_weight("balanced", ya))
    else:
        model.fit(Xa, ya)
    return model


def level1(X_tr, y_tr, X_te, balanced):
    """Out-of-fold base probabilities on the training part and full-fit probabilities on the test part."""
    inner = StratifiedKFold(5, shuffle=True, random_state=SEED)
    Z_tr = np.zeros((len(X_tr), 9)); Z_te = np.zeros((len(X_te), 9))
    for j, (name, _, w) in enumerate(base_models(balanced)):
        for itr, ival in inner.split(X_tr, y_tr):
            m = fit(dict((n, mm) for n, mm, _ in base_models(balanced))[name], X_tr[itr], y_tr[itr], w)
            Z_tr[ival, 3 * j:3 * j + 3] = m.predict_proba(X_tr[ival])
        m = fit(dict((n, mm) for n, mm, _ in base_models(balanced))[name], X_tr, y_tr, w)
        Z_te[:, 3 * j:3 * j + 3] = m.predict_proba(X_te)
    return Z_tr, Z_te


def meta(cw=None):
    return LogisticRegression(max_iter=5000, class_weight=cw)


def ordinal_fit_predict(Z_tr, y_tr, Z_te):
    p1 = meta().fit(Z_tr, (y_tr > LOW).astype(int)).predict_proba(Z_te)[:, 1]   # P(y > low)
    p2 = meta().fit(Z_tr, (y_tr > MID).astype(int)).predict_proba(Z_te)[:, 1]   # P(y > mid)
    p2 = np.minimum(p1, p2)
    P = np.column_stack([1 - p1, p1 - p2, p2]).clip(1e-6, None)
    return P / P.sum(1, keepdims=True)


def metrics(y_true, P):
    pred = P.argmax(1)
    rec = recall_score(y_true, pred, labels=[LOW, MID, HIGH], average=None, zero_division=0)
    return {"accuracy": accuracy_score(y_true, pred), "macro_f1": f1_score(y_true, pred, average="macro"),
            "macro_auc": roc_auc_score(y_true, P, multi_class="ovr"), "low_recall": rec[0], "mid_recall": rec[1], "high_recall": rec[2]}


rows, factors = [], []
outer = StratifiedKFold(10, shuffle=True, random_state=SEED)
for k, (tr, te) in enumerate(outer.split(X, y)):
    X_tr, X_te, y_tr, y_te = X[tr], X[te], y[tr], y[te]
    Z_tr, Z_te = level1(X_tr, y_tr, X_te, balanced=False)
    res = {}
    res["Stacking (logistic meta-learner)"] = meta().fit(Z_tr, y_tr).predict_proba(Z_te)
    res["Stacking + class-weighted meta-learner"] = meta("balanced").fit(Z_tr, y_tr).predict_proba(Z_te)
    # tuned mid-risk factor, chosen on inner out-of-fold meta predictions only
    oof = cross_val_predict(meta(), Z_tr, y_tr, cv=StratifiedKFold(5, shuffle=True, random_state=SEED), method="predict_proba")
    grid = np.round(np.arange(0.8, 3.01, 0.1), 2)
    scores = [f1_score(y_tr, (oof * np.array([1, g, 1])).argmax(1), average="macro") for g in grid]
    g = float(grid[int(np.argmax(scores))]); factors.append(g)
    P = meta().fit(Z_tr, y_tr).predict_proba(Z_te) * np.array([1, g, 1])
    res["Stacking + tuned medium-risk threshold"] = P / P.sum(1, keepdims=True)
    res["Ordinal stacking (low < mid < high)"] = ordinal_fit_predict(Z_tr, y_tr, Z_te)
    Zb_tr, Zb_te = level1(X_tr, y_tr, X_te, balanced=True)
    res["Stacking with class-balanced base models"] = meta().fit(Zb_tr, y_tr).predict_proba(Zb_te)
    for name, P in res.items():
        rows.append({"fold": k, "method": name, **metrics(y_te, P)})
    print(f"fold {k}: " + "  ".join(f"{n.split(' (')[0][:22]}={metrics(y_te, P)['mid_recall']:.2f}" for n, P in res.items()), flush=True)

cv = pd.DataFrame(rows)
cv.to_csv(os.path.join(out, "gap3_mid_risk_folds.csv"), index=False)
summ = cv.groupby("method", sort=False).agg(["mean", "std"])
summ.columns = [f"{a}_{b}" for a, b in summ.columns]
summ = summ.drop(columns=[c for c in summ.columns if c.startswith("fold")]).reset_index()
summ.to_csv(os.path.join(out, "gap3_mid_risk_summary.csv"), index=False)
json.dump({"mid_factor_per_fold": factors}, open(os.path.join(out, "gap3_mid_risk_log.json"), "w"), indent=1)
print(summ.round(3).to_string())
print("done")
