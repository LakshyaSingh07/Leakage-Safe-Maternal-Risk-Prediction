"""Model improvement experiments (internal, leakage-safe). External data is NOT used here.

Pre-declared selection rule (fixed before running):
  * choose the variant with the highest mean macro F1 over the 10 outer folds,
  * provided its mean high-risk recall is not lower than the current model's (0.81);
  * the chosen variant is then evaluated once on the external dataset (separate script).

Data: the 452 unique records of the UCI Maternal Health Risk dataset.
Outer CV: StratifiedKFold(10, shuffle=True, random_state=11) - the same folds as all earlier results.
Tuning is nested: hyperparameters are searched with 5-fold CV inside each outer training fold only.

Ideas tested
  1. Re-tuned base models for clean data (shallower / regularised CatBoost, XGBoost, random forest)
  2. Clinically engineered features (pulse pressure, mean arterial pressure, threshold flags, age groups)
  3. More diverse stack (+ logistic regression, SVM, extra-trees)
  4. Probability calibration of the meta-learner (sigmoid, inner CV)
  5. Removing records with identical vital signs but different labels from the training folds only
Usage: python -I improve_cv.py <UCI csv> <current-model folds csv> <out_dir>
"""
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.stats import loguniform, randint, uniform
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss, recall_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
csv, current_folds, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
SEED = 11
RAW = ["Age", "SystolicBP", "DiastolicBP", "BS", "BodyTemp", "HeartRate"]
ORDER = ["low risk", "mid risk", "high risk"]
N_ITER = 15

df = pd.read_csv(csv).drop_duplicates().reset_index(drop=True)
y = df["RiskLevel"].map({c: i for i, c in enumerate(ORDER)}).to_numpy()


def engineer(d):
    e = d[RAW].copy()
    e["PulsePressure"] = d.SystolicBP - d.DiastolicBP
    e["MAP"] = d.DiastolicBP + (d.SystolicBP - d.DiastolicBP) / 3
    e["Hypertension"] = ((d.SystolicBP >= 140) | (d.DiastolicBP >= 90)).astype(int)
    e["HighSugar"] = (d.BS >= 7.8).astype(int)
    e["Fever"] = (d.BodyTemp >= 100.4).astype(int)
    e["Tachycardia"] = (d.HeartRate > 100).astype(int)
    e["AgeUnder20"] = (d.Age < 20).astype(int)
    e["Age35plus"] = (d.Age >= 35).astype(int)
    return e


FEATURE_SETS = {"raw": df[RAW].to_numpy(dtype=float), "engineered": engineer(df).to_numpy(dtype=float)}
conflict = df.duplicated(subset=RAW, keep=False).to_numpy()   # same vitals, different label

SPACES = {
    "cat": (lambda: CatBoostClassifier(loss_function="MultiClass", verbose=False, random_state=SEED, thread_count=4),
            {"depth": randint(3, 7), "learning_rate": loguniform(0.02, 0.2), "iterations": randint(200, 700),
             "l2_leaf_reg": loguniform(1, 20)}),
    "xgb": (lambda: XGBClassifier(random_state=SEED, n_jobs=4, eval_metric="mlogloss"),
            {"max_depth": randint(2, 7), "learning_rate": loguniform(0.02, 0.3), "n_estimators": randint(100, 600),
             "min_child_weight": randint(1, 8), "subsample": uniform(0.6, 0.4), "colsample_bytree": uniform(0.6, 0.4),
             "reg_lambda": loguniform(0.5, 20)}),
    "rf": (lambda: RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=4),
           {"max_depth": randint(3, 15), "min_samples_leaf": randint(1, 10), "max_features": ["sqrt", "log2", None]}),
}
EXTRA = {  # untuned, diverse models for idea 3
    "lr": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
    "svm": lambda: make_pipeline(StandardScaler(), SVC(probability=True, random_state=SEED)),
    "et": lambda: ExtraTreesClassifier(n_estimators=400, min_samples_leaf=2, random_state=SEED, n_jobs=4),
}


def tune(name, X, yy):
    make, space = SPACES[name]
    rs = RandomizedSearchCV(make(), space, n_iter=N_ITER, scoring="f1_macro", random_state=SEED,
                            cv=StratifiedKFold(5, shuffle=True, random_state=SEED), n_jobs=1)
    rs.fit(X, yy)
    params = rs.best_params_
    return (lambda p=params, m=make: m().set_params(**p)), params


def level1(makers, X_tr, y_tr, X_te):
    inner = StratifiedKFold(5, shuffle=True, random_state=SEED)
    Z_tr, Z_te = np.zeros((len(X_tr), 3 * len(makers))), np.zeros((len(X_te), 3 * len(makers)))
    for j, make in enumerate(makers):
        for a, b in inner.split(X_tr, y_tr):
            Z_tr[b, 3 * j:3 * j + 3] = make().fit(X_tr[a], y_tr[a]).predict_proba(X_tr[b])
        Z_te[:, 3 * j:3 * j + 3] = make().fit(X_tr, y_tr).predict_proba(X_te)
    return Z_tr, Z_te


def scores(y_true, P):
    pred = P.argmax(1)
    rec = recall_score(y_true, pred, labels=[0, 1, 2], average=None, zero_division=0)
    return {"accuracy": accuracy_score(y_true, pred), "macro_f1": f1_score(y_true, pred, average="macro"),
            "macro_auc": roc_auc_score(y_true, P, multi_class="ovr"), "log_loss": log_loss(y_true, P, labels=[0, 1, 2]),
            "low_recall": rec[0], "mid_recall": rec[1], "high_recall": rec[2]}


def meta_w():
    return LogisticRegression(max_iter=5000, class_weight="balanced")


rows, tuned_log = [], []
t0 = time.time()
for k, (tr, te) in enumerate(StratifiedKFold(10, shuffle=True, random_state=SEED).split(FEATURE_SETS["raw"], y)):
    for fs, X in FEATURE_SETS.items():
        X_tr, X_te, y_tr, y_te = X[tr], X[te], y[tr], y[te]
        makers, params = {}, {}
        for name in SPACES:                                         # idea 1: nested tuning
            makers[name], params[name] = tune(name, X_tr, y_tr)
        tuned_log.append({"fold": k, "features": fs, **{n: json.dumps(p, default=float) for n, p in params.items()}})
        base3 = [makers["cat"], makers["xgb"], makers["rf"]]
        Z3_tr, Z3_te = level1(base3, X_tr, y_tr, X_te)
        Zx_tr, Zx_te = level1(list(EXTRA.values()), X_tr, y_tr, X_te)
        Z6_tr, Z6_te = np.hstack([Z3_tr, Zx_tr]), np.hstack([Z3_te, Zx_te])
        res = {
            f"Tuned XGBoost alone [{fs}]": makers["xgb"]().fit(X_tr, y_tr).predict_proba(X_te),
            f"Tuned stack (3 models), class-weighted [{fs}]": meta_w().fit(Z3_tr, y_tr).predict_proba(Z3_te),
            f"Tuned stack (6 models), class-weighted [{fs}]": meta_w().fit(Z6_tr, y_tr).predict_proba(Z6_te),
            f"Tuned stack (6 models), class-weighted + calibrated [{fs}]":
                CalibratedClassifierCV(meta_w(), method="sigmoid", cv=StratifiedKFold(5, shuffle=True, random_state=SEED)).fit(Z6_tr, y_tr).predict_proba(Z6_te),
        }
        if fs == "engineered":                                      # idea 5: drop conflicting records from training only
            keep = ~conflict[tr]
            Zc_tr, Zc_te = level1(base3 + list(EXTRA.values()), X_tr[keep], y_tr[keep], X_te)
            res[f"Tuned stack (6 models), class-weighted, conflicts removed [{fs}]"] = meta_w().fit(Zc_tr, y_tr[keep]).predict_proba(Zc_te)
        for name, P in res.items():
            rows.append({"fold": k, "method": name, **scores(y_te, P)})
    print(f"fold {k + 1}/10 done ({(time.time() - t0) / 60:.1f} min)", flush=True)

cv = pd.DataFrame(rows)
cur = pd.read_csv(current_folds)
cur = cur[cur.method == "Stacking + class-weighted meta-learner"].assign(method="CURRENT: class-weighted stack, authors' settings [raw]")
cv = pd.concat([cur[cv.columns.intersection(cur.columns)], cv], ignore_index=True)
cv.to_csv(os.path.join(out, "improvement_folds.csv"), index=False)
pd.DataFrame(tuned_log).to_csv(os.path.join(out, "tuned_params_per_fold.csv"), index=False)
summ = cv.groupby("method", sort=False).agg(["mean", "std"])
summ.columns = [f"{a}_{b}" for a, b in summ.columns]
summ = summ.drop(columns=[c for c in summ.columns if c.startswith("fold")]).reset_index()
summ.to_csv(os.path.join(out, "improvement_summary.csv"), index=False)
pd.set_option("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 70)
print(summ[["method", "accuracy_mean", "macro_f1_mean", "macro_auc_mean", "log_loss_mean", "mid_recall_mean", "high_recall_mean"]].round(3).to_string(index=False))
print("done")
