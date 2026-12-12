"""Reproduction and critical evaluation of Malde et al. (Future Internet 2025, 17, 190).

Usage: python -I analysis.py <path/to/Maternal Health Risk Data Set.csv (UCI original)> <results_dir>

Part A  Tables 2-4 of the paper: random and stratified 80/20 splits (StratifiedShuffleSplit, random_state=11,
        exactly as the authors' notebook), all eight models, per-class precision / recall / F1.
        CatBoost, XGBoost, Random Forest and the ensemble use the settings in the authors' code;
        the other models (code not released) use scikit-learn defaults.
Part B  The authors' 10-fold stratified CV (StratifiedKFold, random_state=11) for the ensemble and its three
        base models, with ANOVA + Tukey post hoc test as in the paper.
Part C  Leakage: how many test records also appear (identically) in the training data.
Parts A-B are repeated on the de-duplicated dataset.
Part D  Proposed improvements (start): out-of-fold weights, true stacking, AUC / high-risk recall, SHAP.
"""
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.stats import f_oneway
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit, cross_val_predict, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
csv_path, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)

FEATURES = ["Age", "SystolicBP", "DiastolicBP", "BS", "BodyTemp", "HeartRate"]
CLASSES = ["high risk", "low risk", "mid risk"]  # alphabetical, same order as the authors' probability columns
SEED = 11  # random_state used throughout the authors' notebooks

raw = pd.read_csv(csv_path)
dedup = raw.drop_duplicates().reset_index(drop=True)
DATA = {"original (1,014 rows)": raw, "de-duplicated (452 rows)": dedup}
log = {"rows": {k: len(v) for k, v in DATA.items()}, "duplicates_removed": int(len(raw) - len(dedup))}


class LabelEncoded(BaseEstimator, ClassifierMixin):
    """Wrap XGBoost so it accepts string labels, as the authors do with LabelEncoder."""

    def __init__(self, model=None):
        self.model = model

    def fit(self, X, y):
        self.le = LabelEncoder()
        self.model = clone(self.model)
        self.model.fit(X, self.le.fit_transform(y))
        self.classes_ = self.le.classes_
        return self

    def predict(self, X):
        return self.le.inverse_transform(self.model.predict(X))

    def predict_proba(self, X):
        return self.model.predict_proba(X)


# Settings from the authors' code (HealthRisks_Ensemble.ipynb) for the three ensemble members.
def catboost():
    return CatBoostClassifier(iterations=1111, learning_rate=0.02778, depth=10, loss_function="MultiClass",
                              verbose=False, random_state=SEED, thread_count=4)


def xgboost():
    return LabelEncoded(XGBClassifier(max_depth=10, random_state=SEED, n_jobs=4))


def random_forest():
    return RandomForestClassifier(n_estimators=205, max_leaf_nodes=8, max_features="sqrt", max_depth=14,
                                  random_state=SEED, n_jobs=4)


MODELS = {  # models without released code use scikit-learn defaults
    "Logistic regression": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    "Gaussian naive Bayes": lambda: GaussianNB(),
    "SVM": lambda: SVC(probability=True, random_state=SEED),
    "Gradient boosting": lambda: GradientBoostingClassifier(random_state=SEED),
    "Decision tree": lambda: DecisionTreeClassifier(random_state=SEED),
    "Random forest (paper text: 179 trees, log2)": lambda: RandomForestClassifier(n_estimators=179, max_features="log2", random_state=SEED, n_jobs=4),
    "Random forest (authors' ensemble code)": random_forest,
    "XGBoost": xgboost,
    "CatBoost": catboost,
}


def weighted_ensemble(members, X_tr, y_tr, X_te, weights_from="train"):
    """The authors' weighted-average ensemble: probabilities weighted by each model's accuracy.
    weights_from='train' reproduces their code (training accuracy); 'oof' uses out-of-fold accuracy."""
    probs, scores = [], []
    for make in members:
        m = make().fit(X_tr, y_tr)
        probs.append(m.predict_proba(X_te))
        if weights_from == "train":
            scores.append(accuracy_score(y_tr, m.predict(X_tr)))
        else:
            oof = cross_val_predict(make(), X_tr, y_tr, cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
            scores.append(accuracy_score(y_tr, oof))
    w = np.array(scores) / np.sum(scores)
    p = sum(wi * pi for wi, pi in zip(w, probs))
    return np.array(CLASSES)[p.argmax(1)], p, dict(zip(["CatBoost", "XGBoost", "Random forest"], w.round(4)))


def class_report(y_true, y_pred, proba=None):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=CLASSES, zero_division=0)
    d = {"accuracy": accuracy_score(y_true, y_pred), "macro_f1": f1_score(y_true, y_pred, average="macro")}
    for i, c in enumerate(CLASSES):
        d[f"{c}_precision"], d[f"{c}_recall"], d[f"{c}_f1"] = p[i], r[i], f[i]
    if proba is not None:
        d["macro_auc"] = roc_auc_score(y_true, proba, multi_class="ovr", labels=CLASSES)
    return d


def overlap(X_tr, X_te):
    """Share of test rows whose six features exactly match a training row."""
    keys = set(map(tuple, X_tr.to_numpy()))
    return float(np.mean([tuple(r) in keys for r in X_te.to_numpy()]))


ENSEMBLE = [catboost, xgboost, random_forest]

# ---------------- Part A: Tables 2-4 (single 80/20 split) ----------------
rows_a = []
for dname, df in DATA.items():
    X, y = df[FEATURES], df["RiskLevel"]
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    tr, te = next(sss.split(X, y))
    splits = {"stratified": (X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]),
              "random": train_test_split(X, y, test_size=0.2, random_state=SEED)}
    for sname, (X_tr, X_te, y_tr, y_te) in splits.items():
        ov = overlap(X_tr, X_te)
        for mname, make in MODELS.items():
            t = time.time()
            m = make().fit(X_tr, y_tr)
            rows_a.append({"data": dname, "split": sname, "model": mname, "test_rows_seen_in_train": ov,
                           **class_report(y_te, m.predict(X_te), m.predict_proba(X_te))})
            print(f"[A] {dname:26s} {sname:10s} {mname:44s} acc {rows_a[-1]['accuracy']:.3f}  ({time.time()-t:.0f}s)", flush=True)
        pred, proba, w = weighted_ensemble(ENSEMBLE, X_tr, y_tr, X_te)
        rows_a.append({"data": dname, "split": sname, "model": "Weighted ensemble (authors)", "test_rows_seen_in_train": ov,
                       **class_report(y_te, pred, proba), "weights": json.dumps(w)})
        print(f"[A] {dname:26s} {sname:10s} {'Weighted ensemble (authors)':44s} acc {rows_a[-1]['accuracy']:.3f}", flush=True)
pd.DataFrame(rows_a).to_csv(os.path.join(out, "partA_single_split.csv"), index=False)

# ---------------- Part B + C + D: 10-fold stratified CV ----------------
rows_b, folds = [], []
for dname, df in DATA.items():
    X, y = df[FEATURES], df["RiskLevel"]
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)
    for k, (tr, te) in enumerate(skf.split(X, y)):
        X_tr, X_te, y_tr, y_te = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
        ov = overlap(X_tr, X_te)
        res = {}
        for mname, make in [("CatBoost", catboost), ("XGBoost", xgboost), ("Random forest", random_forest)]:
            m = make().fit(X_tr, y_tr)
            res[mname] = (m.predict(X_te), m.predict_proba(X_te), accuracy_score(y_tr, m.predict(X_tr)))
        # authors' ensemble = weights from training accuracy (recomputed from the fitted members above)
        tr_scores = np.array([res[n][2] for n in ["CatBoost", "XGBoost", "Random forest"]])
        w = tr_scores / tr_scores.sum()
        p = sum(wi * res[n][1] for wi, n in zip(w, ["CatBoost", "XGBoost", "Random forest"]))
        res["Weighted ensemble (authors)"] = (np.array(CLASSES)[p.argmax(1)], p, None)
        if dname.startswith("de-dup"):  # proposed variants (Part D), evaluated on clean data only
            pred_oof, p_oof, _ = weighted_ensemble(ENSEMBLE, X_tr, y_tr, X_te, weights_from="oof")
            res["Weighted ensemble (out-of-fold weights)"] = (pred_oof, p_oof, None)
            stack = StackingClassifier(
                estimators=[("cat", catboost()), ("xgb", XGBClassifier(max_depth=10, random_state=SEED, n_jobs=4)),
                            ("rf", random_forest())],
                final_estimator=LogisticRegression(max_iter=2000), cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                stack_method="predict_proba")
            stack.fit(X_tr, y_tr)
            res["True stacking (logistic meta-learner)"] = (stack.predict(X_te), stack.predict_proba(X_te), None)
        for mname, (pred, proba, tr_acc) in res.items():
            rows_b.append({"data": dname, "fold": k, "model": mname, "test_rows_seen_in_train": ov,
                           "train_accuracy": tr_acc, **class_report(y_te, pred, proba)})
        folds.append({"data": dname, "fold": k, "test_rows_seen_in_train": ov, "weights_train_acc": w.round(4).tolist()})
        print(f"[B] {dname:26s} fold {k}: ensemble acc {accuracy_score(y_te, res['Weighted ensemble (authors)'][0]):.3f}  overlap {ov:.0%}", flush=True)

cv = pd.DataFrame(rows_b)
cv.to_csv(os.path.join(out, "partB_cv_folds.csv"), index=False)
summary = cv.groupby(["data", "model"]).agg(
    accuracy_mean=("accuracy", "mean"), accuracy_sd=("accuracy", "std"), macro_f1=("macro_f1", "mean"),
    macro_auc=("macro_auc", "mean"), high_recall=("high risk_recall", "mean"), mid_recall=("mid risk_recall", "mean"),
    train_accuracy=("train_accuracy", "mean"), test_rows_seen_in_train=("test_rows_seen_in_train", "mean")).reset_index()
summary.to_csv(os.path.join(out, "partB_cv_summary.csv"), index=False)
print(summary.to_string())

# ANOVA + Tukey as in the paper (the four models compared in the paper's Figure 4)
stats = {}
for dname in DATA:
    d = cv[(cv.data == dname) & cv.model.isin(["CatBoost", "XGBoost", "Random forest", "Weighted ensemble (authors)"])]
    groups = [g.accuracy.to_numpy() for _, g in d.groupby("model")]
    stats[dname] = {"anova_p": float(f_oneway(*groups).pvalue),
                    "tukey": str(pairwise_tukeyhsd(d.accuracy, d.model, alpha=0.05).summary())}
log["anova_tukey"] = stats
log["folds"] = folds

# ---------------- Part D: SHAP for XGBoost on de-duplicated data ----------------
import shap
X, y = dedup[FEATURES], dedup["RiskLevel"]
tr, te = next(StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(X, y))
xm = xgboost().fit(X.iloc[tr], y.iloc[tr])
sv = shap.TreeExplainer(xm.model)(X.iloc[te])
imp = pd.DataFrame({"feature": FEATURES, **{f"mean_abs_shap_{c}": np.abs(sv.values[:, :, i]).mean(0) for i, c in enumerate(CLASSES)}})
imp.to_csv(os.path.join(out, "partD_shap_importance.csv"), index=False)
np.save(os.path.join(out, "partD_shap_values_high.npy"), sv.values[:, :, 0])
X.iloc[te].to_csv(os.path.join(out, "partD_shap_X.csv"), index=False)

with open(os.path.join(out, "log.json"), "w") as f:
    json.dump(log, f, indent=2, default=float)
print("done")
