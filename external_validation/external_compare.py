"""External comparison: base paper's weighted ensemble vs our class-weighted stacking on the Mendeley dataset.

Models compared (all trained only on UCI, then tested on the same external records):
  A. Base paper's weighted ensemble trained on the full 1,014 UCI rows (as in the paper, with duplicates)
  B. Base paper's weighted ensemble trained on the 452 unique UCI rows
  C. Base paper's best single model, XGBoost (max_depth=10), trained on the full 1,014 rows
  D. Our class-weighted stacking ensemble (saved final model, trained on the 452 unique rows)

Usage: python -I external_compare.py <external csv> <UCI csv> <our model.joblib> <out_dir>
"""
import json
import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
ext_path, uci_path, model_path, out = sys.argv[1:5]
os.makedirs(out, exist_ok=True)
SEED = 11
F = ["Age", "SystolicBP", "DiastolicBP", "BS", "BodyTemp", "HeartRate"]
ORDER = ["low risk", "mid risk", "high risk"]

# ---------------- external data, cleaned exactly as in external_validation.py ----------------
ext = pd.read_csv(ext_path).rename(columns={"Systolic BP": "SystolicBP", "Diastolic": "DiastolicBP",
                                             "Body Temp": "BodyTemp", "Heart Rate": "HeartRate"})
ext = ext.dropna(subset=F + ["Risk Level"])
ext = ext[(ext.Age >= 10) & (ext.Age <= 60)].drop_duplicates(subset=F + ["Risk Level"])
uci = pd.read_csv(uci_path)
uci_keys = set(map(tuple, uci[F].to_numpy().tolist()))
ext["seen_in_uci"] = [tuple(r) in uci_keys for r in ext[F].to_numpy().tolist()]
TESTS = {"Independent records (vitals not in UCI)": ext[~ext.seen_in_uci], "All cleaned records": ext}


def encode(df):
    return df[F].to_numpy(), df["RiskLevel"].map({c: i for i, c in enumerate(ORDER)}).to_numpy()


# ---------------- base paper's models (settings from HealthRisks_Ensemble.ipynb) ----------------
def catboost():
    return CatBoostClassifier(iterations=1111, learning_rate=0.02778, depth=10, loss_function="MultiClass",
                              verbose=False, random_state=SEED, thread_count=4)


def xgboost():
    return XGBClassifier(max_depth=10, random_state=SEED, n_jobs=4)


def random_forest():
    return RandomForestClassifier(n_estimators=205, max_leaf_nodes=8, max_features="sqrt", max_depth=14,
                                  random_state=SEED, n_jobs=4)


class AuthorsEnsemble:
    """Weighted average of probabilities, weights = training accuracy (as in the base paper's code)."""

    def fit(self, X, y):
        self.models = [m().fit(X, y) for m in (catboost, xgboost, random_forest)]
        w = np.array([accuracy_score(y, np.ravel(m.predict(X))) for m in self.models])
        self.w = w / w.sum()
        return self

    def predict_proba(self, X):
        return sum(wi * m.predict_proba(X) for wi, m in zip(self.w, self.models))


X_raw, y_raw = encode(uci)
X_ded, y_ded = encode(uci.drop_duplicates())
MODELS = {
    "A. Base paper ensemble (trained on 1,014 rows, as in paper)": AuthorsEnsemble().fit(X_raw, y_raw),
    "B. Base paper ensemble (trained on 452 unique rows)": AuthorsEnsemble().fit(X_ded, y_ded),
    "C. Base paper XGBoost (trained on 1,014 rows)": xgboost().fit(X_raw, y_raw),
    "D. Our class-weighted stacking (trained on 452 unique rows)": joblib.load(model_path),
}


def evaluate(model, df):
    P = model.predict_proba(df[F].to_numpy())
    y = (df["Risk Level"].str.strip().str.lower() == "high").astype(int).to_numpy()
    pred_high = (P.argmax(1) == 2).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred_high, labels=[0, 1]).ravel()
    return {"AUC": roc_auc_score(y, P[:, 2]), "Accuracy": accuracy_score(y, pred_high),
            "High-risk recall": recall_score(y, pred_high), "High-risk precision": precision_score(y, pred_high, zero_division=0),
            "Specificity": tn / (tn + fp), "F1 (high)": f1_score(y, pred_high),
            "Missed high-risk (FN)": int(fn), "False alarms (FP)": int(fp)}


rows, out_json = [], {}
for tname, df in TESTS.items():
    for mname, m in MODELS.items():
        r = evaluate(m, df)
        rows.append({"Test set": tname, "Model": mname, "n": len(df), **r})
        out_json.setdefault(tname, {})[mname] = r
res = pd.DataFrame(rows)
pd.set_option("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 62)
for tname in TESTS:
    print(f"\n=== {tname} (n = {len(TESTS[tname])}) ===")
    print(res[res["Test set"] == tname].drop(columns=["Test set", "n"]).round(3).to_string(index=False))
res.to_csv(os.path.join(out, "external_comparison.csv"), index=False)
json.dump(out_json, open(os.path.join(out, "external_comparison.json"), "w"), indent=1, default=float)
