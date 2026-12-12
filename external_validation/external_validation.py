"""Evaluation of the reference stack on a related public cohort (the paper does not call this an independent external validation).

External data: Mojumdar et al., "Maternal Health Risk Assessment Dataset", Mendeley Data, 2024,
doi:10.17632/p5w98dvbbk.1 (CC BY 4.0) - 1,205 records, Risk Level = Low / High.
Our model (class-weighted stacking, trained only on the 452 unique UCI records) predicts low / mid / high;
it is evaluated on the external data as high-risk vs not-high-risk.

Usage: python -I external_validation.py <external csv> <UCI csv> <model.joblib> <out_dir>
"""
import json
import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

warnings.filterwarnings("ignore")
ext_path, uci_path, model_path, out = sys.argv[1:5]
os.makedirs(out, exist_ok=True)
F = ["Age", "SystolicBP", "DiastolicBP", "BS", "BodyTemp", "HeartRate"]

ext = pd.read_csv(ext_path).rename(columns={"Systolic BP": "SystolicBP", "Diastolic": "DiastolicBP",
                                             "Body Temp": "BodyTemp", "Heart Rate": "HeartRate"})
uci = pd.read_csv(uci_path)
log = {"external_rows": len(ext)}

# ---- cleaning (documented step by step) ----
ext = ext.dropna(subset=F + ["Risk Level"]); log["after_dropping_missing"] = len(ext)
ext = ext[(ext.Age >= 10) & (ext.Age <= 60)]; log["after_plausible_age_10_60"] = len(ext)
ext = ext.drop_duplicates(subset=F + ["Risk Level"]); log["after_removing_duplicates"] = len(ext)
uci_keys = set(map(tuple, uci[F].to_numpy().tolist()))
ext["seen_in_uci"] = [tuple(r) in uci_keys for r in ext[F].to_numpy().tolist()]
log["rows_with_vitals_also_in_uci"] = int(ext.seen_in_uci.sum())

model = joblib.load(model_path)               # classes 0 = low, 1 = mid, 2 = high


def evaluate(df):
    P = model.predict_proba(df[F].to_numpy())
    y = (df["Risk Level"].str.strip().str.lower() == "high").astype(int).to_numpy()
    pred_high = (P.argmax(1) == 2).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred_high, labels=[0, 1]).ravel()
    return {"records": int(len(df)), "true_high": int(y.sum()), "true_low": int((1 - y).sum()),
            "AUC (P(high))": roc_auc_score(y, P[:, 2]),
            "accuracy (high vs not high)": accuracy_score(y, pred_high),
            "high-risk recall (sensitivity)": recall_score(y, pred_high),
            "high-risk precision": precision_score(y, pred_high, zero_division=0),
            "specificity": tn / (tn + fp), "F1 (high)": f1_score(y, pred_high),
            "predicted low / mid / high": [int(v) for v in np.bincount(P.argmax(1), minlength=3)],
            "confusion [tn, fp, fn, tp]": [int(tn), int(fp), int(fn), int(tp)]}


res = {"Independent records only (vitals not in UCI)": evaluate(ext[~ext.seen_in_uci]),
       "All cleaned records": evaluate(ext)}
for k, v in res.items():
    print(f"\n=== {k} ===")
    for m, val in v.items():
        print(f"  {m:34s} {val if isinstance(val, (list, int)) else round(val, 3)}")
log["results"] = res
json.dump(log, open(os.path.join(out, "external_validation_results.json"), "w"), indent=1, default=float)
print("\ncleaning:", {k: v for k, v in log.items() if k != "results"})
