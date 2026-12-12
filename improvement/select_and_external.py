"""Applies the pre-declared selection rule, trains the selected model on all 452 unique UCI records,
saves it, and evaluates it ONCE on the external dataset (with significance tests).

Rule: highest mean macro F1 over the 10 outer folds among variants whose mean high-risk recall is not
lower than the current model's. If no variant qualifies, the current model is kept.
Usage: python -I select_and_external.py <UCI csv> <external csv> <current model.joblib> <results_dir>
"""
import json
import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import StackingClassifier
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")
uci_csv, ext_csv, current_model, res_dir = sys.argv[1:5]
here = os.path.dirname(os.path.abspath(__file__))

# reuse definitions (feature engineering, search spaces, tuning) from improve_cv.py without running its CV loop
src = open(os.path.join(here, "improve_cv.py"), encoding="utf-8").read().split("rows, tuned_log = [], []")[0]
ns = {"__name__": "improve_defs"}
sys_argv = sys.argv
sys.argv = ["improve_cv.py", uci_csv, "unused", res_dir]
exec(src, ns)
sys.argv = sys_argv

summ = pd.read_csv(os.path.join(res_dir, "improvement_summary.csv"))
folds = pd.read_csv(os.path.join(res_dir, "improvement_folds.csv"))
CUR = "CURRENT: class-weighted stack, authors' settings [raw]"
cur_hr = float(summ.loc[summ.method == CUR, "high_recall_mean"].iloc[0])
cand = summ[(summ.method != CUR) & (summ.high_recall_mean >= cur_hr - 1e-9)]
log = {"current_high_recall": cur_hr, "qualifying_variants": cand.method.tolist()}
if cand.empty or cand.macro_f1_mean.max() <= float(summ.loc[summ.method == CUR, "macro_f1_mean"].iloc[0]):
    log["decision"] = "No variant beats the current model under the rule - current model kept."
    print(json.dumps(log, indent=1))
    json.dump(log, open(os.path.join(res_dir, "selection.json"), "w"), indent=1)
    sys.exit(0)
best = cand.sort_values("macro_f1_mean", ascending=False).method.iloc[0]
log["selected"] = best
print("Selected variant:", best)

# internal paired comparison over the 10 outer folds (Wilcoxon signed-rank)
a = folds[folds.method == best].sort_values("fold")
b = folds[folds.method == CUR].sort_values("fold")
log["internal_vs_current"] = {m: {"selected": float(a[m].mean()), "current": float(b[m].mean()),
                                  "wilcoxon_p": float(wilcoxon(a[m].to_numpy(), b[m].to_numpy()).pvalue) if not np.allclose(a[m], b[m]) else 1.0}
                              for m in ["accuracy", "macro_f1", "macro_auc", "mid_recall", "high_recall"]}

# ---------------- train the selected variant on all 452 records ----------------
fs = "engineered" if "[engineered]" in best else "raw"
X_all, y_all = ns["FEATURE_SETS"][fs], ns["y"]
if "conflicts removed" in best:
    keep = ~ns["conflict"]
    X_all, y_all = X_all[keep], y_all[keep]
makers = {}
for name in ["cat", "xgb", "rf"]:
    makers[name], params = ns["tune"](name, X_all, y_all)
    log.setdefault("final_params", {})[name] = json.loads(json.dumps(params, default=float))
cv5 = StratifiedKFold(5, shuffle=True, random_state=11)
if best.startswith("Tuned XGBoost alone"):
    final = makers["xgb"]().fit(X_all, y_all)
else:
    est = [("cat", makers["cat"]()), ("xgb", makers["xgb"]()), ("rf", makers["rf"]())]
    if "(6 models)" in best:
        est += [(k, m()) for k, m in ns["EXTRA"].items()]
    meta = ns["meta_w"]()
    if "calibrated" in best:
        meta = CalibratedClassifierCV(ns["meta_w"](), method="sigmoid", cv=cv5)
    final = StackingClassifier(estimators=est, final_estimator=meta, cv=cv5, stack_method="predict_proba").fit(X_all, y_all)
os.makedirs(os.path.join(here, "model"), exist_ok=True)
joblib.dump({"model": final, "feature_set": fs, "variant": best}, os.path.join(here, "model", "improved_model.joblib"))

# ---------------- single external evaluation ----------------
RAW = ns["RAW"]
ext = pd.read_csv(ext_csv).rename(columns={"Systolic BP": "SystolicBP", "Diastolic": "DiastolicBP", "Body Temp": "BodyTemp", "Heart Rate": "HeartRate"})
ext = ext.dropna(subset=RAW + ["Risk Level"])
ext = ext[(ext.Age >= 10) & (ext.Age <= 60)].drop_duplicates(subset=RAW + ["Risk Level"])
uci_keys = set(map(tuple, pd.read_csv(uci_csv)[RAW].to_numpy().tolist()))
ext = ext[[tuple(r) not in uci_keys for r in ext[RAW].to_numpy().tolist()]]        # independent records only
yb = (ext["Risk Level"].str.strip().str.lower() == "high").astype(int).to_numpy()
X_ext = ns["engineer"](ext).to_numpy(dtype=float) if fs == "engineered" else ext[RAW].to_numpy(dtype=float)
P_new = final.predict_proba(X_ext)
P_cur = joblib.load(current_model).predict_proba(ext[RAW].to_numpy(dtype=float))


def ext_scores(P):
    d = (P.argmax(1) == 2).astype(int)
    return {"AUC": roc_auc_score(yb, P[:, 2]), "Accuracy": accuracy_score(yb, d), "High-risk recall": recall_score(yb, d), "F1 (high)": f1_score(yb, d)}


log["external_n"] = int(len(yb))
log["external"] = {"selected": ext_scores(P_new), "current": ext_scores(P_cur)}
rng = np.random.default_rng(11)
idx = [rng.integers(0, len(yb), len(yb)) for _ in range(2000)]
sig = {}
for m, f in {"AUC": lambda i: roc_auc_score(yb[i], P_new[i, 2]) - roc_auc_score(yb[i], P_cur[i, 2]),
             "High-risk recall": lambda i: recall_score(yb[i], P_new[i].argmax(1) == 2) - recall_score(yb[i], P_cur[i].argmax(1) == 2),
             "F1 (high)": lambda i: f1_score(yb[i], P_new[i].argmax(1) == 2) - f1_score(yb[i], P_cur[i].argmax(1) == 2),
             "Accuracy": lambda i: accuracy_score(yb[i], P_new[i].argmax(1) == 2) - accuracy_score(yb[i], P_cur[i].argmax(1) == 2)}.items():
    diffs = np.array([f(i) for i in idx])
    sig[m] = {"diff (selected - current)": float(f(np.arange(len(yb)))), "95% CI": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
              "p": float(min(1.0, 2 * min(np.mean(diffs <= 0), np.mean(diffs >= 0))))}
hi = yb == 1
dn, dc = P_new.argmax(1)[hi] == 2, P_cur.argmax(1)[hi] == 2
b1, c1 = int(np.sum(dn & ~dc)), int(np.sum(~dn & dc))
sig["McNemar high-risk detection"] = {"only selected detects": b1, "only current detects": c1, "p": float(binomtest(b1, b1 + c1).pvalue) if b1 + c1 else 1.0}
log["external_significance_vs_current"] = sig
json.dump(log, open(os.path.join(res_dir, "selection.json"), "w"), indent=1, default=float)
print(json.dumps(log, indent=1, default=float))
