"""Significance of the external-validation differences (our model D vs base paper ensembles A and B).

Paired bootstrap (2,000 resamples of the same external records) for AUC, accuracy, high-risk recall and F1,
plus exact McNemar tests on the paired decisions (overall correctness, and detection among true high-risk cases).
Usage: python -I external_significance.py <external csv> <UCI csv> <our model.joblib> <out_dir>
"""
import json
import os
import sys
import warnings

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score

warnings.filterwarnings("ignore")
sys.argv = sys.argv[:5]
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
# reuse the exact data cleaning and model definitions of the comparison script
src = open(os.path.join(here, "external_compare.py"), encoding="utf-8").read().split("def evaluate(")[0]
ns = {"__name__": "external_significance", "__file__": os.path.join(here, "external_compare.py")}
exec(src, ns)

df = ns["TESTS"]["Independent records (vitals not in UCI)"]
X = df[ns["F"]].to_numpy()
y = (df["Risk Level"].str.strip().str.lower() == "high").astype(int).to_numpy()
models = ns["MODELS"]
keys = {"A": "A. Base paper ensemble (trained on 1,014 rows, as in paper)",
        "B": "B. Base paper ensemble (trained on 452 unique rows)",
        "D": "D. Our class-weighted stacking (trained on 452 unique rows)"}
P = {k: models[v].predict_proba(X) for k, v in keys.items()}
score = {k: p[:, 2] for k, p in P.items()}
pred = {k: (p.argmax(1) == 2).astype(int) for k, p in P.items()}

metrics = {"AUC": lambda yy, s, d: roc_auc_score(yy, s), "Accuracy": lambda yy, s, d: accuracy_score(yy, d),
           "High-risk recall": lambda yy, s, d: recall_score(yy, d), "F1 (high)": lambda yy, s, d: f1_score(yy, d)}
rng = np.random.default_rng(11)
B = 2000
idx = [rng.integers(0, len(y), len(y)) for _ in range(B)]
results = {}
for other in ["A", "B"]:
    res = {}
    for name, f in metrics.items():
        obs = f(y, score["D"], pred["D"]) - f(y, score[other], pred[other])
        diffs = np.array([f(y[i], score["D"][i], pred["D"][i]) - f(y[i], score[other][i], pred[other][i]) for i in idx])
        p_two = 2 * min(np.mean(diffs <= 0), np.mean(diffs >= 0))
        res[name] = {"difference (D - %s)" % other: round(obs, 4), "95% CI": [round(np.percentile(diffs, 2.5), 4), round(np.percentile(diffs, 97.5), 4)],
                     "p (two-sided)": round(min(p_two, 1.0), 4)}
    # exact McNemar: overall correctness
    cD, cO = pred["D"] == y, pred[other] == y
    b, c = int(np.sum(cD & ~cO)), int(np.sum(~cD & cO))
    res["McNemar (overall correctness)"] = {"D right, other wrong": b, "D wrong, other right": c,
                                            "p (exact)": round(binomtest(b, b + c, 0.5).pvalue, 4) if b + c else 1.0}
    hi = y == 1
    b2, c2 = int(np.sum(pred["D"][hi] & ~pred[other][hi].astype(bool))), int(np.sum(~pred["D"][hi].astype(bool) & pred[other][hi].astype(bool)))
    res["McNemar (detection of true high-risk)"] = {"only D detects": b2, "only other detects": c2,
                                                    "p (exact)": round(binomtest(b2, b2 + c2, 0.5).pvalue, 4) if b2 + c2 else 1.0}
    results[f"D vs {other}"] = res

for comp, res in results.items():
    print(f"\n===== {comp}: {keys['D'].split('. ')[1]}  vs  {keys[comp[-1]].split('. ')[1]} =====")
    for name, r in res.items():
        print(f"  {name:38s} {r}")
json.dump(results, open(os.path.join(sys.argv[4], "external_significance.json"), "w"), indent=1, default=float)
