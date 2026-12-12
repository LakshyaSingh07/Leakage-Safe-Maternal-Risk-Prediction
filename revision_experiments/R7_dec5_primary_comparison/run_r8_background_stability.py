"""R8 (third re-review, C6): stability of SHAP explanations across the 10 fold models under the clinically normal background.

Rebuilds the 10 outer-fold reference stacks of analysis/gap_evidence.py (same seeds, splits and settings) and computes exact
SHAP values toward P(high) for the 452 unique records
  * with the 50-record random background of the main analysis (must reproduce analysis/results/gap_evidence/shap_fold_models.npy)
  * with the 40 clinically normal profiles of E5: every unique UCI record with age 20-34 years, systolic BP < 120 mmHg,
    diastolic BP < 80 mmHg, blood glucose < 7.8 mmol/L, temperature < 100.4 F and heart rate <= 100 bpm.
Usage: python -I run_r8_background_stability.py <uci_csv> <saved shap_fold_models.npy> <output_dir>
"""
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from catboost import CatBoostClassifier
from scipy.stats import kendalltau
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
csv, saved, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
SEED = 11
F = ["Age", "SystolicBP", "DiastolicBP", "BS", "BodyTemp", "HeartRate"]
df = pd.read_csv(csv).drop_duplicates().reset_index(drop=True)
X = df[F].to_numpy(float); y = df.RiskLevel.map({"low risk": 0, "mid risk": 1, "high risk": 2}).to_numpy(); n = len(y)


def base():
    return [CatBoostClassifier(iterations=1111, learning_rate=0.02778, depth=10, loss_function="MultiClass", verbose=False, random_state=SEED, thread_count=4),
            XGBClassifier(max_depth=10, random_state=SEED, n_jobs=4),
            RandomForestClassifier(n_estimators=205, max_leaf_nodes=8, max_features="sqrt", max_depth=14, random_state=SEED, n_jobs=4)]


class FoldStack:
    def __init__(self, models, meta):
        self.models, self.meta = models, meta

    def predict_proba(self, q):
        return self.meta.predict_proba(np.hstack([m.predict_proba(q) for m in self.models]))


t0 = time.time(); models = []
for k, (tr, te) in enumerate(StratifiedKFold(10, shuffle=True, random_state=SEED).split(X, y)):
    Z = np.zeros((len(tr), 9))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X[tr], y[tr]):
        for j, m in enumerate(base()):
            Z[b, 3 * j:3 * j + 3] = m.fit(X[tr][a], y[tr][a]).predict_proba(X[tr][b])
    models.append(FoldStack([m.fit(X[tr], y[tr]) for m in base()], LogisticRegression(max_iter=5000, class_weight="balanced").fit(Z, y[tr])))
    print(f"fold model {k + 1}/10 ({(time.time() - t0) / 60:.1f} min)", flush=True)

normal = df[df.Age.between(20, 34) & (df.SystolicBP < 120) & (df.DiastolicBP < 80) & (df.BS < 7.8) & (df.BodyTemp < 100.4) & (df.HeartRate <= 100)]
backgrounds = {"50 random": shap.sample(pd.DataFrame(X, columns=F), 50, random_state=SEED).to_numpy(), "40 clinically normal": normal[F].to_numpy(float)}
assert len(backgrounds["40 clinically normal"]) == 40
pd.DataFrame(normal).to_csv(out / "r8_clinically_normal_profiles.csv", index_label="unique_record_index")
res = {}
for name, bg in backgrounds.items():
    S = []
    for k, m in enumerate(models):
        ex = shap.explainers.Exact(lambda d, m=m: m.predict_proba(np.asarray(d))[:, 2], shap.maskers.Independent(bg, max_samples=len(bg)))
        S.append(ex(X).values); print(f"{name}: SHAP fold model {k + 1}/10 ({(time.time() - t0) / 60:.1f} min)", flush=True)
    S = np.array(S)
    if name == "50 random":
        d = float(np.abs(S - np.load(saved)).max()); print("max difference to the saved fold SHAP values:", d, flush=True); assert d < 1e-9
    np.save(out / f"r8_shap_fold_models_{name.replace(' ', '_')}.npy", S)
    g = np.abs(S).mean(1); r = np.argsort(np.argsort(-g, 1), 1)
    taus = [kendalltau(r[i], r[j])[0] for i in range(10) for j in range(i + 1, 10)]
    t3 = [[set(np.argsort(-S[k, q] ** 2)[:3]) for q in range(n)] for k in range(10)]
    jac = np.mean([len(t3[i][q] & t3[j][q]) / len(t3[i][q] | t3[j][q]) for q in range(n) for i in range(10) for j in range(i + 1, 10)])
    same1 = np.mean([len({int(np.argmax(np.abs(S[k, q]))) for k in range(10)}) == 1 for q in range(n)])
    big = np.abs(np.median(S, 0)) >= 0.02; sign = np.mean(np.sign(S) == np.sign(np.median(S, 0))[None], 0)
    res[name] = {"background_records": int(len(bg)), "global ranking Kendall tau, mean over 45 fold pairs": float(np.mean(taus)), "min tau": float(np.min(taus)),
                 "per-record top-3 Jaccard, mean": float(jac), "records whose top feature is the same in all 10 models": float(same1),
                 "direction agreement for contributions >= 0.02": float(sign[big].mean()),
                 "most important feature per fold": [F[i] for i in g.argmax(1)], "global importance, mean over folds": dict(zip(F, g.mean(0).round(4).tolist()))}
json.dump(res, open(out / "r8_background_stability.json", "w"), indent=1)
print(json.dumps(res, indent=1)); print("R8 complete", flush=True)
