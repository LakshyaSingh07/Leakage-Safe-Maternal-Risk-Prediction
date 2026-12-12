"""R11 (reviewer critique R3: "the recommended background is unstable with only 40 profiles"): enlarged clinically normal background.

Enlarged background: the 40 clinically normal unique UCI records plus the 194 clinically normal records of the related
cohort (same criteria: age 20-34 years, systolic BP < 120 mmHg, diastolic BP < 80 mmHg, blood glucose < 7.8 mmol/L,
temperature < 100.4 F, heart rate <= 100 bpm), 234 records. Related records come from E5's cleaned cohort file.
  1. Rebuilds the 10 outer-fold reference stacks of R8 and checks fold model 1 against R8's saved SHAP values (40-record background).
  2. Stability across the 10 fold models (as R8) with the enlarged background and with 40 records drawn at random from it
     (same size as before, different composition), to separate the effect of size from that of composition.
  3. Cards of the final reference model: top-3 reasons changed relative to the 50-record random background of E5, safety-rule
     cards and share of abnormal readings pushing toward high risk (E5 definitions). Checked against E5's 40-record values first.
Usage: python -I run_r11_enlarged_background.py <uci_csv> <e5_related_records.csv> <e5_results_dir> <r8_results_dir> <reference_model> <output_dir>
"""
import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "E1_ablation")); sys.path.insert(0, str(HERE.parent / "E5_shap_nearduplicate"))
import run_e1_ablation  # noqa: E402,F401  (classes of the saved reference model)
from run_e5_shap_nearduplicate import clinically_normal, exact_shap, safety_statistics  # noqa: E402
from scipy.stats import kendalltau  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from catboost import CatBoostClassifier  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

warnings.filterwarnings("ignore")
uci_csv, rel_csv, e5_dir, r8_dir, model_path, out = map(Path, sys.argv[1:7]); out.mkdir(parents=True, exist_ok=True)
SEED = 11
F = ["Age", "SystolicBP", "DiastolicBP", "BS", "BodyTemp", "HeartRate"]
df = pd.read_csv(uci_csv).drop_duplicates().reset_index(drop=True)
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


uci_normal = clinically_normal(df)[F].to_numpy(float)
rel = pd.read_csv(rel_csv); rel_normal = clinically_normal(rel)
assert len(uci_normal) == 40 and len(rel_normal) == 194, (len(uci_normal), len(rel_normal))
enlarged = np.vstack([uci_normal, rel_normal[F].to_numpy(float)])
draw40 = enlarged[np.sort(np.random.default_rng(SEED).choice(len(enlarged), 40, replace=False))]
pd.DataFrame(enlarged, columns=F).assign(source=["UCI"] * 40 + ["related cohort"] * 194).to_csv(out / "r11_enlarged_normal_background.csv", index=False)
t0 = time.time()

# 3. cards of the final reference model (fast part first)
model = joblib.load(model_path)
s40 = exact_shap(model, uci_normal, X)
d = float(np.abs(s40 - np.load(e5_dir / "e5_shap_clinically_normal_40.npy")).max()); print("final model, 40-record background, max difference to E5:", d, flush=True); assert d < 1e-9
s50 = np.load(e5_dir / "e5_shap_sample_50.npy"); pred = model.predict_proba(X).argmax(1)
cards = {}
for name, bg in (("234 clinically normal (enlarged)", enlarged), ("40 drawn from the enlarged set", draw40)):
    s = exact_shap(model, bg, X); np.save(out / f"r11_final_model_shap_{len(bg)}_{'enlarged' if len(bg) > 40 else 'draw40'}.npy", s)
    top = lambda v: [set(np.argsort(-np.abs(r))[:3]) for r in v]  # noqa: E731
    changed = np.mean([a != b for a, b in zip(top(s), top(s50))])
    summ, _, feat = safety_statistics(X, y, pred, s, name)
    cards[name] = {"top3_changed_vs_50_random_share": float(changed), "top3_changed_cards": int(round(changed * n)),
                   "safety_rule_cards": summ["changed_cards"], "safety_rule_share": summ["changed_card_share"],
                   "abnormal_pushes_high_share": summ["pooled_abnormal_pushes_high_share"],
                   "abnormal_pushes_high_by_feature": {r["feature"]: r["abnormal_pushes_high_share"] for r in feat}}
    print(name, json.dumps(cards[name]), f"{(time.time() - t0) / 60:.1f} min", flush=True)

# 1. fold models (R8)
models = []
for k, (tr, te) in enumerate(StratifiedKFold(10, shuffle=True, random_state=SEED).split(X, y)):
    Z = np.zeros((len(tr), 9))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X[tr], y[tr]):
        for j, m in enumerate(base()):
            Z[b, 3 * j:3 * j + 3] = m.fit(X[tr][a], y[tr][a]).predict_proba(X[tr][b])
    models.append(FoldStack([m.fit(X[tr], y[tr]) for m in base()], LogisticRegression(max_iter=5000, class_weight="balanced").fit(Z, y[tr])))
    print(f"fold model {k + 1}/10 ({(time.time() - t0) / 60:.1f} min)", flush=True)
d = float(np.abs(exact_shap(models[0], uci_normal, X) - np.load(r8_dir / "r8_shap_fold_models_40_clinically_normal.npy")[0]).max())
print("fold model 1, 40-record background, max difference to R8:", d, flush=True); assert d < 1e-9

# 2. stability
res = {}
for name, bg in (("234 clinically normal (enlarged)", enlarged), ("40 drawn from the enlarged set", draw40)):
    S = []
    for k, m in enumerate(models):
        S.append(exact_shap(m, bg, X)); print(f"{name}: SHAP fold model {k + 1}/10 ({(time.time() - t0) / 60:.1f} min)", flush=True)
    S = np.array(S); np.save(out / f"r11_shap_fold_models_{len(bg)}_{'enlarged' if len(bg) > 40 else 'draw40'}.npy", S)
    g = np.abs(S).mean(1); r = np.argsort(np.argsort(-g, 1), 1)
    taus = [kendalltau(r[i], r[j])[0] for i in range(10) for j in range(i + 1, 10)]
    t3 = [[set(np.argsort(-S[k, q] ** 2)[:3]) for q in range(n)] for k in range(10)]
    jac = np.mean([len(t3[i][q] & t3[j][q]) / len(t3[i][q] | t3[j][q]) for q in range(n) for i in range(10) for j in range(i + 1, 10)])
    same1 = np.mean([len({int(np.argmax(np.abs(S[k, q]))) for k in range(10)}) == 1 for q in range(n)])
    big = np.abs(np.median(S, 0)) >= 0.02; sign = np.mean(np.sign(S) == np.sign(np.median(S, 0))[None], 0)
    res[name] = {"background_records": int(len(bg)), "global ranking Kendall tau, mean over 45 fold pairs": float(np.mean(taus)), "min tau": float(np.min(taus)),
                 "per-record top-3 Jaccard, mean": float(jac), "records whose top feature is the same in all 10 models": float(same1),
                 "direction agreement for contributions >= 0.02": float(sign[big].mean()),
                 "most important feature per fold": [F[i] for i in g.argmax(1)], "cards of the final model": cards[name]}
json.dump(res, open(out / "r11_enlarged_background.json", "w"), indent=1)
print(json.dumps(res, indent=1)); print("R11 complete", flush=True)
