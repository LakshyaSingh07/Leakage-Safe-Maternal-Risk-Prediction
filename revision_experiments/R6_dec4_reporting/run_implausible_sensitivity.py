"""Task 6: sensitivity of the class-weighted reference stack to physiologically implausible UCI records.

The model, its settings, the seed and the outer/inner fold procedure are those of E1 (imported, not redefined).
Rule A (primary): heart rate < 40 bpm or age < 13 years. Rule B (secondary): rule A or age > 60 years (the upper bound
already used to clean the related cohort).

Runs
  original      all 452 unique records (must reproduce the manuscript values)
  A_same_folds  rule-A records dropped from training and test; every other record keeps its original outer fold
  A_new_split   the same StratifiedKFold(10, seed 11) applied to the reduced data
  B_same_folds  rule-B records dropped; original outer folds kept

Usage: python run_implausible_sensitivity.py <uci csv> <e4_probabilities.csv> <results_dir>
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "E1_ablation"))
from run_e1_ablation import ORDER, RAW, SEED, authors_base_makers, level_one, metrics, weighted_meta  # noqa: E402

uci_csv, e4_csv, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
raw = pd.read_csv(uci_csv)
df = raw.drop_duplicates().reset_index(drop=True)
x = df[RAW].to_numpy(float)
y = df.RiskLevel.map({n: i for i, n in enumerate(ORDER)}).to_numpy()


def flags(d):
    return pd.DataFrame({"heart_rate_lt_40": d.HeartRate < 40, "age_lt_13": d.Age < 13, "age_gt_60": d.Age > 60})


fl = flags(df)
rule_a = (fl.heart_rate_lt_40 | fl.age_lt_13).to_numpy()
rule_b = rule_a | fl.age_gt_60.to_numpy()
fr = flags(raw)
pd.DataFrame([{"criterion": c, "unique_records_of_452": int(fl[c].sum()), "rows_of_1014": int(fr[c].sum())} for c in fl]
             + [{"criterion": "rule A: heart rate < 40 or age < 13", "unique_records_of_452": int(rule_a.sum()),
                 "rows_of_1014": int((fr.heart_rate_lt_40 | fr.age_lt_13).sum())},
                {"criterion": "rule B: rule A or age > 60", "unique_records_of_452": int(rule_b.sum()),
                 "rows_of_1014": int((fr.heart_rate_lt_40 | fr.age_lt_13 | fr.age_gt_60).sum())}]
             ).to_csv(out / "implausible_counts.csv", index=False)
df[rule_b].assign(**{c: fl[c] for c in fl}).to_csv(out / "implausible_records.csv", index_label="unique_record_index")

original_folds = list(StratifiedKFold(10, shuffle=True, random_state=SEED).split(x, y))


def same_folds(drop):
    return [(tr[~drop[tr]], te[~drop[te]]) for tr, te in original_folds]


keep_idx = np.flatnonzero(~rule_a)
new_split = [(keep_idx[tr], keep_idx[te]) for tr, te in
             StratifiedKFold(10, shuffle=True, random_state=SEED).split(x[keep_idx], y[keep_idx])]
runs = {"original": original_folds, "A_same_folds": same_folds(rule_a), "A_new_split": new_split, "B_same_folds": same_folds(rule_b)}
rows, t0 = [], time.time()
for name, folds in runs.items():
    prob = np.full((len(y), 3), np.nan)
    for k, (tr, te) in enumerate(folds, 1):
        z_tr, z_te = level_one(authors_base_makers(), x[tr], y[tr], x[te])
        prob[te] = weighted_meta(z_tr, y[tr], z_te)
        rows.append({"run": name, "fold": k, "n_train": len(tr), "n_test": len(te), **metrics(y[te], prob[te])})
        print(f"{name} fold {k}/10 ({(time.time() - t0) / 60:.1f} min)", flush=True)
    if name == "original":
        e4 = pd.read_csv(e4_csv)
        e4 = e4[(e4.setting == "internal_oof") & e4.method.str.startswith("Reference")].sort_values("source_row_index")
        print("max |P - saved E4 P| =", np.abs(prob - e4[["p_low", "p_mid", "p_high"]].to_numpy()).max(), flush=True)
folds_df = pd.DataFrame(rows)
folds_df.to_csv(out / "implausible_sensitivity_folds.csv", index=False)
m = ["accuracy", "macro_f1", "macro_auc", "mid_recall", "high_recall"]
s = folds_df.groupby("run", sort=False)[m].agg(["mean", "std"])
s.columns = [f"{a}_{'sd' if b == 'std' else b}" for a, b in s.columns]
s.insert(0, "n_records", folds_df.groupby("run", sort=False).n_test.sum())
s.reset_index().to_csv(out / "implausible_sensitivity_summary.csv", index=False)
print(s.round(4).to_string()); print("done")
