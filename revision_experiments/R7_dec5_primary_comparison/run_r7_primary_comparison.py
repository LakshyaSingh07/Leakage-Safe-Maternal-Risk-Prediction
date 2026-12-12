"""R7 (third re-review, C1/C7/C8): corrected repeated-CV tests for the primary comparison and simple baselines.

Uses exactly the outer splits of E3 (10 x 10 row-level, 5 x 5 profile-grouped) and the base learners, inner folds and
meta-learner of E1/E2, so the class-weighted reference reproduces E3's reference fold by fold (checked; the run stops
if it does not). On the same level-one features it adds:
  * plain stacking         - logistic meta-learner without class weights (as in analysis/mid_risk.py)
  * published ensemble     - average of the three full-fold models weighted by training accuracy (authors' code)
and, as baselines requested by the clinical reviewer (C7), fitted on the six raw vital signs:
  * multinomial logistic regression, unweighted and class-weighted (standardised inputs)
  * clinical threshold rule A: high if SBP >= 140 or DBP >= 90 or glucose >= 7.8 mmol/L or temperature >= 100.4 F, else low
  * clinical threshold rule B: number of these four criteria met: 0 -> low, 1 -> medium, 2 or more -> high
The rules are not fitted; they are scored as one-hot probabilities.

Usage: python -I run_r7_primary_comparison.py <uci_csv> <e3_fold_metrics.csv> <output_dir> --setting row_level|grouped
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "E1_ablation"))
sys.path.insert(0, str(HERE / "E2_grouped_iss"))
sys.path.insert(0, str(HERE / "E3_repeated_cv"))
from run_e1_ablation import ORDER, RAW, SEED, authors_base_makers, metrics  # noqa: E402
from run_e2_grouped_iss import profile_ids  # noqa: E402
from run_e3_repeated_cv import GROUP_SEEDS, REF, ROW_SEEDS  # noqa: E402

PLAIN, PUB = "Plain stacking", "Published ensemble"
LR, LRW, RULE_A, RULE_B = "Logistic regression", "Logistic regression, class-weighted", "Clinical rule A (any criterion: high)", "Clinical rule B (count of criteria)"


def level_one_with_weights(x_train, y_train, x_test, inner_splits):
    """E1/E2 level one (same inner folds, same fits) plus the training accuracy of each full-fold model."""
    makers = authors_base_makers()
    z_train, z_test, acc = np.zeros((len(x_train), 9)), np.zeros((len(x_test), 9)), []
    for j, make in enumerate(makers):
        for a, b in inner_splits:
            z_train[b, 3 * j:3 * j + 3] = make().fit(x_train[a], y_train[a]).predict_proba(x_train[b])
        full = make().fit(x_train, y_train)
        z_test[:, 3 * j:3 * j + 3] = full.predict_proba(x_test)
        acc.append(np.mean(np.ravel(full.predict(x_train)).astype(int) == y_train))
    return z_train, z_test, np.array(acc) / np.sum(acc)


def criteria(x):
    return np.column_stack([x[:, 1] >= 140, x[:, 2] >= 90, x[:, 3] >= 7.8, x[:, 4] >= 100.4]).sum(1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("uci_csv", type=Path); p.add_argument("e3_fold_metrics", type=Path); p.add_argument("output_dir", type=Path)
    p.add_argument("--setting", choices=["row_level", "grouped"], required=True)
    a = p.parse_args(); a.output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(a.uci_csv).drop_duplicates().reset_index(drop=True)
    x = df[RAW].to_numpy(float); y = df.RiskLevel.map({n: i for i, n in enumerate(ORDER)}).to_numpy(); groups = profile_ids(x)
    if a.setting == "row_level":
        specs = [(r, s, tr, te) for r, s in enumerate(ROW_SEEDS, 1) for tr, te in StratifiedKFold(10, shuffle=True, random_state=s).split(df, y)]
        k = 10
    else:
        specs = [(r, s, tr, te) for r, s in enumerate(GROUP_SEEDS, 1) for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=s).split(df, y, groups)]
        k = 5
    e3 = pd.read_csv(a.e3_fold_metrics); e3 = e3[(e3.setting == a.setting) & (e3.method == REF)].set_index(["repeat", "fold"])
    n_crit = criteria(x); onehot = np.eye(3)
    rows, probs, t0 = [], [], time.time()
    for i, (rep, seed, tr, te) in enumerate(specs, 1):
        fold = (i - 1) % k + 1
        if a.setting == "row_level":
            inner = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(x[tr], y[tr]))
        else:
            assert not set(groups[tr]) & set(groups[te])
            inner = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(x[tr], y[tr], groups[tr]))
        z_tr, z_te, w = level_one_with_weights(x[tr], y[tr], x[te], inner)
        P = {REF: LogisticRegression(max_iter=5000, class_weight="balanced", random_state=SEED).fit(z_tr, y[tr]).predict_proba(z_te),
             PLAIN: LogisticRegression(max_iter=5000).fit(z_tr, y[tr]).predict_proba(z_te),
             PUB: sum(w[j] * z_te[:, 3 * j:3 * j + 3] for j in range(3)),
             LR: make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)).fit(x[tr], y[tr]).predict_proba(x[te]),
             LRW: make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, class_weight="balanced")).fit(x[tr], y[tr]).predict_proba(x[te]),
             RULE_A: onehot[np.where(n_crit[te] >= 1, 2, 0)],
             RULE_B: onehot[np.minimum(n_crit[te], 2)]}
        m_ref = metrics(y[te], P[REF]); old = e3.loc[(rep, fold)]
        dev = max(abs(m_ref[c] - old[c]) for c in ("accuracy", "macro_f1", "mid_recall", "high_recall", "macro_auc"))
        assert dev < 1e-9, f"reference does not reproduce E3 at repeat {rep} fold {fold}: {dev}"
        for name, pr in P.items():
            rows.append({"setting": a.setting, "repeat": rep, "split_seed": seed, "fold": fold, "method": name,
                         "train_rows": len(tr), "test_rows": len(te), **metrics(y[te], pr)})
            probs.append(pd.DataFrame({"setting": a.setting, "repeat": rep, "fold": fold, "method": name, "source_row_index": te,
                                       "true_label": y[te], "p_low": pr[:, 0], "p_mid": pr[:, 1], "p_high": pr[:, 2]}))
        print(f"{a.setting} repeat {rep} fold {fold} ({i}/{len(specs)}): reference matches E3; {(time.time() - t0) / 60:.1f} min", flush=True)
    pd.DataFrame(rows).to_csv(a.output_dir / f"r7_{a.setting}_fold_metrics.csv", index=False)
    pd.concat(probs).to_csv(a.output_dir / f"r7_{a.setting}_probabilities.csv", index=False, float_format="%.8g")
    print("R7 complete", flush=True)


if __name__ == "__main__":
    main()
