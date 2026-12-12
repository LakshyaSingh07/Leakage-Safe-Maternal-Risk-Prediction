"""R10 (reviewer critique R1: "class weighting is only a threshold shift"): plain stacking with a tuned medium-risk threshold.

On exactly the folds, base learners and inner folds of R7/E3, adds
  * plain stacking + tuned medium-risk threshold: P(medium) of the plain logistic meta-learner is multiplied by a factor g,
    chosen on out-of-fold meta predictions inside the outer training fold (same inner folds as the level-one features) to
    maximise macro-F1, grid 0.8-3.0 in steps of 0.1 (the rule of analysis/mid_risk.py).
The run stops if the reference or plain stacking do not reproduce the R7 fold metrics. Level-one features are saved
(r10_{setting}_level_one.npz) so that later meta-level analyses need no refitting.
Usage: python -I run_r10_tuned_threshold.py <uci_csv> <r7_fold_metrics.csv> <output_dir> --setting row_level|grouped
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_predict

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_r7_primary_comparison import GROUP_SEEDS, PLAIN, REF, ROW_SEEDS, SEED, ORDER, RAW, level_one_with_weights, metrics, profile_ids  # noqa: E402

TUNED = "Plain stacking, tuned medium-risk threshold"
GRID = np.round(np.arange(0.8, 3.01, 0.1), 2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("uci_csv", type=Path); p.add_argument("r7_fold_metrics", type=Path); p.add_argument("output_dir", type=Path)
    p.add_argument("--setting", choices=["row_level", "grouped"], required=True)
    a = p.parse_args(); a.output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(a.uci_csv).drop_duplicates().reset_index(drop=True)
    x = df[RAW].to_numpy(float); y = df.RiskLevel.map({n: i for i, n in enumerate(ORDER)}).to_numpy(); groups = profile_ids(x)
    if a.setting == "row_level":
        specs = [(r, s, tr, te) for r, s in enumerate(ROW_SEEDS, 1) for tr, te in StratifiedKFold(10, shuffle=True, random_state=s).split(df, y)]; k = 10
    else:
        specs = [(r, s, tr, te) for r, s in enumerate(GROUP_SEEDS, 1) for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=s).split(df, y, groups)]; k = 5
    r7 = pd.read_csv(a.r7_fold_metrics).set_index(["repeat", "fold", "method"])
    rows, probs, saved, t0 = [], [], {}, time.time()
    for i, (rep, seed, tr, te) in enumerate(specs, 1):
        fold = (i - 1) % k + 1
        if a.setting == "row_level":
            inner = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(x[tr], y[tr]))
        else:
            inner = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(x[tr], y[tr], groups[tr]))
        z_tr, z_te, _ = level_one_with_weights(x[tr], y[tr], x[te], inner)
        saved[f"r{rep}f{fold}_ztr"], saved[f"r{rep}f{fold}_zte"] = z_tr, z_te
        P = {REF: LogisticRegression(max_iter=5000, class_weight="balanced", random_state=SEED).fit(z_tr, y[tr]).predict_proba(z_te),
             PLAIN: LogisticRegression(max_iter=5000).fit(z_tr, y[tr]).predict_proba(z_te)}
        for m in (REF, PLAIN):
            old = r7.loc[(rep, fold, m)]; new = metrics(y[te], P[m])
            dev = max(abs(new[c] - old[c]) for c in ("accuracy", "macro_f1", "mid_recall", "high_recall", "macro_auc"))
            assert dev < 1e-9, f"{m} does not reproduce R7 at repeat {rep} fold {fold}: {dev}"
        oof = cross_val_predict(LogisticRegression(max_iter=5000), z_tr, y[tr], cv=inner, method="predict_proba")
        scores = [f1_score(y[tr], (oof * np.array([1, g, 1])).argmax(1), average="macro") for g in GRID]
        g = float(GRID[int(np.argmax(scores))])
        q = P[PLAIN] * np.array([1, g, 1]); P[TUNED] = q / q.sum(1, keepdims=True)
        for name in (TUNED,):
            rows.append({"setting": a.setting, "repeat": rep, "split_seed": seed, "fold": fold, "method": name, "mid_factor": g,
                         "train_rows": len(tr), "test_rows": len(te), **metrics(y[te], P[name])})
            probs.append(pd.DataFrame({"setting": a.setting, "repeat": rep, "fold": fold, "method": name, "source_row_index": te,
                                       "true_label": y[te], "p_low": P[name][:, 0], "p_mid": P[name][:, 1], "p_high": P[name][:, 2]}))
        print(f"{a.setting} repeat {rep} fold {fold} ({i}/{len(specs)}): reference and plain stacking match R7; factor {g}; {(time.time() - t0) / 60:.1f} min", flush=True)
    pd.DataFrame(rows).to_csv(a.output_dir / f"r10_{a.setting}_fold_metrics.csv", index=False)
    pd.concat(probs).to_csv(a.output_dir / f"r10_{a.setting}_probabilities.csv", index=False, float_format="%.8g")
    np.savez_compressed(a.output_dir / f"r10_{a.setting}_level_one.npz", **saved)
    print("R10 complete", flush=True)


if __name__ == "__main__":
    main()
