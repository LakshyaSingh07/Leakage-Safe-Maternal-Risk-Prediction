"""E3: repeated-CV robustness analysis for the two decision-relevant stacks.

The evaluation is deliberately separate from E1/E2.  It repeats the complete
training procedure (including inner-fold tuning) on the 452 exact-unique UCI
records.  It compares the pre-selection class-weighted reference stack with
the internally selected stack (ISS), rather than reusing fitted models.

Protocols requested in the faculty re-review:
  * 10 repetitions of row-level stratified 10-fold CV;
  * 5 repetitions of profile-grouped stratified 5-fold CV; and
  * Nadeau--Bengio corrected resampled t-tests plus exact McNemar tests on
    pooled held-out decisions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, t as student_t
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "E1_ablation"))
sys.path.insert(0, str(HERE / "E2_grouped_iss"))
from run_e1_ablation import (  # noqa: E402
    EXTRA_MAKERS, ORDER, RAW, SEED, authors_base_makers, engineer, metrics, weighted_meta,
)
from run_e2_grouped_iss import grouped_level_one, grouped_tune, profile_ids  # noqa: E402
from run_e1_ablation import level_one, tune_base_makers  # noqa: E402


ROW_SEEDS = (7, 19, 31, 43, 59, 71, 83, 97, 109, 127)
GROUP_SEEDS = (7, 29, 53, 79, 107)
METRICS = ("accuracy", "macro_f1", "macro_auc", "log_loss", "low_recall", "mid_recall", "high_recall")
REF = "Reference class-weighted stack"
ISS = "ISS: tuned, engineered, six-model, conflicts removed from training"


def corrected_test(fold_metrics: pd.DataFrame, setting: str) -> pd.DataFrame:
    """Nadeau--Bengio corrected resampled t-test, difference = ISS - reference."""
    rows = []
    data = fold_metrics[fold_metrics.setting.eq(setting)]
    for metric in METRICS:
        pivot = data.pivot(index=["repeat", "fold"], columns="method", values=metric)
        diff = (pivot[ISS] - pivot[REF]).dropna().to_numpy(float)
        splits = data[data.method.eq(REF)].drop_duplicates(["repeat", "fold"])
        ratios = (splits.test_rows / splits.train_rows).to_numpy(float)
        n = len(diff)
        mean = float(np.mean(diff))
        sd = float(np.std(diff, ddof=1))
        correction = 1 / n + float(np.mean(ratios))
        se = float(np.sqrt(correction * sd ** 2))
        statistic = 0.0 if se == 0 else mean / se
        p_value = float(2 * student_t.sf(abs(statistic), df=n - 1)) if se else 1.0
        critical = float(student_t.ppf(0.975, df=n - 1))
        rows.append({
            "setting": setting, "metric": metric, "difference_iss_minus_reference": mean,
            "fold_difference_sd": sd, "n_resamples": n, "mean_test_train_ratio": float(np.mean(ratios)),
            "nadeau_bengio_correction": correction, "t_statistic": statistic,
            "df": n - 1, "two_sided_p": p_value,
            "corrected_95ci_low": mean - critical * se, "corrected_95ci_high": mean + critical * se,
        })
    return pd.DataFrame(rows)


def mcnemar_tests(predictions: pd.DataFrame, setting: str) -> pd.DataFrame:
    """Exact paired McNemar tests on pooled held-out decisions, as requested."""
    rows = []
    data = predictions[predictions.setting.eq(setting)]
    for outcome, mask in (
        ("overall correctness", np.ones(len(data), dtype=bool)),
        ("medium-risk detection", data.true_label.eq(1).to_numpy()),
        ("high-risk detection", data.true_label.eq(2).to_numpy()),
    ):
        subset = data.loc[mask]
        if outcome == "overall correctness":
            ref_success = subset.reference_prediction.eq(subset.true_label)
            iss_success = subset.iss_prediction.eq(subset.true_label)
        else:
            target = 1 if outcome.startswith("medium") else 2
            ref_success = subset.reference_prediction.eq(target)
            iss_success = subset.iss_prediction.eq(target)
        only_iss = int((iss_success & ~ref_success).sum())
        only_ref = int((ref_success & ~iss_success).sum())
        discordant = only_iss + only_ref
        rows.append({
            "setting": setting, "outcome": outcome, "pooled_test_decisions": int(len(subset)),
            "only_iss_success": only_iss, "only_reference_success": only_ref,
            "exact_two_sided_p": float(binomtest(only_iss, discordant, 0.5).pvalue) if discordant else 1.0,
        })
    return pd.DataFrame(rows)


def evaluate_setting(df: pd.DataFrame, setting: str, split_specs, n_iter: int, out: Path):
    x_raw = df[RAW].to_numpy(float)
    x_engineered = engineer(df).to_numpy(float)
    y = df.RiskLevel.map({name: index for index, name in enumerate(ORDER)}).to_numpy()
    groups = profile_ids(x_raw)
    conflict = df.groupby(RAW).RiskLevel.transform("nunique").gt(1).to_numpy()
    metric_rows, prediction_rows, tuning_rows = [], [], []
    started = time.time()
    for ordinal, (repeat, split_seed, train, test) in enumerate(split_specs, start=1):
        keep = ~conflict[train]
        if setting == "row_level":
            tuned_makers, params = tune_base_makers(x_engineered[train], y[train], n_iter)
            ref_train, ref_test = level_one(authors_base_makers(), x_raw[train], y[train], x_raw[test])
            iss_train, iss_test = level_one(
                tuned_makers + EXTRA_MAKERS, x_engineered[train][keep], y[train][keep], x_engineered[test],
            )
        else:
            assert not set(groups[train]) & set(groups[test])
            tuned_makers, params = grouped_tune(x_engineered[train], y[train], groups[train], n_iter)
            ref_train, ref_test = grouped_level_one(
                authors_base_makers(), x_raw[train], y[train], groups[train], x_raw[test],
            )
            iss_train, iss_test = grouped_level_one(
                tuned_makers + EXTRA_MAKERS, x_engineered[train][keep], y[train][keep], groups[train][keep], x_engineered[test],
            )
        ref_prob = weighted_meta(ref_train, y[train], ref_test)
        iss_prob = weighted_meta(iss_train, y[train][keep], iss_test)
        tuning_rows.append({
            "setting": setting, "repeat": repeat, "split_seed": split_seed, "fold": (ordinal - 1) % (10 if setting == "row_level" else 5) + 1,
            "train_rows": int(len(train)), "kept_training_rows": int(keep.sum()),
            **{name: json.dumps(value, default=float) for name, value in params.items()},
        })
        fold = (ordinal - 1) % (10 if setting == "row_level" else 5) + 1
        for method, prob, train_rows in ((REF, ref_prob, len(train)), (ISS, iss_prob, keep.sum())):
            metric_rows.append({
                "setting": setting, "repeat": repeat, "split_seed": split_seed, "fold": fold,
                "method": method, "train_rows": int(train_rows), "test_rows": int(len(test)), **metrics(y[test], prob),
            })
        for row_index, true, ref_pred, iss_pred in zip(test, y[test], ref_prob.argmax(1), iss_prob.argmax(1)):
            prediction_rows.append({
                "setting": setting, "repeat": repeat, "split_seed": split_seed, "fold": fold,
                "source_row_index": int(row_index), "true_label": int(true),
                "reference_prediction": int(ref_pred), "iss_prediction": int(iss_pred),
            })
        print(f"{setting} repeat {repeat}, fold {fold} ({ordinal}/{len(split_specs)}) complete; elapsed {(time.time()-started)/60:.1f} min", flush=True)
    return pd.DataFrame(metric_rows), pd.DataFrame(prediction_rows), pd.DataFrame(tuning_rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("uci_csv", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--n-iter", type=int, default=15)
    parser.add_argument("--settings", nargs="+", choices=["row_level", "grouped"], default=["row_level", "grouped"])
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.uci_csv).drop_duplicates().reset_index(drop=True)
    y = df.RiskLevel.map({name: index for index, name in enumerate(ORDER)}).to_numpy()
    groups = profile_ids(df[RAW].to_numpy(float))
    row_specs = [
        (repeat, seed, train, test)
        for repeat, seed in enumerate(ROW_SEEDS, start=1)
        for train, test in StratifiedKFold(10, shuffle=True, random_state=seed).split(df, y)
    ]
    grouped_specs = [
        (repeat, seed, train, test)
        for repeat, seed in enumerate(GROUP_SEEDS, start=1)
        for train, test in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(df, y, groups)
    ]
    metric_frames, prediction_frames, tuning_frames = [], [], []
    if "row_level" in args.settings:
        result = evaluate_setting(df, "row_level", row_specs, args.n_iter, args.output_dir)
        metric_frames.append(result[0]); prediction_frames.append(result[1]); tuning_frames.append(result[2])
    if "grouped" in args.settings:
        result = evaluate_setting(df, "grouped", grouped_specs, args.n_iter, args.output_dir)
        metric_frames.append(result[0]); prediction_frames.append(result[1]); tuning_frames.append(result[2])
    fold_metrics = pd.concat(metric_frames, ignore_index=True)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    tuning = pd.concat(tuning_frames, ignore_index=True)
    fold_metrics.to_csv(args.output_dir / "e3_fold_metrics.csv", index=False)
    predictions.to_csv(args.output_dir / "e3_pooled_predictions.csv", index=False)
    tuning.to_csv(args.output_dir / "e3_tuned_params.csv", index=False)
    summaries, tests, mcnemar = [], [], []
    for setting in args.settings:
        subset = fold_metrics[fold_metrics.setting.eq(setting)]
        summary = subset.groupby("method", sort=False)[list(METRICS)].agg(["mean", "std"])
        summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
        summaries.append(summary.reset_index().assign(setting=setting))
        tests.append(corrected_test(fold_metrics, setting))
        mcnemar.append(mcnemar_tests(predictions, setting))
    pd.concat(summaries, ignore_index=True).to_csv(args.output_dir / "e3_summary.csv", index=False)
    pd.concat(tests, ignore_index=True).to_csv(args.output_dir / "e3_nadeau_bengio_tests.csv", index=False)
    pd.concat(mcnemar, ignore_index=True).to_csv(args.output_dir / "e3_mcnemar_pooled.csv", index=False)
    manifest = {
        "experiment": "E3 repeated CV robustness analysis",
        "dataset_rows_after_exact_deduplication": int(len(df)),
        "dataset_sha256": hashlib.sha256(args.uci_csv.read_bytes()).hexdigest(),
        "row_level_protocol": "10 repetitions x StratifiedKFold(10), seeds=" + repr(ROW_SEEDS),
        "grouped_protocol": "5 repetitions x StratifiedGroupKFold(5), seeds=" + repr(GROUP_SEEDS),
        "inner_tuning": f"RandomizedSearchCV, five folds, macro-F1, {args.n_iter} draws per base learner per outer fold",
        "comparison": "ISS minus class-weighted reference stack",
        "inference": "Nadeau-Bengio corrected resampled t-test; exact McNemar test on pooled held-out decisions.",
    }
    (args.output_dir / "e3_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("E3 complete", flush=True)


if __name__ == "__main__":
    main()
