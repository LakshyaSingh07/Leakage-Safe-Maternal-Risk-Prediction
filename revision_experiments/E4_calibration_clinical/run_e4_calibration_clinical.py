"""E4: calibration and decision-analysis audit for maternal-risk stacking.

Internal values are out-of-fold predictions from the 452 exact-unique UCI
records.  Related-cohort values use the documented cleaning and exact-match
filtering, and must not be described as independent external validation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, confusion_matrix, roc_curve
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "E1_ablation"))
from run_e1_ablation import (  # noqa: E402
    EXTRA_MAKERS, ORDER, RAW, SEED, authors_base_makers, engineer, level_one,
    tune_base_makers, weighted_meta,
)


REF = "Reference class-weighted stack"
ISS = "ISS: tuned, engineered, six-model, conflicts removed from training"
METHODS = (REF, ISS)
THRESHOLDS = np.round(np.arange(0.05, 0.401, 0.01), 2)


def clipped_logit(probability: np.ndarray) -> np.ndarray:
    p = np.clip(probability, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def binary_calibration(y: np.ndarray, probability: np.ndarray) -> dict:
    """Brier score and logistic calibration intercept/slope for a binary event."""
    model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=2000)
    model.fit(clipped_logit(probability).reshape(-1, 1), y)
    return {
        "n": int(len(y)), "event_prevalence": float(np.mean(y)),
        "brier_score": float(brier_score_loss(y, probability)),
        "calibration_intercept": float(model.intercept_[0]),
        "calibration_slope": float(model.coef_[0, 0]),
    }


def multiclass_brier(y: np.ndarray, probability: np.ndarray) -> float:
    one_hot = np.eye(3)[y]
    return float(np.mean(np.sum((one_hot - probability) ** 2, axis=1)))


def referral_decision_curve(y: np.ndarray, probability: np.ndarray) -> pd.DataFrame:
    """Net benefit for referral of medium-or-high versus low risk."""
    n = len(y)
    prevalence = float(np.mean(y))
    rows = []
    for threshold in THRESHOLDS:
        decision = probability >= threshold
        tp = int((decision & (y == 1)).sum())
        fp = int((decision & (y == 0)).sum())
        weight = threshold / (1 - threshold)
        rows.extend([
            {"threshold": threshold, "strategy": "model", "net_benefit": tp / n - fp / n * weight,
             "true_positives": tp, "false_positives": fp},
            {"threshold": threshold, "strategy": "treat all", "net_benefit": prevalence - (1 - prevalence) * weight,
             "true_positives": int(y.sum()), "false_positives": int((y == 0).sum())},
            {"threshold": threshold, "strategy": "treat none", "net_benefit": 0.0,
             "true_positives": 0, "false_positives": 0},
        ])
    return pd.DataFrame(rows)


def specificity_80(y: np.ndarray, probability: np.ndarray) -> dict:
    """Maximum sensitivity available while specificity is at least 0.80."""
    fpr, tpr, thresholds = roc_curve(y, probability)
    specificity = 1 - fpr
    usable = np.flatnonzero(specificity >= 0.80)
    index = usable[np.argmax(tpr[usable])]
    threshold = float(thresholds[index])
    prediction = probability >= threshold
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    return {
        "threshold": threshold, "sensitivity": float(tp / (tp + fn)),
        "specificity": float(tn / (tn + fp)), "tn": int(tn), "fp": int(fp),
        "fn": int(fn), "tp": int(tp),
    }


def clean_related(path: Path, uci_full: pd.DataFrame) -> pd.DataFrame:
    related = pd.read_csv(path).rename(columns={
        "Systolic BP": "SystolicBP", "Diastolic": "DiastolicBP",
        "Body Temp": "BodyTemp", "Heart Rate": "HeartRate",
    })
    related = related.dropna(subset=RAW + ["Risk Level"])
    related = related[(related.Age >= 10) & (related.Age <= 60)]
    related = related.drop_duplicates(subset=RAW + ["Risk Level"])
    uci_profiles = set(map(tuple, uci_full[RAW].to_numpy().tolist()))
    related = related[[tuple(row) not in uci_profiles for row in related[RAW].to_numpy()]].copy()
    return related.reset_index(drop=True)


def internal_oof(df: pd.DataFrame, n_iter: int):
    x_raw = df[RAW].to_numpy(float)
    x_engineered = engineer(df).to_numpy(float)
    y = df.RiskLevel.map({name: index for index, name in enumerate(ORDER)}).to_numpy()
    conflicts = df.groupby(RAW).RiskLevel.transform("nunique").gt(1).to_numpy()
    probabilities = {method: np.full((len(df), 3), np.nan) for method in METHODS}
    started = time.time()
    outer = StratifiedKFold(10, shuffle=True, random_state=SEED)
    for fold, (train, test) in enumerate(outer.split(x_raw, y), start=1):
        keep = ~conflicts[train]
        tuned_makers, _ = tune_base_makers(x_engineered[train], y[train], n_iter)
        ref_train, ref_test = level_one(authors_base_makers(), x_raw[train], y[train], x_raw[test])
        iss_train, iss_test = level_one(
            tuned_makers + EXTRA_MAKERS, x_engineered[train][keep], y[train][keep], x_engineered[test],
        )
        probabilities[REF][test] = weighted_meta(ref_train, y[train], ref_test)
        probabilities[ISS][test] = weighted_meta(iss_train, y[train][keep], iss_test)
        print(f"internal fold {fold}/10 complete; elapsed {(time.time()-started)/60:.1f} min", flush=True)
    return y, probabilities


def related_probabilities(uci_unique: pd.DataFrame, related: pd.DataFrame, n_iter: int):
    """Fit each pipeline on all unique UCI data and predict the related cohort."""
    x_raw = uci_unique[RAW].to_numpy(float)
    x_engineered = engineer(uci_unique).to_numpy(float)
    y = uci_unique.RiskLevel.map({name: index for index, name in enumerate(ORDER)}).to_numpy()
    x_related_raw = related[RAW].to_numpy(float)
    related_engineered = engineer(related).to_numpy(float)
    conflicts = uci_unique.groupby(RAW).RiskLevel.transform("nunique").gt(1).to_numpy()
    ref_train, ref_related = level_one(authors_base_makers(), x_raw, y, x_related_raw)
    ref_prob = weighted_meta(ref_train, y, ref_related)
    keep = ~conflicts
    tuned_makers, _ = tune_base_makers(x_engineered, y, n_iter)
    iss_train, iss_related = level_one(tuned_makers + EXTRA_MAKERS, x_engineered[keep], y[keep], related_engineered)
    iss_prob = weighted_meta(iss_train, y[keep], iss_related)
    return {REF: ref_prob, ISS: iss_prob}


def make_figure(internal_y, internal_prob, related_y, related_prob, output: Path):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    colours = {REF: "#1f77b4", ISS: "#d62728"}
    for method in METHODS:
        frac, mean = calibration_curve(internal_y == 2, internal_prob[method][:, 2], n_bins=8, strategy="quantile")
        axes[0].plot(mean, frac, marker="o", label=method, color=colours[method])
        frac, mean = calibration_curve(related_y, related_prob[method][:, 2], n_bins=8, strategy="quantile")
        axes[1].plot(mean, frac, marker="o", label=method, color=colours[method])
    for axis, title in zip(axes[:2], ("Internal: P(high)", "Related cohort: P(high)")):
        axis.plot([0, 1], [0, 1], "k--", lw=1, label="Ideal")
        axis.set(xlabel="Mean predicted probability", ylabel="Observed proportion", title=title, xlim=(0, 1), ylim=(0, 1))
        axis.legend(fontsize=7)
    for method in METHODS:
        curve = referral_decision_curve((internal_y != 0).astype(int), internal_prob[method][:, 1:].sum(axis=1))
        data = curve[curve.strategy.eq("model")]
        axes[2].plot(data.threshold, data.net_benefit, label=method, color=colours[method])
    baseline = referral_decision_curve((internal_y != 0).astype(int), internal_prob[REF][:, 1:].sum(axis=1))
    for strategy, style in (("treat all", "--"), ("treat none", ":")):
        data = baseline[baseline.strategy.eq(strategy)]
        axes[2].plot(data.threshold, data.net_benefit, style, color="black", label=strategy.title())
    axes[2].set(xlabel="Referral threshold probability", ylabel="Net benefit", title="Internal decision curve: medium-or-high vs low")
    axes[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output, dpi=250, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("uci_csv", type=Path)
    parser.add_argument("related_csv", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--n-iter", type=int, default=15)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    uci_full = pd.read_csv(args.uci_csv)
    uci_unique = uci_full.drop_duplicates().reset_index(drop=True)
    y, internal_prob = internal_oof(uci_unique, args.n_iter)
    related = clean_related(args.related_csv, uci_full)
    related_y = related["Risk Level"].str.strip().str.lower().eq("high").to_numpy(int)
    related_prob = related_probabilities(uci_unique, related, args.n_iter)

    oof_rows, calibration_rows, confusion_rows, threshold_rows, dca_frames = [], [], [], [], []
    for setting, outcome_y, probability_map in (
        ("internal_oof", y, internal_prob), ("related_cohort", related_y, related_prob),
    ):
        for method, probability in probability_map.items():
            for index, (target, target_y, target_probability) in enumerate((
                ("high_vs_not_high", outcome_y == (2 if setting == "internal_oof" else 1), probability[:, 2]),
                ("medium_or_high_vs_low", outcome_y != 0, probability[:, 1:].sum(axis=1)),
            )):
                if setting == "related_cohort" and target == "medium_or_high_vs_low":
                    continue
                calibration_rows.append({
                    "setting": setting, "method": method, "target": target,
                    **binary_calibration(target_y.astype(int), target_probability),
                })
            if setting == "internal_oof":
                confusion_rows.append({
                    "setting": setting, "method": method, "confusion_matrix_rows_true_low_mid_high": json.dumps(confusion_matrix(y, probability.argmax(1), labels=[0, 1, 2]).tolist()),
                    "multiclass_brier_score": multiclass_brier(y, probability),
                })
                referral_y = (y != 0).astype(int)
                referral_probability = probability[:, 1:].sum(axis=1)
                threshold_rows.append({"setting": setting, "method": method, **specificity_80(referral_y, referral_probability)})
                dca_frames.append(referral_decision_curve(referral_y, referral_probability).assign(method=method))
            for row_index, probabilities in enumerate(probability):
                oof_rows.append({
                    "setting": setting, "method": method, "source_row_index": row_index,
                    "true_label": int(outcome_y[row_index]), "p_low": probabilities[0], "p_mid": probabilities[1], "p_high": probabilities[2],
                    "predicted_label": int(probabilities.argmax()),
                })
    pd.DataFrame(oof_rows).to_csv(args.output_dir / "e4_probabilities.csv", index=False)
    pd.DataFrame(calibration_rows).to_csv(args.output_dir / "e4_calibration.csv", index=False)
    pd.DataFrame(confusion_rows).to_csv(args.output_dir / "e4_confusion_matrices.csv", index=False)
    pd.DataFrame(threshold_rows).to_csv(args.output_dir / "e4_sensitivity_at_80_specificity.csv", index=False)
    pd.concat(dca_frames, ignore_index=True).to_csv(args.output_dir / "e4_decision_curve.csv", index=False)
    make_figure(y, internal_prob, related_y, related_prob, args.output_dir / "e4_calibration_and_decision_curves.png")
    manifest = {
        "experiment": "E4 calibration and clinical-decision audit",
        "internal_protocol": "10-fold stratified out-of-fold predictions on 452 exact-unique UCI rows",
        "related_cohort_protocol": "All cleaned related-cohort records after exact UCI profile removal; not independent external validation",
        "related_cohort_rows": int(len(related)), "internal_rows": int(len(uci_unique)),
        "thresholds": "0.05 to 0.40 in 0.01 increments", "fixed_specificity": 0.80,
        "uci_sha256": hashlib.sha256(args.uci_csv.read_bytes()).hexdigest(),
    }
    (args.output_dir / "e4_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("E4 complete", flush=True)


if __name__ == "__main__":
    main()
