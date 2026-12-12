"""E5: SHAP background sensitivity, faithfulness, and related-cohort near-duplicates.

The explanation analyses use the pre-selection class-weighted reference stack
that underlies the manuscript's explanation cards.  Exact interventional SHAP
values target P(high) and use all 2^6 feature coalitions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy.stats import wilcoxon
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "E1_ablation"))
from run_e1_ablation import EXTRA_MAKERS, ORDER, RAW, SEED, engineer, level_one, tune_base_makers, weighted_meta  # noqa: E402


FEATURES = RAW
TOLERANCE = np.array([1.0, 2.0, 2.0, 1.0, 1.0, 2.0])  # years, BP mmHg, BP mmHg, mmol/L, deg F, bpm
ABNORMAL = {
    "Age": lambda x: (x < 20) | (x >= 35),
    "SystolicBP": lambda x: x >= 140,
    "DiastolicBP": lambda x: x >= 90,
    "BS": lambda x: x >= 7.8,
    "BodyTemp": lambda x: x >= 100.4,
    "HeartRate": lambda x: x > 100,
}


def clinically_normal(df: pd.DataFrame) -> pd.DataFrame:
    return df[
        df.Age.between(20, 34)
        & (df.SystolicBP < 120) & (df.DiastolicBP < 80)
        & (df.BS < 7.8) & (df.BodyTemp < 100.4) & (df.HeartRate <= 100)
    ].copy()


def exact_shap(model, background: np.ndarray, x: np.ndarray) -> np.ndarray:
    masker = shap.maskers.Independent(background, max_samples=len(background))
    explainer = shap.explainers.Exact(lambda data: model.predict_proba(np.asarray(data))[:, 2], masker)
    return np.asarray(explainer(x).values)


def safety_statistics(x: np.ndarray, y: np.ndarray, prediction: np.ndarray, shap_values: np.ndarray, background_name: str):
    abnormal = {feature: ABNORMAL[feature](x[:, index]) for index, feature in enumerate(FEATURES)}
    top3 = np.argsort(-np.abs(shap_values), axis=1)[:, :3]
    changed_by_card = np.zeros(len(x), dtype=bool)
    changed_lines = 0
    rows = []
    feature_rows = []
    for record in range(len(x)):
        for feature_index in top3[record]:
            feature = FEATURES[feature_index]
            changed = bool(abnormal[feature][record] and shap_values[record, feature_index] <= 0)
            changed_by_card[record] |= changed
            changed_lines += int(changed)
            rows.append({
                "background": background_name, "record": record, "feature": feature,
                "feature_value": float(x[record, feature_index]), "shap_high": float(shap_values[record, feature_index]),
                "is_abnormal": bool(abnormal[feature][record]), "top3_feature": True, "rule_changed_line": changed,
            })
    for feature_index, feature in enumerate(FEATURES):
        mask = abnormal[feature]
        feature_rows.append({
            "background": background_name, "feature": feature, "abnormal_readings": int(mask.sum()),
            "abnormal_pushes_high_share": float(np.mean(shap_values[mask, feature_index] > 0)) if mask.any() else np.nan,
            "mean_shap_abnormal": float(np.mean(shap_values[mask, feature_index])) if mask.any() else np.nan,
        })
    changed_count = int(changed_by_card.sum())
    return {
        "background": background_name, "background_records": None, "cards": int(len(x)),
        "changed_cards": changed_count, "changed_card_share": float(changed_by_card.mean()),
        "changed_lines": int(changed_lines), "total_explanation_lines": int(3 * len(x)),
        "misclassified_changed_cards": int((prediction[changed_by_card] != y[changed_by_card]).sum()),
        "misclassification_rate_changed_cards": float(np.mean(prediction[changed_by_card] != y[changed_by_card])) if changed_count else np.nan,
        "pooled_abnormal_pushes_high_share": float(np.mean(np.concatenate([
            shap_values[ABNORMAL[feature](x[:, index]), index] > 0 for index, feature in enumerate(FEATURES)
        ]))),
    }, rows, feature_rows


def masked_means(model, x: np.ndarray, sets: list[tuple[int, list[int]]], background: np.ndarray) -> np.ndarray:
    """Mask selected features with every background row, returning mean P(high)."""
    count = len(sets)
    b = len(background)
    result = np.empty(count)
    chunk = 150  # controls memory when 50 random draws are used
    for start in range(0, count, chunk):
        part = sets[start:start + chunk]
        masked = np.repeat(x[[record for record, _ in part]], b, axis=0)
        for offset, (_, features) in enumerate(part):
            masked[offset * b:(offset + 1) * b, features] = background[:, features]
        result[start:start + len(part)] = model.predict_proba(masked)[:, 2].reshape(len(part), b).mean(axis=1)
    return result


def faithfulness(model, x: np.ndarray, probabilities: np.ndarray, shap_values: np.ndarray, background: np.ndarray):
    rng = np.random.default_rng(SEED)
    summary, draws = [], []
    for k in (1, 2, 3):
        sets = []
        for record in range(len(x)):
            sets.append((record, list(np.argsort(-np.abs(shap_values[record]))[:k])))
            sets.extend((record, list(rng.choice(len(FEATURES), k, replace=False))) for _ in range(50))
        masked = masked_means(model, x, sets, background).reshape(len(x), 51)
        top_change = np.abs(probabilities - masked[:, 0])
        random_changes = np.abs(probabilities[:, None] - masked[:, 1:])
        random_mean = random_changes.mean(axis=1)
        p_value = float(wilcoxon(top_change, random_mean).pvalue) if not np.allclose(top_change, random_mean) else 1.0
        summary.append({
            "masked_top_k": k, "random_draws_per_record": 50,
            "top_mean_abs_change": float(top_change.mean()), "top_sd_abs_change": float(top_change.std(ddof=1)),
            "random_mean_abs_change": float(random_changes.mean()), "random_sd_abs_change": float(random_changes.std(ddof=1)),
            "random_change_p025": float(np.quantile(random_changes, .025)), "random_change_median": float(np.median(random_changes)),
            "random_change_p975": float(np.quantile(random_changes, .975)),
            "records_top_exceeds_random_mean": float(np.mean(top_change > random_mean)), "wilcoxon_p": p_value,
        })
        for record in range(len(x)):
            for draw, value in enumerate(random_changes[record], start=1):
                draws.append({"masked_top_k": k, "record": record, "random_draw": draw,
                              "top_abs_change": top_change[record], "random_abs_change": value})
    return pd.DataFrame(summary), pd.DataFrame(draws)


def related_clean(path: Path, uci_full: pd.DataFrame) -> pd.DataFrame:
    related = pd.read_csv(path).rename(columns={"Systolic BP": "SystolicBP", "Diastolic": "DiastolicBP", "Body Temp": "BodyTemp", "Heart Rate": "HeartRate"})
    related = related.dropna(subset=FEATURES + ["Risk Level"])
    related = related[(related.Age >= 10) & (related.Age <= 60)].drop_duplicates(subset=FEATURES + ["Risk Level"])
    exact_profiles = set(map(tuple, uci_full[FEATURES].to_numpy().tolist()))
    return related[[tuple(row) not in exact_profiles for row in related[FEATURES].to_numpy()]].reset_index(drop=True)


def near_duplicate_mask(related_x: np.ndarray, uci_x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    nearest = np.empty(len(related_x), dtype=float)
    mask = np.zeros(len(related_x), dtype=bool)
    for start in range(0, len(related_x), 100):
        block = related_x[start:start + 100]
        scaled = np.abs(block[:, None, :] - uci_x[None, :, :]) / TOLERANCE
        nearest[start:start + len(block)] = scaled.max(axis=2).min(axis=1)
        mask[start:start + len(block)] = (scaled <= 1).all(axis=2).any(axis=1)
    return mask, nearest


def external_metrics(y: np.ndarray, probability: np.ndarray) -> dict:
    predicted_high = probability.argmax(axis=1).eq(2) if isinstance(probability, pd.Series) else (probability.argmax(axis=1) == 2)
    tn, fp, fn, tp = confusion_matrix(y, predicted_high, labels=[0, 1]).ravel()
    return {
        "n": int(len(y)), "auc_p_high": float(roc_auc_score(y, probability[:, 2])),
        "accuracy": float(accuracy_score(y, predicted_high)), "high_sensitivity": float(recall_score(y, predicted_high, zero_division=0)),
        "high_precision": float(precision_score(y, predicted_high, zero_division=0)), "specificity": float(tn / (tn + fp)),
        "f1_high": float(f1_score(y, predicted_high, zero_division=0)), "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def iss_related_probabilities(uci_unique: pd.DataFrame, related: pd.DataFrame, n_iter: int) -> np.ndarray:
    x = engineer(uci_unique).to_numpy(float)
    y = uci_unique.RiskLevel.map({name: index for index, name in enumerate(ORDER)}).to_numpy()
    conflict = uci_unique.groupby(FEATURES).RiskLevel.transform("nunique").gt(1).to_numpy()
    keep = ~conflict
    makers, _ = tune_base_makers(x, y, n_iter)
    z_train, z_related = level_one(makers + EXTRA_MAKERS, x[keep], y[keep], engineer(related).to_numpy(float))
    return weighted_meta(z_train, y[keep], z_related)


def make_figure(summary: pd.DataFrame, feature_summary: pd.DataFrame, output: Path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    order = summary.background.tolist()
    axes[0].bar(order, summary.pooled_abnormal_pushes_high_share, color="#4472c4")
    axes[0].set(ylabel="Share of abnormal readings with SHAP > 0", ylim=(0, 1), title="SHAP background sensitivity")
    axes[0].tick_params(axis="x", rotation=25)
    axes[1].bar(order, summary.changed_card_share, color="#c55a11")
    axes[1].set(ylabel="Share of cards changed by safety rule", ylim=(0, 1), title="Safety-rule sensitivity")
    axes[1].tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(output, dpi=250, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("uci_csv", type=Path)
    parser.add_argument("related_csv", type=Path)
    parser.add_argument("reference_model", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--n-iter", type=int, default=15)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    warnings.filterwarnings("ignore")
    uci_full = pd.read_csv(args.uci_csv)
    uci = uci_full.drop_duplicates().reset_index(drop=True)
    x = uci[FEATURES].to_numpy(float)
    y = uci.RiskLevel.map({name: index for index, name in enumerate(ORDER)}).to_numpy()
    model = joblib.load(args.reference_model)
    probabilities = model.predict_proba(x)[:, 2]
    prediction = model.predict_proba(x).argmax(axis=1)
    normal = clinically_normal(uci)
    backgrounds = {
        "sample_50": shap.sample(x, 50, random_state=SEED),
        "sample_100": shap.sample(x, 100, random_state=SEED),
        "all_452": x,
        f"clinically_normal_{len(normal)}": normal[FEATURES].to_numpy(float),
    }
    summary_rows, safety_rows, feature_rows = [], [], []
    shap_for_faithfulness = None
    started = time.time()
    for name, background in backgrounds.items():
        values = exact_shap(model, background, x)
        np.save(args.output_dir / f"e5_shap_{name}.npy", values)
        summary, lines, features = safety_statistics(x, y, prediction, values, name)
        summary["background_records"] = int(len(background))
        summary_rows.append(summary); safety_rows.extend(lines); feature_rows.extend(features)
        if name == "sample_50":
            shap_for_faithfulness = values
        print(f"SHAP background {name} complete; elapsed {(time.time()-started)/60:.1f} min", flush=True)
    summary = pd.DataFrame(summary_rows)
    feature_summary = pd.DataFrame(feature_rows)
    summary.to_csv(args.output_dir / "e5_background_summary.csv", index=False)
    pd.DataFrame(safety_rows).to_csv(args.output_dir / "e5_safety_rule_lines.csv", index=False)
    feature_summary.to_csv(args.output_dir / "e5_background_feature_rates.csv", index=False)
    faith_summary, faith_draws = faithfulness(model, x, probabilities, shap_for_faithfulness, backgrounds["sample_50"])
    faith_summary.to_csv(args.output_dir / "e5_faithfulness_summary.csv", index=False)
    faith_draws.to_csv(args.output_dir / "e5_faithfulness_random_draws.csv", index=False)
    print(f"Faithfulness complete; elapsed {(time.time()-started)/60:.1f} min", flush=True)

    related = related_clean(args.related_csv, uci_full)
    near, nearest_scaled = near_duplicate_mask(related[FEATURES].to_numpy(float), uci_full[FEATURES].to_numpy(float))
    related["near_duplicate_within_tolerance"] = near
    related["nearest_max_scaled_difference"] = nearest_scaled
    reference_probability = model.predict_proba(related[FEATURES].to_numpy(float))
    iss_probability = iss_related_probabilities(uci, related, args.n_iter)
    external_rows = []
    binary_y = related["Risk Level"].str.strip().str.lower().eq("high").to_numpy(int)
    for method, probability in (("reference_stack", reference_probability), ("iss", iss_probability)):
        for subset_name, subset in (("all_cleaned_related", np.ones(len(related), dtype=bool)), ("after_near_duplicate_removal", ~near)):
            external_rows.append({"method": method, "subset": subset_name, "near_duplicates_removed": int(near.sum()),
                                  **external_metrics(binary_y[subset], probability[subset])})
    related.to_csv(args.output_dir / "e5_related_near_duplicate_records.csv", index=False)
    pd.DataFrame(external_rows).to_csv(args.output_dir / "e5_related_near_duplicate_sensitivity.csv", index=False)
    make_figure(summary, feature_summary, args.output_dir / "e5_background_sensitivity.png")
    manifest = {
        "experiment": "E5 SHAP background sensitivity and related-cohort near-duplicate audit",
        "reference_model": str(args.reference_model), "exact_shap": "P(high), six features, all 64 coalitions",
        "backgrounds": {name: int(len(data)) for name, data in backgrounds.items()},
        "faithfulness": "Top-k features compared with 50 random draws per record; sample_50 background.",
        "near_duplicate_tolerances": dict(zip(FEATURES, TOLERANCE.tolist())),
        "related_cohort_language": "related cohort only; not independent external validation",
        "uci_sha256": hashlib.sha256(args.uci_csv.read_bytes()).hexdigest(),
    }
    (args.output_dir / "e5_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("E5 complete", flush=True)


if __name__ == "__main__":
    main()
