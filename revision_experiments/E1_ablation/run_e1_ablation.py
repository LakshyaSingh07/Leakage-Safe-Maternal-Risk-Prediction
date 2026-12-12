"""E1: controlled ablation for the maternal-risk reproduction study.

This runner is intentionally separate from the original analysis scripts.  It
does not overwrite prior results.  Every row uses the same leakage-safe outer
10-fold split of the 452 exact-unique UCI records.  Hyperparameter tuning is
performed inside each outer-training fold only.

The rows isolate the changes requested in the faculty re-review:
  * nested tuning of the original three base learners;
  * engineered vital-sign features;
  * a six-model stack;
  * sigmoid calibration of the meta-learner;
  * removal of conflicting vital-sign profiles from training folds only; and
  * the complete internally selected stack (ISS).

Usage:
  python -I run_e1_ablation.py <uci_csv> <output_dir> [--n-iter 15]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
import warnings
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.stats import loguniform, randint, uniform
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss, recall_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

SEED = 11
RAW = ["Age", "SystolicBP", "DiastolicBP", "BS", "BodyTemp", "HeartRate"]
ORDER = ["low risk", "mid risk", "high risk"]


def engineer(d: pd.DataFrame) -> pd.DataFrame:
    """Return the pre-specified engineered vital-sign feature set."""
    e = d[RAW].copy()
    e["PulsePressure"] = d.SystolicBP - d.DiastolicBP
    e["MAP"] = d.DiastolicBP + (d.SystolicBP - d.DiastolicBP) / 3
    e["Hypertension"] = ((d.SystolicBP >= 140) | (d.DiastolicBP >= 90)).astype(int)
    e["HighSugar"] = (d.BS >= 7.8).astype(int)
    e["Fever"] = (d.BodyTemp >= 100.4).astype(int)
    e["Tachycardia"] = (d.HeartRate > 100).astype(int)
    e["AgeUnder20"] = (d.Age < 20).astype(int)
    e["Age35plus"] = (d.Age >= 35).astype(int)
    return e


def authors_base_makers():
    """Three base learners and settings used for the reproduction reference stack."""
    return [
        lambda: CatBoostClassifier(
            iterations=1111, learning_rate=0.02778, depth=10,
            loss_function="MultiClass", verbose=False, random_state=SEED, thread_count=4,
        ),
        lambda: XGBClassifier(max_depth=10, random_state=SEED, n_jobs=4, eval_metric="mlogloss"),
        lambda: RandomForestClassifier(
            n_estimators=205, max_leaf_nodes=8, max_features="sqrt", max_depth=14,
            random_state=SEED, n_jobs=4,
        ),
    ]


EXTRA_MAKERS = [
    lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, random_state=SEED)),
    lambda: make_pipeline(StandardScaler(), SVC(probability=True, random_state=SEED)),
    lambda: ExtraTreesClassifier(n_estimators=400, min_samples_leaf=2, random_state=SEED, n_jobs=4),
]

SPACES = {
    "cat": (
        lambda: CatBoostClassifier(loss_function="MultiClass", verbose=False, random_state=SEED, thread_count=4),
        {"depth": randint(3, 7), "learning_rate": loguniform(0.02, 0.2), "iterations": randint(200, 700),
         "l2_leaf_reg": loguniform(1, 20)},
    ),
    "xgb": (
        lambda: XGBClassifier(random_state=SEED, n_jobs=4, eval_metric="mlogloss"),
        {"max_depth": randint(2, 7), "learning_rate": loguniform(0.02, 0.3), "n_estimators": randint(100, 600),
         "min_child_weight": randint(1, 8), "subsample": uniform(0.6, 0.4),
         "colsample_bytree": uniform(0.6, 0.4), "reg_lambda": loguniform(0.5, 20)},
    ),
    "rf": (
        lambda: RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=4),
        {"max_depth": randint(3, 15), "min_samples_leaf": randint(1, 10), "max_features": ["sqrt", "log2", None]},
    ),
}


def tune_base_makers(x_train: np.ndarray, y_train: np.ndarray, n_iter: int):
    makers, params = [], {}
    for name, (make, space) in SPACES.items():
        search = RandomizedSearchCV(
            make(), space, n_iter=n_iter, scoring="f1_macro", random_state=SEED,
            cv=StratifiedKFold(5, shuffle=True, random_state=SEED), n_jobs=1,
        )
        search.fit(x_train, y_train)
        params[name] = search.best_params_
        makers.append(lambda p=search.best_params_, factory=make: factory().set_params(**p))
    return makers, params


def level_one(makers, x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray):
    """Generate leak-free meta-features and test probabilities for one outer fold."""
    inner = StratifiedKFold(5, shuffle=True, random_state=SEED)
    z_train = np.zeros((len(x_train), 3 * len(makers)))
    z_test = np.zeros((len(x_test), 3 * len(makers)))
    for j, make in enumerate(makers):
        for a, b in inner.split(x_train, y_train):
            z_train[b, 3 * j:3 * j + 3] = make().fit(x_train[a], y_train[a]).predict_proba(x_train[b])
        z_test[:, 3 * j:3 * j + 3] = make().fit(x_train, y_train).predict_proba(x_test)
    return z_train, z_test


def weighted_meta(z_train: np.ndarray, y_train: np.ndarray, z_test: np.ndarray) -> np.ndarray:
    return LogisticRegression(max_iter=5000, class_weight="balanced", random_state=SEED).fit(z_train, y_train).predict_proba(z_test)


def calibrated_meta(z_train: np.ndarray, y_train: np.ndarray, z_test: np.ndarray) -> np.ndarray:
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    model = CalibratedClassifierCV(
        LogisticRegression(max_iter=5000, class_weight="balanced", random_state=SEED),
        method="sigmoid", cv=cv,
    )
    return model.fit(z_train, y_train).predict_proba(z_test)


def metrics(y_true: np.ndarray, prob: np.ndarray) -> dict[str, float]:
    pred = prob.argmax(axis=1)
    recalls = recall_score(y_true, pred, labels=[0, 1, 2], average=None, zero_division=0)
    return {
        "accuracy": accuracy_score(y_true, pred),
        "macro_f1": f1_score(y_true, pred, average="macro"),
        "macro_auc": roc_auc_score(y_true, prob, multi_class="ovr"),
        "log_loss": log_loss(y_true, prob, labels=[0, 1, 2]),
        "low_recall": recalls[0],
        "mid_recall": recalls[1],
        "high_recall": recalls[2],
    }


def cache_features(cache, key, makers, x_train, y_train, x_test):
    if key not in cache:
        cache[key] = level_one(makers, x_train, y_train, x_test)
    return cache[key]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("uci_csv", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--n-iter", type=int, default=15)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.uci_csv).drop_duplicates().reset_index(drop=True)
    if set(RAW + ["RiskLevel"]) - set(df.columns):
        raise ValueError("The supplied dataset does not contain the expected UCI columns.")
    y = df["RiskLevel"].map({name: i for i, name in enumerate(ORDER)}).to_numpy()
    x_raw = df[RAW].to_numpy(dtype=float)
    x_engineered = engineer(df).to_numpy(dtype=float)
    conflict = df.duplicated(subset=RAW, keep=False).to_numpy()

    all_rows, parameter_rows = [], []
    outer = StratifiedKFold(10, shuffle=True, random_state=SEED)
    started = time.time()
    for fold, (train_index, test_index) in enumerate(outer.split(x_raw, y), start=1):
        y_train, y_test = y[train_index], y[test_index]
        raw_train, raw_test = x_raw[train_index], x_raw[test_index]
        eng_train, eng_test = x_engineered[train_index], x_engineered[test_index]
        keep = ~conflict[train_index]  # training only; every held-out record remains in the test fold
        cache = {}

        tuned_raw, raw_params = tune_base_makers(raw_train, y_train, args.n_iter)
        tuned_eng, eng_params = tune_base_makers(eng_train, y_train, args.n_iter)
        parameter_rows.extend([
            {"fold": fold, "feature_set": "raw", **{k: json.dumps(v, default=float) for k, v in raw_params.items()}},
            {"fold": fold, "feature_set": "engineered", **{k: json.dumps(v, default=float) for k, v in eng_params.items()}},
        ])

        authors = authors_base_makers()
        variants = {}
        z_ref = cache_features(cache, "authors_raw_3", authors, raw_train, y_train, raw_test)
        variants["Reference stack: authors settings, raw"] = weighted_meta(z_ref[0], y_train, z_ref[1])

        z_tuned_raw = cache_features(cache, "tuned_raw_3", tuned_raw, raw_train, y_train, raw_test)
        variants["Nested tuning only: original 3 learners, raw"] = weighted_meta(z_tuned_raw[0], y_train, z_tuned_raw[1])

        z_auth_eng = cache_features(cache, "authors_engineered_3", authors, eng_train, y_train, eng_test)
        variants["Engineered features only: authors 3 learners"] = weighted_meta(z_auth_eng[0], y_train, z_auth_eng[1])

        z_auth_six = cache_features(cache, "authors_raw_6", authors + EXTRA_MAKERS, raw_train, y_train, raw_test)
        variants["Six-model stack only: authors settings, raw"] = weighted_meta(z_auth_six[0], y_train, z_auth_six[1])

        variants["Sigmoid calibration only: reference stack"] = calibrated_meta(z_ref[0], y_train, z_ref[1])

        z_auth_conflict = cache_features(
            cache, "authors_raw_3_conflicts_removed", authors, raw_train[keep], y_train[keep], raw_test,
        )
        variants["Conflict removal only: authors 3 learners, raw"] = weighted_meta(z_auth_conflict[0], y_train[keep], z_auth_conflict[1])

        z_tuned_eng = cache_features(cache, "tuned_engineered_3", tuned_eng, eng_train, y_train, eng_test)
        variants["Sequential: nested tuning + engineered features"] = weighted_meta(z_tuned_eng[0], y_train, z_tuned_eng[1])

        z_tuned_eng_six = cache_features(cache, "tuned_engineered_6", tuned_eng + EXTRA_MAKERS, eng_train, y_train, eng_test)
        variants["Sequential: tuning + engineered features + 6 models"] = weighted_meta(z_tuned_eng_six[0], y_train, z_tuned_eng_six[1])

        z_iss = cache_features(
            cache, "iss", tuned_eng + EXTRA_MAKERS, eng_train[keep], y_train[keep], eng_test,
        )
        variants["ISS: tuning + engineered + 6 models + conflict removal"] = weighted_meta(z_iss[0], y_train[keep], z_iss[1])

        for name, prob in variants.items():
            all_rows.append({"fold": fold, "method": name, "train_rows": int(len(y_train) if "conflict removal" not in name and not name.startswith("ISS") else keep.sum()), **metrics(y_test, prob)})
        print(f"fold {fold}/10 complete; elapsed {(time.time() - started) / 60:.1f} min", flush=True)

    fold_metrics = pd.DataFrame(all_rows)
    fold_metrics.to_csv(args.output_dir / "e1_fold_metrics.csv", index=False)
    summary = fold_metrics.groupby("method", sort=False).agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary = summary.drop(columns=[column for column in summary.columns if column.startswith("fold_")]).reset_index()
    summary.to_csv(args.output_dir / "e1_summary.csv", index=False)
    pd.DataFrame(parameter_rows).to_csv(args.output_dir / "e1_tuned_params_per_fold.csv", index=False)

    manifest = {
        "experiment": "E1 controlled ablation",
        "seed": SEED,
        "outer_cv": "StratifiedKFold(n_splits=10, shuffle=True, random_state=11)",
        "inner_cv": "StratifiedKFold(n_splits=5, shuffle=True, random_state=11)",
        "n_random_search_iterations": args.n_iter,
        "dataset_rows_after_exact_deduplication": int(len(df)),
        "conflicting_label_rows": int(conflict.sum()),
        "conflict_handling": "Removed from outer-training folds only; all held-out test records retained.",
        "dataset_sha256": hashlib.sha256(args.uci_csv.read_bytes()).hexdigest(),
        "python": sys.version,
        "platform": platform.platform(),
        "packages": {package: version(package) for package in ["numpy", "pandas", "scipy", "scikit-learn", "xgboost", "catboost", "shap", "statsmodels"]},
        "methods": list(summary["method"]),
    }
    (args.output_dir / "e1_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("\n" + summary[["method", "accuracy_mean", "macro_f1_mean", "macro_auc_mean", "mid_recall_mean", "high_recall_mean"]].round(4).to_string(index=False))
    print(f"\nOutputs written to: {args.output_dir}")


if __name__ == "__main__":
    main()
