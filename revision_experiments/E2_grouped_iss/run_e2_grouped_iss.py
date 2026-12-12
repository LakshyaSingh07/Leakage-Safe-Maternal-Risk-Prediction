"""E2: profile-grouped validation of the reference and internally selected stacks."""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold

HERE = Path(__file__).resolve().parents[1] / "E1_ablation"
sys.path.insert(0, str(HERE))
from run_e1_ablation import (  # noqa: E402
    EXTRA_MAKERS, ORDER, RAW, SEED, SPACES, authors_base_makers, engineer, metrics, weighted_meta,
)


def grouped_tune(x, y, groups, n_iter):
    makers, result = [], {}
    inner = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
    cv = list(inner.split(x, y, groups))
    for name, (make, space) in SPACES.items():
        search = RandomizedSearchCV(make(), space, n_iter=n_iter, scoring="f1_macro", random_state=SEED, cv=cv, n_jobs=1)
        search.fit(x, y)
        result[name] = search.best_params_
        makers.append(lambda p=search.best_params_, factory=make: factory().set_params(**p))
    return makers, result


def grouped_level_one(makers, x_train, y_train, group_train, x_test):
    inner = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
    z_train = np.zeros((len(x_train), 3 * len(makers)))
    z_test = np.zeros((len(x_test), 3 * len(makers)))
    for j, make in enumerate(makers):
        for a, b in inner.split(x_train, y_train, group_train):
            z_train[b, 3*j:3*j+3] = make().fit(x_train[a], y_train[a]).predict_proba(x_train[b])
        z_test[:, 3*j:3*j+3] = make().fit(x_train, y_train).predict_proba(x_test)
    return z_train, z_test


def profile_ids(x):
    return pd.factorize(pd.Series([tuple(row) for row in x]))[0]


def run_setting(df, label, split_specs, n_iter, out):
    x_raw = df[RAW].to_numpy(float)
    x_eng = engineer(df).to_numpy(float)
    y = df["RiskLevel"].map({name: i for i, name in enumerate(ORDER)}).to_numpy()
    groups = profile_ids(x_raw)
    # A conflict is a vital-sign profile carrying more than one assigned label.
    conflict = df.groupby(RAW)["RiskLevel"].transform("nunique").gt(1).to_numpy()
    rows, tuned = [], []
    started = time.time()
    for ordinal, (seed, train, test) in enumerate(split_specs, start=1):
        assert not set(groups[train]) & set(groups[test])
        keep = ~conflict[train]  # only outer-training rows are removed
        tuned_makers, params = grouped_tune(x_eng[train], y[train], groups[train], n_iter)
        tuned.append({"setting": label, "fold": ordinal, "split_seed": seed, "train_rows": int(len(train)),
                      "kept_training_rows": int(keep.sum()), **{name: json.dumps(value, default=float) for name, value in params.items()}})
        z_w_train, z_w_test = grouped_level_one(authors_base_makers(), x_raw[train], y[train], groups[train], x_raw[test])
        z_iss_train, z_iss_test = grouped_level_one(tuned_makers + EXTRA_MAKERS, x_eng[train][keep], y[train][keep], groups[train][keep], x_eng[test])
        predictions = {
            "Reference stack (grouped)": weighted_meta(z_w_train, y[train], z_w_test),
            "ISS (grouped; conflicts removed from training only)": weighted_meta(z_iss_train, y[train][keep], z_iss_test),
        }
        for method, prob in predictions.items():
            rows.append({"setting": label, "split_seed": seed, "fold": ordinal, "method": method,
                         "train_rows": int(len(train) if method.startswith("Reference") else keep.sum()), **metrics(y[test], prob)})
        print(f"{label} fold {ordinal}/{len(split_specs)} complete; elapsed {(time.time()-started)/60:.1f} min", flush=True)
    fold = pd.DataFrame(rows)
    fold.to_csv(out / f"e2_{label}_fold_metrics.csv", index=False)
    metric_columns = ["accuracy", "macro_f1", "macro_auc", "log_loss",
                      "low_recall", "mid_recall", "high_recall"]
    summary = fold.groupby("method", sort=False)[metric_columns].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(out / f"e2_{label}_summary.csv", index=False)
    pd.DataFrame(tuned).to_csv(out / f"e2_{label}_tuned_params.csv", index=False)
    return {"setting": label, "n_records": int(len(df)), "n_folds": len(split_specs), "conflicting_rows": int(conflict.sum()), "summary": summary.to_dict("records")}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("uci_csv", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--n-iter", type=int, default=15)
    parser.add_argument("--settings", nargs="+", choices=["unique", "garg"],
                        default=["unique", "garg"],
                        help="Which evaluation setting(s) to run.")
    args = parser.parse_args(); args.output_dir.mkdir(parents=True, exist_ok=True)
    full = pd.read_csv(args.uci_csv)
    unique = full.drop_duplicates().reset_index(drop=True)
    x_unique = unique[RAW].to_numpy(float); y_unique = unique["RiskLevel"].map({name:i for i,name in enumerate(ORDER)}).to_numpy(); g_unique = profile_ids(x_unique)
    unique_splits = [(SEED, tr, te) for tr, te in StratifiedGroupKFold(10, shuffle=True, random_state=SEED).split(x_unique, y_unique, g_unique)]
    x_full = full[RAW].to_numpy(float); y_full = full["RiskLevel"].map({name:i for i,name in enumerate(ORDER)}).to_numpy(); g_full = profile_ids(x_full)
    garg_splits = []
    for seed in (7, 21, 42):
        garg_splits.extend((seed, tr, te) for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(x_full, y_full, g_full))
    report = {"experiment": "E2 selected stack under profile-grouped CV", "seed": SEED,
              "protocol": "Grouped outer and inner folds; conflicts removed from ISS outer-training folds only.",
              "n_random_search_iterations": args.n_iter, "results": []}
    if "unique" in args.settings:
        report["results"].append(run_setting(unique, "unique", unique_splits, args.n_iter, args.output_dir))
    if "garg" in args.settings:
        report["results"].append(run_setting(full, "garg", garg_splits, args.n_iter, args.output_dir))
    (args.output_dir / "e2_manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("E2 complete", flush=True)


if __name__ == "__main__":
    main()
