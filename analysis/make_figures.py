"""Figures for the Malde et al. (2025) reproduction report.

Usage: python -I make_figures.py <results_dir>
Paper values are copied from Tables 2-4 of Malde et al., Future Internet 2025, 17, 190.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

res = sys.argv[1]
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"   # validated palette slots 1-3
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans"], "font.size": 9,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 10,
    "axes.titleweight": "bold", "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "legend.frameon": False, "legend.fontsize": 8.5, "savefig.dpi": 200,
})

PAPER = {  # accuracy (%) - Table 2 (random) and Table 3 (stratified)
    "random": {"Logistic regression / naive Bayes": 57.6, "SVM": 59.6, "Gradient boosting": 73.9, "Decision tree": 80.3,
               "Random forest": 81.3, "XGBoost": 84.2, "CatBoost": 84.7},
    "stratified": {"Logistic regression / naive Bayes": 65.5, "SVM": 61.5, "Gradient boosting": 81.3, "Decision tree": 85.7,
                   "Random forest": 85.7, "XGBoost": 86.7, "CatBoost": 84.7, "Ensemble": 87.2},
}
PAPER_ENSEMBLE_F1 = {"high risk": 0.91, "low risk": 0.89, "mid risk": 0.82}  # Table 4
OURS_NAME = {"Logistic regression / naive Bayes": "Gaussian naive Bayes", "SVM": "SVM", "Gradient boosting": "Gradient boosting",
             "Decision tree": "Decision tree", "Random forest": "Random forest (paper text: 179 trees, log2)",
             "XGBoost": "XGBoost", "CatBoost": "CatBoost", "Ensemble": "Weighted ensemble (authors)"}
ORIG, DEDUP = "original (1,014 rows)", "de-duplicated (452 rows)"

a = pd.read_csv(os.path.join(res, "partA_single_split.csv"))
cvf = pd.read_csv(os.path.join(res, "partB_cv_folds.csv"))
cvs = pd.read_csv(os.path.join(res, "partB_cv_summary.csv"))


def save(fig, name):
    fig.savefig(os.path.join(res, name), bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


def acc(data, split, model):
    d = a[(a.data == data) & (a.split == split) & (a.model == OURS_NAME[model])]
    return float(d.accuracy.iloc[0]) * 100


# ---- Fig 1: paper vs reproduced vs de-duplicated, single split (random | stratified) ----
fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.6), sharey=True, gridspec_kw={"width_ratios": [7, 8]})
for ax, split in zip(axes, ["random", "stratified"]):
    models = list(PAPER[split])
    x = np.arange(len(models))
    w = 0.26
    vals = [[PAPER[split][m] for m in models], [acc(ORIG, split, m) for m in models], [acc(DEDUP, split, m) for m in models]]
    for k, (v, color, lab) in enumerate(zip(vals, [BLUE, ORANGE, AQUA], ["Paper (reported)", "Authors' code / our re-run (original data)", "Re-run without duplicates"])):
        bars = ax.bar(x + (k - 1) * (w + 0.02), v, w, color=color, label=lab)
    for i in range(len(models)):
        ax.text(x[i] + (w + 0.02), vals[2][i] + 1, f"{vals[2][i]:.0f}", ha="center", fontsize=6.5, color=INK2)
    ax.set_xticks(x, [m.replace(" / ", "/\n").replace("Logistic regression", "LR").replace("Gradient boosting", "Grad.\nboosting").replace("Decision tree", "Decision\ntree").replace("Random forest", "Random\nforest") for m in models], fontsize=7, rotation=35, ha="right", rotation_mode="anchor")
    ax.set_ylim(0, 100)
    ax.set_title(f"{split.capitalize()} 80/20 split" + (" (paper Table 2)" if split == "random" else " (paper Tables 3-4)"))
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("Test accuracy (%)")
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.05))
fig.tight_layout(rect=(0, 0.05, 1, 1))
save(fig, "fig1_paper_vs_reproduced.png")

# ---- Fig 2: 10-fold CV accuracy (paper Fig. 4), original vs de-duplicated ----
order = ["Weighted ensemble (authors)", "CatBoost", "XGBoost", "Random forest"]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
for ax, (data, title) in zip(axes, [(ORIG, "Original data (as in the paper)"), (DEDUP, "Duplicates removed")]):
    d = [cvf[(cvf.data == data) & (cvf.model == m)].accuracy.to_numpy() * 100 for m in order]
    bp = ax.boxplot(d, patch_artist=True, widths=0.45, medianprops={"color": INK, "linewidth": 1.5},
                    whiskerprops={"color": AXIS}, capprops={"color": AXIS}, flierprops={"markeredgecolor": MUTED})
    for patch in bp["boxes"]:
        patch.set_facecolor(BLUE); patch.set_alpha(0.85); patch.set_edgecolor(BLUE)
    for i, v in enumerate(d):
        ax.text(i + 1, np.max(v) + 1.2, f"{np.mean(v):.1f}", ha="center", fontsize=7.5, color=INK)
    ax.set_xticks(range(1, 5), ["Ensemble", "CatBoost", "XGBoost", "Random\nforest"])
    ax.set_title(title)
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("Accuracy per fold (%) – label = mean")
axes[0].set_ylim(40, 100)
save(fig, "fig2_cv_original_vs_dedup.png")

# ---- Fig 3: leakage - share of test rows already in training ----
ov = cvf.groupby("data").test_rows_seen_in_train.mean() * 100
ens = cvs[cvs.model == "Weighted ensemble (authors)"].set_index("data").accuracy_mean * 100
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9))
b = axes[0].bar([0, 1], [ov[ORIG], ov[DEDUP]], 0.42, color=ORANGE)
for r in b:
    axes[0].text(r.get_x() + r.get_width() / 2, r.get_height() + 2, f"{r.get_height():.0f}%", ha="center", color=INK, fontsize=8.5)
axes[0].set_xticks([0, 1], ["Original data", "Duplicates removed"]); axes[0].set_ylim(0, 100)
axes[0].set_ylabel("Test rows identical to a training row (%)"); axes[0].set_title("Leakage in 10-fold CV")
b = axes[1].bar([0, 1], [ens[ORIG], ens[DEDUP]], 0.42, color=BLUE)
for r in b:
    axes[1].text(r.get_x() + r.get_width() / 2, r.get_height() + 2, f"{r.get_height():.1f}%", ha="center", color=INK, fontsize=8.5)
axes[1].set_xticks([0, 1], ["Original data", "Duplicates removed"]); axes[1].set_ylim(0, 100)
axes[1].set_ylabel("Ensemble CV accuracy (%)"); axes[1].set_title("Effect on the reported accuracy")
for ax in axes:
    ax.grid(axis="x", visible=False)
fig.tight_layout()
save(fig, "fig3_leakage.png")

# ---- Fig 4: per-class F1 of the ensemble: paper Table 4 vs reproduced vs de-duplicated ----
classes = ["high risk", "low risk", "mid risk"]
er = a[(a.split == "stratified") & (a.model == "Weighted ensemble (authors)")].set_index("data")
fig, ax = plt.subplots(figsize=(5.6, 3.0))
x = np.arange(3); w = 0.26
for k, (vals, color, lab) in enumerate([
        ([PAPER_ENSEMBLE_F1[c] for c in classes], BLUE, "Paper (Table 4)"),
        ([er.loc[ORIG, f"{c}_f1"] for c in classes], ORANGE, "Re-run (original data)"),
        ([er.loc[DEDUP, f"{c}_f1"] for c in classes], AQUA, "Re-run without duplicates")]):
    bars = ax.bar(x + (k - 1) * (w + 0.02), vals, w, color=color, label=lab)
    for r in bars:
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.015, f"{r.get_height():.2f}", ha="center", fontsize=7, color=INK2)
ax.set_xticks(x, ["High risk", "Low risk", "Mid risk"]); ax.set_ylim(0, 1.08); ax.set_ylabel("F1 score")
ax.set_title("Ensemble F1 by risk class (stratified 80/20 split)")
ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.12)); ax.grid(axis="x", visible=False)
save(fig, "fig4_ensemble_f1_by_class.png")

# ---- Fig 5: proposed improvements on clean data (10-fold CV) ----
prop = ["Weighted ensemble (authors)", "Weighted ensemble (out-of-fold weights)", "True stacking (logistic meta-learner)", "XGBoost"]
lab = ["Authors' ensemble\n(training-accuracy weights)", "Ensemble with\nout-of-fold weights", "True stacking\n(logistic meta-learner)", "XGBoost alone"]
d = cvs[(cvs.data == DEDUP) & cvs.model.isin(prop)].set_index("model").loc[prop]
metrics = [("accuracy_mean", "Accuracy"), ("macro_f1", "Macro F1"), ("high_recall", "High-risk recall"), ("macro_auc", "Macro AUC")]
fig, ax = plt.subplots(figsize=(7.2, 3.2))
y = np.arange(len(metrics))
for k, (m, color, marker) in enumerate(zip(prop, [BLUE, ORANGE, AQUA, MUTED], ["o", "s", "D", "^"])):
    vals = [d.loc[m, col] for col, _ in metrics]
    ax.scatter(vals, y + (k - 1.5) * 0.17, s=48, color=color, marker=marker, edgecolor=SURFACE, linewidth=1.2, zorder=3, label=lab[k].replace("\n", " "))
    for v, yy in zip(vals, y + (k - 1.5) * 0.17):
        ax.text(v + 0.004, yy, f"{v:.3f}", va="center", fontsize=6.8, color=INK2)
ax.set_yticks(y, [t for _, t in metrics]); ax.invert_yaxis()
ax.set_xlabel("10-fold CV mean (duplicates removed)")
ax.set_title("Proposed changes vs the authors' ensemble (clean data)")
ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.18)); ax.grid(axis="y", visible=False)
save(fig, "fig5_proposed_variants.png")

# ---- Fig 6: train vs test accuracy (overfitting behind the ensemble weights) ----
tr = cvs[cvs.model.isin(["CatBoost", "XGBoost", "Random forest"])]
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
for ax, (data, title) in zip(axes, [(ORIG, "Original data"), (DEDUP, "Duplicates removed")]):
    dd = tr[tr.data == data].set_index("model").loc[["CatBoost", "XGBoost", "Random forest"]]
    x = np.arange(3); w = 0.32
    b1 = ax.bar(x - w / 2 - 0.01, dd.train_accuracy * 100, w, color=BLUE, label="Training accuracy (used as weight)")
    b2 = ax.bar(x + w / 2 + 0.01, dd.accuracy_mean * 100, w, color=ORANGE, label="Test accuracy (10-fold CV)")
    for r in list(b1) + list(b2):
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 1.5, f"{r.get_height():.0f}", ha="center", fontsize=7.5, color=INK)
    ax.set_xticks(x, ["CatBoost", "XGBoost", "Random forest"]); ax.set_ylim(0, 110); ax.set_title(title)
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("Accuracy (%)")
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06))
fig.tight_layout(rect=(0, 0.06, 1, 1))
save(fig, "fig6_train_vs_test.png")

# ---- Fig 7: SHAP importance (high-risk class, XGBoost, clean data) ----
imp = pd.read_csv(os.path.join(res, "partD_shap_importance.csv")).sort_values("mean_abs_shap_high risk")
nice = {"Age": "Age", "SystolicBP": "Systolic BP", "DiastolicBP": "Diastolic BP", "BS": "Blood sugar", "BodyTemp": "Body temperature", "HeartRate": "Heart rate"}
fig, ax = plt.subplots(figsize=(5.4, 2.6))
y = np.arange(len(imp))
ax.barh(y, imp["mean_abs_shap_high risk"], 0.5, color=BLUE)
for yi, v in zip(y, imp["mean_abs_shap_high risk"]):
    ax.text(v + 0.02, yi, f"{v:.2f}", va="center", fontsize=8, color=INK)
ax.set_yticks(y, [nice[f] for f in imp.feature]); ax.set_xlabel("Mean |SHAP value| toward high risk")
ax.set_xlim(0, imp["mean_abs_shap_high risk"].max() * 1.2)
ax.set_title("What drives the high-risk prediction (XGBoost, clean data)")
ax.grid(axis="y", visible=False)
save(fig, "fig7_shap_importance.png")
