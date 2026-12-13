"""Supplementary Figs. S1-S3 (single-column width, 3.5 in). Usage: python -I make_paper_figures.py <repository folder>"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FINAL = sys.argv[1]
OUT = os.path.join(FINAL, "figures")
os.makedirs(OUT, exist_ok=True)
R = os.path.join(FINAL, "analysis", "results")
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#a3a29d"
INK, MUTED, GRID = "#1f1f1e", "#62615d", "#e4e3df"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 8, "axes.titleweight": "bold",
                     "axes.titlecolor": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})
W = 3.5


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), facecolor="white")
    plt.close(fig)


# Fig. 2 - accuracy with and without duplicates
cv = pd.read_csv(os.path.join(R, "partB_cv_summary.csv")).set_index(["data", "model"])
models = ["CatBoost", "XGBoost", "Random forest", "Weighted ensemble (authors)"]
lab = ["CatBoost", "XGBoost", "Random\nforest", "Weighted\nensemble"]
o = [cv.loc[("original (1,014 rows)", m)].accuracy_mean for m in models]
d = [cv.loc[("de-duplicated (452 rows)", m)].accuracy_mean for m in models]
fig, ax = plt.subplots(figsize=(W, 2.2))
x = np.arange(4)
b1 = ax.bar(x - 0.19, o, 0.36, color=ORANGE, label="Original data (as in paper)")
b2 = ax.bar(x + 0.19, d, 0.36, color=BLUE, label="Duplicates removed")
for b in list(b1) + list(b2):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012, f"{100 * b.get_height():.1f}", ha="center", fontsize=6.3, color=INK)
ax.set_xticks(x, lab); ax.set_ylim(0, 1.05); ax.set_ylabel("10-fold CV accuracy")
ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "25%", "50%", "75%", "100%"])
ax.grid(axis="x", visible=False)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
save(fig, "fig2_duplicates.png")

# Fig. 3 - medium-risk recall per fold
oof = pd.read_csv(os.path.join(R, "gap_evidence", "oof_predictions.csv"))
mid = lambda c: [np.mean(oof[(oof.fold == f) & (oof.y == 1)][c] == 1) for f in range(10)]
s_f, w_f = mid("pred_S"), mid("pred_W")
fig, ax = plt.subplots(figsize=(W, 2.3))
for s, w in zip(s_f, w_f):
    ax.plot([0, 1], [s, w], color=GREY, lw=0.9, zorder=1)
ax.scatter([0] * 10, s_f, s=20, color=ORANGE, edgecolor="white", linewidth=1, zorder=3, label="True stacking")
ax.scatter([1] * 10, w_f, s=20, color=BLUE, edgecolor="white", linewidth=1, zorder=3, label="Class-weighted stacking")
ax.plot([0, 1], [np.mean(s_f), np.mean(w_f)], color=INK, lw=1.8, zorder=2)
ax.text(-0.05, np.mean(s_f), f"mean {np.mean(s_f):.2f}", ha="right", va="center", fontsize=6.8, color=INK)
ax.text(1.05, np.mean(w_f), f"mean {np.mean(w_f):.2f}", ha="left", va="center", fontsize=6.8, color=INK)
ax.set_xticks([0, 1], ["True stacking", "Class-weighted stacking"]); ax.set_xlim(-0.5, 1.5)
ax.set_ylabel("Medium-risk recall per fold"); ax.grid(axis="x", visible=False)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
save(fig, "fig3_midrisk_folds.png")

# Fig. 4 - faithfulness
g2 = json.load(open(os.path.join(R, "gap_evidence", "gap2_explanation_checks.json")))
fa = g2["faithfulness (masking test)"]
top = [fa[f"mask top-{k}"]["mean |change in P(high)| top-SHAP"] for k in (1, 2, 3)]
ran = [fa[f"mask top-{k}"]["random features"] for k in (1, 2, 3)]
fig, ax = plt.subplots(figsize=(W, 2.1))
x = np.arange(3)
b1 = ax.bar(x - 0.19, top, 0.36, color=BLUE, label="Top-k SHAP features masked")
b2 = ax.bar(x + 0.19, ran, 0.36, color=ORANGE, label="k random features masked")
for b in list(b1) + list(b2):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.005, f"{b.get_height():.2f}", ha="center", fontsize=6.5, color=INK)
ax.set_xticks(x, ["k = 1", "k = 2", "k = 3"]); ax.set_ylim(0, 0.33)
ax.set_ylabel("Mean |change in P(high)|"); ax.grid(axis="x", visible=False)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
save(fig, "fig4_faithfulness.png")

print("figures written to", OUT)
