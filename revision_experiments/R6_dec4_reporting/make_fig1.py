"""Fig. 1 of the manuscript (workflow) with the related-cohort box reworded. Usage: python make_fig1.py <final_dir>"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(sys.argv[1]) / "figures"
OUT.mkdir(exist_ok=True)
BLUE, ORANGE, INK, MUTED = "#2a78d6", "#eb6834", "#1f1f1e", "#62615d"
plt.rcParams.update({"font.family": "DejaVu Sans", "savefig.dpi": 300, "savefig.bbox": "tight"})
fig, ax = plt.subplots(figsize=(3.5, 2.7))
ax.set_xlim(0, 10); ax.set_ylim(0.9, 9.8); ax.axis("off")
boxes = [(0.05, 8.2, "UCI Maternal Health Risk\n1,014 records, 6 vital signs"), (5.25, 8.2, "Reproduce base paper\n(authors' code, Tables 2-3)"),
         (0.05, 5.9, "Duplicate audit\n452 unique records"), (5.25, 5.9, "Stratified 10-fold CV\n(inner 5-fold for stacking)"),
         (0.05, 3.6, "Class-weighted stacking\nCatBoost + XGBoost + RF"), (5.25, 3.6, "Exact SHAP + plain-language\ncard with safety rule"),
         (0.05, 1.2, "Related cohort, 900 records\n(not independent)"), (5.25, 1.2, "Ablation with a\npre-declared selection rule")]
for i, (x, y, t) in enumerate(boxes):
    ax.add_patch(FancyBboxPatch((x, y), 4.7, 1.5, boxstyle="round,pad=0.05,rounding_size=0.25", fc="#eef4fc" if i % 2 == 0 else "#fdf0ea",
                                ec=BLUE if i % 2 == 0 else ORANGE, lw=0.9, clip_on=False))
    ax.text(x + 2.35, y + 0.75, t, ha="center", va="center", fontsize=6.0, color=INK)
for (x1, y1), (x2, y2) in [((4.75, 8.95), (5.25, 8.95)), ((2.4, 8.2), (2.4, 7.4)), ((4.75, 6.65), (5.25, 6.65)), ((2.4, 5.9), (2.4, 5.1)),
                           ((4.75, 4.35), (5.25, 4.35)), ((2.4, 3.6), (2.4, 2.7)), ((4.75, 1.95), (5.25, 1.95))]:
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.8))
fig.savefig(OUT / "fig1_workflow.png", facecolor="white")
