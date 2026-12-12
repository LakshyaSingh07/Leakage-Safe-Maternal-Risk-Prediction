"""Figure for Gap 3 (medium-risk detection). Usage: python -I make_fig_midrisk.py <results_dir>"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

res = sys.argv[1]
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans"], "font.size": 9,
                     "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 10,
                     "axes.titleweight": "bold", "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "legend.fontsize": 8.5, "savefig.dpi": 200})
s = pd.read_csv(os.path.join(res, "gap3_mid_risk_summary.csv"))
labels = [m.replace(" (logistic meta-learner)", "").replace("Stacking + ", "+ ").replace("Stacking with ", "+ ").replace(" (low < mid < high)", "")
          for m in s.method]
y = np.arange(len(s))
fig, ax = plt.subplots(figsize=(7.0, 3.0))
h = 0.36
b1 = ax.barh(y - h / 2 - 0.01, s.mid_recall_mean, h, color=BLUE, label="Medium-risk recall")
b2 = ax.barh(y + h / 2 + 0.01, s.macro_f1_mean, h, color=ORANGE, label="Macro F1")
for bars in (b1, b2):
    for r in bars:
        ax.text(r.get_width() + 0.008, r.get_y() + r.get_height() / 2, f"{r.get_width():.2f}", va="center", fontsize=7.5, color=INK)
ax.set_yticks(y, labels)
ax.invert_yaxis()
ax.set_xlim(0, max(s.mid_recall_mean.max(), s.macro_f1_mean.max()) * 1.18)
ax.set_xlabel("10-fold CV mean (duplicates removed)")
ax.set_title("Improving medium-risk detection (Gap 3)")
ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.2))
ax.grid(axis="y", visible=False)
fig.savefig(os.path.join(res, "fig8_mid_risk.png"), bbox_inches="tight")
print("saved fig8_mid_risk.png")
