"""Fig. 1, version 2 (fourth review, D3): workflow matching the current methods.

Left column: main pipeline; right column: the analyses attached to each step. Dashed boxes are secondary analyses.
Writes figures/fig1_workflow_v2.png (fig1_workflow.png, used by the 4 Dec version, is left unchanged).
Usage: python -I make_fig1_v2.py <final_dir>
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

OUT = Path(sys.argv[1]) / "figures"; OUT.mkdir(exist_ok=True)
BLUE, ORANGE, GREY, INK, MUTED = "#2a78d6", "#eb6834", "#8a8984", "#1f1f1e", "#62615d"
plt.rcParams.update({"font.family": "DejaVu Sans", "savefig.dpi": 300, "savefig.bbox": "tight"})
fig, ax = plt.subplots(figsize=(3.5, 4.3))
ax.set_xlim(0, 10); ax.set_ylim(-1.2, 12.3); ax.axis("off")
H, W = 1.75, 4.7
rows = [  # (y, left text, right text, right is secondary)
    (10.4, "UCI Maternal Health Risk\n1,014 records, 6 vital signs", "Reproduce base paper\n(authors' code, Tables 2-3)", False),
    (8.0, "Duplicate audit: 452 unique\nrecords, 35 conflicting profiles", "Validation: 10-fold;\n10 \u00d7 10 row-level;\n5 \u00d7 5 profile-grouped;\nGarg et al. protocol (1,014 rows)", False),
    (5.6, "Decision layers: published\naverage, plain stacking,\nclass-weighted reference,\ntuned threshold", "Baselines: logistic regression,\nclinical rules A and B;\ncorrected repeated-CV tests", False),
    (3.2, "Exact SHAP cards for the\nreference, with safety rule", "Explanation tests: stability,\nfaithfulness, backgrounds\n(random, normal 40 and 234)", False),
    (0.8, "Related cohort, 900 records\n(not independent),\nrecalibration", "Calibration, decision curves;\nISS model search\n(pre-specified rule)", True),
]
for y, lt, rt, sec in rows:
    for x, t, col, fc in ((0.05, lt, BLUE, "#eef4fc"), (5.25, rt, ORANGE, "#fdf0ea")):
        dashed = sec
        ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle="round,pad=0.05,rounding_size=0.25", fc="white" if dashed else fc,
                                    ec=GREY if dashed else col, lw=0.9, ls="--" if dashed else "-", clip_on=False))
        ax.text(x + W / 2, y + H / 2, t, ha="center", va="center", fontsize=5.3, color=INK)
    ax.annotate("", xy=(5.25, y + H / 2), xytext=(4.75, y + H / 2), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.8))
for (y1, y2) in ((10.4, 9.75), (8.0, 7.35), (5.6, 4.95), (3.2, 2.55)):
    ax.annotate("", xy=(2.4, y2), xytext=(2.4, y1), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.8))
ax.text(0.05, -0.55, "Primary comparison: medium-risk recall, class-weighted reference vs plain stacking, 5 \u00d7 5 profile-grouped CV.\n"
        "Dashed boxes: secondary analyses.", ha="left", va="center", fontsize=4.9, color=MUTED)
fig.savefig(OUT / "fig1_workflow_v2.png", facecolor="white"); plt.close(fig)
print("saved figures/fig1_workflow_v2.png")
