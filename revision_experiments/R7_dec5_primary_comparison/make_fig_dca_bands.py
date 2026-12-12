"""Fig. 3 of the Springer manuscript: Fig. 7 of the December version with 95% bootstrap bands added to the decision curve (C8).

Panels (a) and (b) are drawn exactly as in R6_dec4_reporting/reporting_tables.py; panel (c) adds the bootstrap bands of
results/decision_curve_uncertainty.csv (written by r9_reporting.py). No model is fitted.
Usage: python -I make_fig_dca_bands.py <final_dir>
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402

D = Path(sys.argv[1])
REF, ISS = "Reference class-weighted stack", "ISS"
LABEL = {REF: "Class-weighted reference", ISS: "ISS"}
COL = {REF: "#2a78d6", ISS: "#eb6834"}
INK, MUTED, GRID = "#1f1f1e", "#62615d", "#e4e3df"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.titlesize": 8, "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})
e4 = pd.read_csv(D / "revision_experiments/E4_calibration_clinical/results/e4_probabilities.csv")


def probs(setting, method):
    d = e4[(e4.setting == setting) & ((e4.method == method) if method == REF else e4.method.str.startswith("ISS"))].sort_values("source_row_index")
    return d.true_label.to_numpy(), d[["p_low", "p_mid", "p_high"]].to_numpy()


dc = pd.read_csv(D / "results/decision_curve_uncertainty.csv"); dc = dc[dc.source == "E4 single split"]
fig, axd = plt.subplot_mosaic([["a", "b"], ["c", "c"]], figsize=(3.5, 3.7))
for k, title, setting in (("a", "(a) Internal", "internal_oof"), ("b", "(b) Related cohort", "related_cohort")):
    ax = axd[k]; ax.plot([0, 1], [0, 1], "--", color=MUTED, lw=1, label="Ideal")
    for m in (REF, ISS):
        yy, pp = probs(setting, m)
        f, mn = calibration_curve(yy == (2 if setting == "internal_oof" else 1), pp[:, 2], n_bins=8, strategy="quantile")
        ax.plot(mn, f, marker="o" if m == REF else "s", ms=4, lw=1.6, color=COL[m], label=LABEL[m])
    ax.set(xlabel="Mean predicted P(high)", xticks=[0, 0.5, 1], yticks=[0, 0.5, 1], ylabel="Observed proportion", title=title, xlim=(-0.02, 1.02), ylim=(-0.02, 1.02))
ax = axd["c"]
for m in (REF, ISS):
    s = dc[dc.model == LABEL[m]].sort_values("threshold")
    ax.fill_between(s.threshold, s.nb_low, s.nb_high, color=COL[m], alpha=0.15, lw=0)
    ax.plot(s.threshold, s.net_benefit, color=COL[m], lw=1.6, label=LABEL[m])
s = dc[dc.model == LABEL[REF]].sort_values("threshold")
ax.plot(s.threshold, s.treat_all, "--", color=INK, lw=1, label="Treat all")
ax.axhline(0, ls=":", color=INK, lw=1, label="Treat none")
ax.set(xlabel="Referral threshold", ylabel="Net benefit", title="(c) Decision curve, internal (95% bootstrap bands)", xlim=(0.05, 0.40), ylim=(-0.02, 0.5))
h = {}
for a in axd.values():
    for hh, ll in zip(*a.get_legend_handles_labels()):
        h.setdefault(ll, hh)
fig.tight_layout(w_pad=1.0, h_pad=1.0)
fig.legend([h[k] for k in (LABEL[REF], "ISS", "Ideal", "Treat all", "Treat none")], ["Class-weighted reference", "ISS", "Ideal calibration", "Treat all", "Treat none"],
           loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=3, columnspacing=1.2, handlelength=2.2)
fig.savefig(D / "figures/fig3_springer_calibration_decision_curve.png", facecolor="white"); plt.close(fig)
print("saved figures/fig3_springer_calibration_decision_curve.png")
