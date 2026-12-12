"""Tasks 1-5, 7 and 8 of the 4 December revision: reporting only, computed from saved predictions and SHAP values.

No model is fitted here. Inputs: E1 (fold metrics), E3 (repeated CV), E4 (probabilities), E5 (SHAP values, related cohort),
analysis/results (base-paper fold results). Usage: python reporting_tables.py <final_dir>
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit
from scipy.stats import fisher_exact, t as t_dist
from sklearn.calibration import calibration_curve
from sklearn.metrics import confusion_matrix, roc_auc_score

FINAL = Path(sys.argv[1])
REV = FINAL / "revision_experiments"
RES, FIG = FINAL / "results", FINAL / "figures"
RES.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
sys.path.insert(0, str(REV / "E4_calibration_clinical"))
sys.path.insert(0, str(REV / "E5_shap_nearduplicate"))
from run_e4_calibration_clinical import ISS, REF, binary_calibration, clipped_logit, referral_decision_curve, specificity_80  # noqa: E402
from run_e5_shap_nearduplicate import ABNORMAL, FEATURES  # noqa: E402

LABEL = {REF: "Class-weighted reference", ISS: "ISS"}
COL = {REF: "#2a78d6", ISS: "#eb6834"}
INK, MUTED, GRID = "#1f1f1e", "#62615d", "#e4e3df"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.titlesize": 8, "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})

e4 = pd.read_csv(REV / "E4_calibration_clinical/results/e4_probabilities.csv")


def probs(setting, method):
    d = e4[(e4.setting == setting) & (e4.method == method)].sort_values("source_row_index")
    return d.true_label.to_numpy(), d[["p_low", "p_mid", "p_high"]].to_numpy()


INT = {m: probs("internal_oof", m) for m in (REF, ISS)}
REL = {m: probs("related_cohort", m) for m in (REF, ISS)}

# ------------------------------------------------------------------ check that these are the manuscript's models
expected = {REF: [[204, 24, 6], [52, 33, 21], [8, 13, 91]], ISS: [[189, 38, 7], [46, 41, 19], [6, 15, 91]]}
for m, (yy, pp) in INT.items():
    assert confusion_matrix(yy, pp.argmax(1)).tolist() == expected[m], m
assert [round(roc_auc_score(*(REL[m][0], REL[m][1][:, 2])), 3) for m in (REF, ISS)] == [0.879, 0.808]
print("saved predictions match the manuscript (confusion matrices, related-cohort AUC)")

# ------------------------------------------------------------------ task 1: decision curves
dca = pd.concat([referral_decision_curve((yy != 0).astype(int), pp[:, 1:].sum(1)).assign(method=LABEL[m]) for m, (yy, pp) in INT.items()])
wide = dca[dca.strategy == "model"].pivot(index="threshold", columns="method", values="net_benefit")
base = dca[dca.method == LABEL[REF]].pivot(index="threshold", columns="strategy", values="net_benefit")
wide["Treat all"], wide["Treat none"] = base["treat all"], base["treat none"]
wide = wide[[LABEL[REF], LABEL[ISS], "Treat all", "Treat none"]]
wide.round(8).to_csv(RES / "decision_curve_net_benefit.csv")
sel = wide.loc[[0.10, 0.20, 0.30]].copy()
counts = dca[dca.strategy == "model"].set_index(["method", "threshold"])
for m in (REF, ISS):
    for c in ("true_positives", "false_positives"):
        sel[f"{LABEL[m]} {c}"] = [int(counts.loc[(LABEL[m], th), c]) for th in sel.index]
sel.round(8).to_csv(RES / "decision_curve_selected_thresholds.csv")
print("\nNet benefit\n", sel.round(4).T.to_string())
for m in (REF, ISS):
    better = wide.index[(wide[LABEL[m]] > wide["Treat all"] + 1e-12) & (wide[LABEL[m]] > 0)]
    print(LABEL[m], "exceeds treat-all and treat-none at:", list(better))

# ------------------------------------------------------------------ task 2: calibration
rows = []
for setting, data in (("Internal OOF (n = 452)", INT), ("Related cohort (n = 900)", REL)):
    for m, (yy, pp) in data.items():
        ev = (yy == (2 if data is INT else 1)).astype(int)
        r = binary_calibration(ev, pp[:, 2])
        lp = clipped_logit(pp[:, 2])
        r["calibration_in_the_large"] = brentq(lambda a: np.sum(expit(a + lp) - ev), -20, 20)   # intercept with the slope fixed at 1
        r["mean_predicted_p_high"] = pp[:, 2].mean()
        rows.append({"setting": setting, "method": LABEL[m], **r})
cal = pd.DataFrame(rows); cal.round(8).to_csv(RES / "calibration_high_risk.csv", index=False)
print("\nCalibration of P(high)\n", cal.round(3).to_string())
spec = pd.DataFrame([{"method": LABEL[m], **specificity_80((yy != 0).astype(int), pp[:, 1:].sum(1))} for m, (yy, pp) in INT.items()])
spec.round(8).to_csv(RES / "referral_at_80_specificity.csv", index=False)

# ------------------------------------------------------------------ Fig. 7
fig, axd = plt.subplot_mosaic([['a', 'b'], ['c', 'c']], figsize=(3.5, 3.7))
axes = [axd[k] for k in 'abc']
for ax, (title, data) in zip(axes[:2], (("(a) Internal", INT), ("(b) Related cohort", REL))):
    ax.plot([0, 1], [0, 1], "--", color=MUTED, lw=1, label="Ideal")
    for m, (yy, pp) in data.items():
        f, mn = calibration_curve(yy == (2 if data is INT else 1), pp[:, 2], n_bins=8, strategy="quantile")
        ax.plot(mn, f, marker="o" if m == REF else "s", ms=4, lw=1.6, color=COL[m], label=LABEL[m])
    ax.set(xlabel="Mean predicted P(high)", xticks=[0, 0.5, 1], yticks=[0, 0.5, 1], ylabel="Observed proportion", title=title, xlim=(-0.02, 1.02), ylim=(-0.02, 1.02))
ax = axes[2]
for m, ls in ((REF, "-"), (ISS, "-")):
    ax.plot(wide.index, wide[LABEL[m]], ls, color=COL[m], lw=1.6, label=LABEL[m])
ax.plot(wide.index, wide["Treat all"], "--", color=INK, lw=1, label="Treat all")
ax.plot(wide.index, wide["Treat none"], ":", color=INK, lw=1, label="Treat none")
ax.set(xlabel="Referral threshold", ylabel="Net benefit", title="(c) Decision curve, internal", xlim=(0.05, 0.40), ylim=(-0.02, 0.5))
h = {}
for a in axes:
    for hh, ll in zip(*a.get_legend_handles_labels()):
        h.setdefault(ll, hh)
fig.tight_layout(w_pad=1.0, h_pad=1.0)
fig.legend([h[k] for k in (LABEL[REF], "ISS", "Ideal", "Treat all", "Treat none")], ["Class-weighted reference", "ISS", "Ideal calibration", "Treat all", "Treat none"],
           loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=3, columnspacing=1.2, handlelength=2.2)
fig.savefig(FIG / "fig7_calibration_decision_curve.png", facecolor="white"); plt.close(fig)

# ------------------------------------------------------------------ tasks 3 and 4: SHAP backgrounds and the safety rule
import joblib  # noqa: E402
uci = pd.read_csv(FINAL / "dataset/Maternal Health Risk Data Set.csv").drop_duplicates().reset_index(drop=True)
X = uci[FEATURES].to_numpy(float)
y, P_oof = INT[REF]
assert (uci.RiskLevel.map({"low risk": 0, "mid risk": 1, "high risk": 2}).to_numpy() == y).all()
pred_final = joblib.load(FINAL / "proposed/model/babybloom_risk_model.joblib").predict_proba(X).argmax(1)
err = {"oof": P_oof.argmax(1) != y, "in_sample": pred_final != y}
print(f"\nOverall error: out-of-fold {err['oof'].mean():.4f} ({err['oof'].sum()}/452); in-sample (final model) {err['in_sample'].mean():.4f} ({err['in_sample'].sum()}/452)")
ab = {f: ABNORMAL[f](X[:, j]) for j, f in enumerate(FEATURES)}
B = {"50 random": "sample_50", "100 random": "sample_100", "All 452": "all_452", "40 clinically normal": "clinically_normal_40"}
S = {k: np.load(REV / f"E5_shap_nearduplicate/results/e5_shap_{v}.npy") for k, v in B.items()}
top = {k: np.argsort(-np.abs(v), axis=1)[:, :3] for k, v in S.items()}
main_rows, rate_rows, sent_rows = [], [], []
for k, v in S.items():
    ref = top["50 random"]
    sets_differ = np.array([set(a) != set(b) for a, b in zip(top[k], ref)])
    order_differ = (top[k] != ref).any(1)
    first_differ = top[k][:, 0] != ref[:, 0]
    line = np.array([[ab[FEATURES[j]][r] and v[r, j] <= 0 for j in top[k][r]] for r in range(len(y))])
    fired = line.any(1)
    row = {"background": k, "cards_top3_set_differs_from_50": int(sets_differ.sum()), "share_top3_set_differs": sets_differ.mean(),
           "cards_top3_order_differs_from_50": int(order_differ.sum()), "cards_first_reason_differs_from_50": int(first_differ.sum()),
           "safety_rule_cards": int(fired.sum()), "safety_rule_card_share": fired.mean(), "safety_rule_sentences": int(line.sum())}
    for b, e in err.items():
        o, p = fisher_exact([[int((e & fired).sum()), int((~e & fired).sum())], [int((e & ~fired).sum()), int((~e & ~fired).sum())]])
        row |= {f"{b}_errors_among_rule_cards": int((e & fired).sum()), f"{b}_error_rate_rule_cards": e[fired].mean(),
                f"{b}_error_rate_other_cards": e[~fired].mean(), f"{b}_error_rate_overall": e.mean(), f"{b}_fisher_p": p}
    row["pooled_abnormal_pushes_high"] = np.concatenate([v[ab[f], j] > 0 for j, f in enumerate(FEATURES)]).mean()
    main_rows.append(row)
    for j, f in enumerate(FEATURES):
        rate_rows.append({"background": k, "feature": f, "abnormal_readings": int(ab[f].sum()), "pushes_toward_high": int((v[ab[f], j] > 0).sum()),
                          "share": (v[ab[f], j] > 0).mean() if ab[f].any() else np.nan})
        sent_rows.append({"background": k, "feature": f, "sentences_changed": int(sum(line[r, c] for r in range(len(y)) for c in range(3) if top[k][r, c] == j))})
    if k == "50 random":
        print("cards with two changed sentences:", int((line.sum(1) == 2).sum()), [(int(r), [FEATURES[top[k][r, c]] for c in range(3) if line[r, c]]) for r in np.flatnonzero(line.sum(1) == 2)])
bg = pd.DataFrame(main_rows); bg.round(8).to_csv(RES / "shap_background_sensitivity.csv", index=False)
rates = pd.DataFrame(rate_rows); rates.round(8).to_csv(RES / "shap_abnormal_direction_rates.csv", index=False)
sent = pd.DataFrame(sent_rows).pivot(index="feature", columns="background", values="sentences_changed")[list(B)].loc[FEATURES]
sent.loc["Total sentences"] = sent.sum(); sent.to_csv(RES / "safety_rule_sentences_by_feature.csv")
print("\n", bg.round(3).T.to_string()); print("\n", rates.pivot(index="feature", columns="background", values="share")[list(B)].loc[FEATURES].round(3).to_string()); print("\n", sent.to_string())

# ------------------------------------------------------------------ task 5: repeated-CV means
f = pd.read_csv(REV / "E3_repeated_cv/results/e3_fold_metrics.csv")
ms = ["accuracy", "macro_f1", "macro_auc", "mid_recall", "high_recall"]
rc = f.groupby(["setting", "method"], sort=False)[ms].agg(["mean", "std"]).round(8)
rc.columns = [f"{a}_{'sd' if b == 'std' else b}" for a, b in rc.columns]
rc.insert(0, "n_folds", f.groupby(["setting", "method"], sort=False).size())
rc = rc.reset_index(); rc["method"] = rc.method.map(LABEL); rc["setting"] = rc.setting.map({"row_level": "10 x 10 row-level", "grouped": "5 x 5 profile-grouped"})
rc.to_csv(RES / "repeated_cv_means.csv", index=False); print("\n", rc.round(3).T.to_string())

# ------------------------------------------------------------------ Table III audit: base-paper rows from the saved folds
b = pd.read_csv(FINAL / "analysis/results/partB_cv_folds.csv")
b = b.rename(columns={"mid risk_recall": "mid_recall", "high risk_recall": "high_recall"})
keep = ["Weighted ensemble (authors)", "CatBoost", "XGBoost", "Random forest", "True stacking (logistic meta-learner)"]
t3 = b[b.data.str.startswith("de-") & b.model.isin(keep)].groupby("model")[ms].agg(["mean", "std"]).loc[keep]
t3.columns = [f"{a}_{'sd' if c == 'std' else c}" for a, c in t3.columns]
t3.round(8).to_csv(RES / "table3_base_rows_from_folds.csv"); print("\nTable III base rows (saved folds)\n", t3.round(3).to_string())

# ------------------------------------------------------------------ IV-A: corrected resampled t-test, original 1,014-row 10-fold CV
o = b[b.data.str.startswith("orig")].pivot(index="fold", columns="model", values="accuracy")
out = []
for m in ("XGBoost", "CatBoost"):
    d = (o["Weighted ensemble (authors)"] - o[m]).to_numpy(); n = len(d)
    se = np.sqrt((1 / n + 1 / 9) * d.var(ddof=1)); tt = d.mean() / se
    out.append({"comparison": f"Weighted ensemble - {m}", "mean_difference": d.mean(), "t": tt, "df": n - 1, "p": 2 * t_dist.sf(abs(tt), n - 1)})
pd.DataFrame(out).round(8).to_csv(RES / "ensemble_vs_members_corrected_test.csv", index=False); print("\n", pd.DataFrame(out).round(4).to_string())

# ------------------------------------------------------------------ Fig. 6 (Table VII values, two models only)
t7 = pd.read_csv(REV / "E5_shap_nearduplicate/results/e5_related_near_duplicate_sensitivity.csv")
t7 = t7[t7.subset == "all_cleaned_related"].set_index("method")
fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.25), sharey=True)
for ax, (c, title) in zip(axes, (("auc_p_high", "High-risk AUC"), ("high_sensitivity", "High-risk recall"))):
    v = [t7.loc["reference_stack", c], t7.loc["iss", c]]
    for yy, val, color in zip((1, 0), v, (COL[REF], COL[ISS])):
        ax.barh(yy, val, height=0.6, color=color); ax.text(val + 0.02, yy, f"{val:.3f}", va="center", fontsize=7, color=INK)
    ax.set_xlim(0, 1.2); ax.set_xticks([0, 0.5, 1.0]); ax.set_title(title); ax.grid(axis="y", visible=False)
axes[0].set_yticks([1, 0], ["Class-weighted reference", "ISS"])
fig.savefig(FIG / "fig6_related_cohort.png", facecolor="white"); plt.close(fig)
print("\ndone")
