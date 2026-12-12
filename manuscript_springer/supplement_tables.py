"""Tables and figures of the Supplementary Information (called by build_springer.py)."""
import json

import pandas as pd

MINUS = "−"


def f3(x):
    return f"{x:.3f}".replace("-", MINUS)


def T(header, rows, note="", widths=None):
    return {"header": header, "rows": rows, "note": note, "widths": widths, "bold_rows": ()}


def supp_tables(D, V, OT, test, TESTS):
    res = D / "results"; r7 = D / "revision_experiments/R7_dec5_primary_comparison/results"; tb = {}
    tb["iss"] = ("Repeated cross-validation of the ISS against the class-weighted reference, with pooled McNemar counts", T(
        OT[4][0], [[c.replace("-0.", MINUS + "0.") for c in r] for r in OT[4][1:]],
        "Differences are ISS minus reference. Confidence intervals and p-values: Nadeau–Bengio corrected test [@nadeau2003]. Pooled McNemar counts (decisions correct only for the ISS versus only for the reference; exact p) "
        "are descriptive repeated-decision summaries, not independent tests [@dietterich1998].", widths=[4.2, 3.4, 1.6, 3.0, 3.8]))
    tb["ablation"] = ("Pre-specified model search (ablation) in the initial split", T(OT[9][0], OT[9][1:],
        "Means ± SD over the ten folds of the initial split. Selection rule, fixed before the search: highest mean macro-F1 among variants whose mean high-risk recall is not lower than that of the reference. "
        "ISS: tuned six-model class-weighted stack with engineered features, trained without conflicting records."))
    tb["xai_full"] = ("Background sensitivity, safety rule and faithfulness of the explanations (452 records)", T(OT[6][0], OT[6][1:],
        "Top-3 differences are relative to the 50-record background. Misclassification uses out-of-fold predictions of the reference; the overall rate is 124/452 (27.4%). "
        "Faithfulness: mean change in P(high) after masking the top-k SHAP features versus k random features (50 draws per record); Wilcoxon signed-rank test.", widths=[6.0, 11.0]))
    tb["calib"] = ("Calibration and fixed-specificity referral analysis", T([c.replace("x3", "×3") for c in OT[10][0]], [[c.replace("-0.", MINUS + "0.").replace("3x3", "3×3") for c in r] for r in OT[10][1:]],
        "OOF: out-of-fold predictions of the initial split. The sensitivity at 80% specificity uses a threshold chosen on the same predictions and is optimistic.", widths=[6.2, 3.4, 3.4, 4.0]))
    dc = pd.read_csv(res / "decision_curve_uncertainty.csv"); rows = []
    ths = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]
    lab = {"Class-weighted reference": "Reference", "ISS": "ISS", "Reference class-weighted stack": "Reference", "Plain stacking": "Plain stacking",
           "Published ensemble": "Published ensemble", "Logistic regression, class-weighted": "Logistic regression, class-weighted"}
    for src, sl in (("E4 single split", "Initial split, 95% bootstrap interval"), ("10 x 10 repeated CV", "10 × 10 CV, range over repetitions")):
        s = dc[dc.source == src]
        for m in s.model.unique():
            for t in ths:
                r = s[(s.model == m) & (s.threshold.round(2) == t)].iloc[0]
                rows.append([sl if (m == s.model.unique()[0] and t == ths[0]) else "", lab[m] if t == ths[0] else "", f"{t:.2f}",
                             f"{f3(r.net_benefit)} [{f3(r.nb_low)}, {f3(r.nb_high)}]", f3(r.treat_all), f3(r.gain_over_best_default) +
                             (f" [{f3(r.gain_low)}, {f3(r.gain_high)}]" if src.startswith("E4") else ""), f"{r.referrals_per_100:.1f}"])
    tb["dca"] = ("Decision curves for referral of medium- or high-risk women, with uncertainty and referrals per 100 women", T(
        ["Source", "Model", "Threshold", "Net benefit [interval]", "Refer all", "Gain over best default", "Referrals per 100"], rows,
        "Score: P(medium) + P(high). Net benefit = TP/n − (FP/n)·t/(1 − t). Best default: the larger of referring all and referring none (net benefit 0). "
        "Initial split: out-of-fold predictions for 452 records, 2,000 bootstrap resamples of records. 10 × 10 CV: mean over the 10 repetitions of the repeated row-level cross-validation, with the range over repetitions.",
        widths=[3.4, 3.4, 1.6, 3.4, 1.6, 2.8, 1.6]))
    rc = pd.read_csv(res / "related_cohort_recalibration.csv")
    tb["recal"] = ("Related cohort: predictions before and after intercept-only recalibration of P(high) (n = 900)", T(
        ["Model", "Version", "Intercept shift", "Mean P(high)", "Brier", "AUC", "Sensitivity", "Specificity"],
        [[lab[r.model] if i % 3 == 0 else "", r.version.replace(">=", "≥"), f3(r.intercept_shift), f3(r.mean_p_high), f3(r.brier), f3(r.auc), f3(r.sensitivity), f3(r.specificity)] for i, r in rc.iterrows()],
        "Observed proportion of high risk: 0.442. The intercept shift is chosen so that the mean recalibrated P(high) equals this proportion; it uses the cohort’s own outcomes, so the recalibrated results are optimistic.",
        widths=[2.6, 5.2, 1.8, 1.8, 1.4, 1.4, 1.8, 1.8]))
    rows = []; prot = None
    nm = {"accuracy": "Accuracy", "macro_f1": "Macro-F1", "macro_auc": "Macro-AUC", "mid_recall": "Medium R.", "high_recall": "High R."}
    order = ["Plain stacking", "Plain stacking, tuned medium-risk threshold", "Published ensemble", "Logistic regression", "Logistic regression, class-weighted", "Clinical rule A (any criterion: high)", "Clinical rule B (count of criteria)", "ISS", "XGBoost of Garg et al."]
    for p in ("5 x 5 profile-grouped", "10 x 10 row-level", "Garg et al., 3 x 5 grouped, 1,014 rows"):
        s = TESTS[TESTS.protocol == p]
        for c in order:
            for m in nm:
                r = s[(s.comparison == f"reference - {c}") & (s.metric == m)]
                if not len(r):
                    continue
                r = r.iloc[0]
                rows.append([p.replace(" x ", " × ") if p != prot else "", c if m == "accuracy" else "", nm[m], f3(r.reference_mean), f3(r.comparator_mean),
                             f"{f3(r.difference)} [{f3(r.ci_low)}, {f3(r.ci_high)}]", "< 0.001" if r.p < 0.001 else f"{r.p:.3f}"]); prot = p
    tb["alltests"] = ("All corrected repeated cross-validation comparisons (class-weighted reference minus comparator)", T(
        ["Protocol", "Comparator", "Metric", "Mean, reference", "Mean, comparator", "Difference [95% CI]", "p"], rows,
        "Nadeau–Bengio corrected resampled t-test [@nadeau2003]. Rule A: high risk if any criterion is met, otherwise low; it never predicts medium risk. Rule B: count of criteria (none, low; one, medium; two or more, high). "
        "Both rules are scored as one-hot probabilities, so their AUC reflects hard decisions. Logistic regression uses standardised inputs.", widths=[2.5, 3.0, 2.1, 1.8, 1.9, 3.4, 1.3]))
    f = r7 / "r8_clinically_normal_profiles.csv"
    if f.exists() and (r7 / "r8_background_stability.json").exists():
        n = pd.read_csv(f); cols = ["Age", "SystolicBP", "DiastolicBP", "BS", "BodyTemp", "HeartRate"]
        desc = [[c, f"{n[c].min():g}", f"{n[c].median():g}", f"{n[c].max():g}"] for c in cols]
        desc.append(["Assigned category (low / medium / high)", " / ".join(str((n.RiskLevel == k).sum()) for k in ("low risk", "mid risk", "high risk")), "", ""])
        j = json.load(open(r7 / "r8_background_stability.json"))
        for b in ("50 random", "40 clinically normal"):
            x = j[b]
            desc.append([f"Stability, {b} background", f"τ {x['global ranking Kendall tau, mean over 45 fold pairs']:.3f} (min {x['min tau']:.3f})",
                         f"Jaccard {x['per-record top-3 Jaccard, mean']:.3f}; same first reason {100 * x['records whose top feature is the same in all 10 models']:.1f}%",
                         f"sign agreement {100 * x['direction agreement for contributions >= 0.02']:.1f}%; top feature: {', '.join(sorted(set(x['most important feature per fold'])))}"])
        f11 = r7 / "r11_enlarged_background.json"
        if f11.exists():
            j11 = json.load(open(f11))
            for b, lab in (("234 clinically normal (enlarged)", "234 clinically normal (40 UCI + 194 related cohort)"), ("40 drawn from the enlarged set", "40 drawn at random from the 234")):
                x = j11[b]; c = x["cards of the final model"]
                desc.append([f"Stability, {lab} background", f"τ {x['global ranking Kendall tau, mean over 45 fold pairs']:.3f} (min {x['min tau']:.3f})",
                             f"Jaccard {x['per-record top-3 Jaccard, mean']:.3f}; same first reason {100 * x['records whose top feature is the same in all 10 models']:.1f}%",
                             f"sign agreement {100 * x['direction agreement for contributions >= 0.02']:.1f}%; cards: reasons changed {100 * c['top3_changed_vs_50_random_share']:.1f}%, "
                             f"safety rule {100 * c['safety_rule_share']:.1f}%, abnormal pushing high {100 * c['abnormal_pushes_high_share']:.1f}%"])
        tb["normal"] = ("Clinically normal backgrounds and stability of the explanations", T(["Variable / check", "Minimum", "Median", "Maximum"], desc,
            "Clinically normal: all unique records with age 20–34 years, systolic pressure <120 mmHg, diastolic pressure <80 mmHg, blood sugar <7.8 mmol/L, temperature <100.4 °F and heart rate ≤100 bpm. "
            "Stability: exact SHAP values for P(high) from the ten outer-fold models of the initial split; Kendall τ of the global rankings (mean over 45 model pairs), mean top-3 Jaccard similarity per record, "
            "share of records whose first reason is the same in all ten models, and sign agreement for contributions of at least 0.02. Units as in the main text.", widths=[5.0, 3.6, 4.4, 4.0]))
    else:
        tb["normal"] = ("Clinically normal background (pending)", T(["Pending"], [["R8 results not yet available"]]))
    FD = D / "paper_ieee/figures" if (D / "paper_ieee/figures").is_dir() else D / "figures"   # working folder / public repository
    figs = {"dup": {"img": FD / "fig2_duplicates.png", "caption": "Cross-validated accuracy of the published models with and without duplicate records (main-text Table 3)."},
            "midfolds": {"img": FD / "fig3_midrisk_folds.png", "caption": "Medium-risk recall of plain and class-weighted stacking in each outer fold of the initial split; grey lines connect the same fold."},
            "faith": {"img": FD / "fig4_faithfulness.png", "caption": "Faithfulness test: mean change in the predicted probability of high risk after masking the k features ranked highest by SHAP or k random features."},
            "related": {"img": D / "figures/fig6_related_cohort.png", "caption": "Related-cohort comparison (n = 900): high-risk AUC and recall of the class-weighted reference and the ISS (main-text Table 8). This related binary cohort is not an external clinical validation set."}}
    return tb, figs
