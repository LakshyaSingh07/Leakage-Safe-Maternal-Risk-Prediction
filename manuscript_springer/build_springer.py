"""Build the Springer-format manuscript and the Supplementary Information from paper.md / supplement.md.

All numbers marked {v:key} are filled from the result files of the repository (see values()); tables are generated from the
same files. Layout: A4, Times New Roman 12 pt, double spacing, continuous line numbers, numbered headings, captions above
tables and below figures, numeric references in order of first citation.
Usage: python build_springer.py <final_dir> <python-docx dir>
"""
import copy
import json
import re
import sys
from pathlib import Path

D = Path(sys.argv[1]); sys.path.insert(0, sys.argv[2])
import docx  # noqa: E402
import pandas as pd  # noqa: E402
from docx.enum.section import WD_SECTION  # noqa: E402
from docx.enum.table import WD_TABLE_ALIGNMENT  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING, WD_TAB_ALIGNMENT  # noqa: E402
from docx.oxml import OxmlElement  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402
from docx.shared import Cm, Pt  # noqa: E402

HERE = D / "manuscript_springer"; RES = D / "results"; R7 = D / "revision_experiments/R7_dec5_primary_comparison/results"
OLD = D / "manuscript/manuscript_final.docx"
MINUS = "−"


# ----------------------------------------------------------------------------------------------------------- numbers
def f3(x):
    return f"{x:.3f}".replace("-", MINUS)


def sgn(x):
    return ("+" if x >= 0 else MINUS) + f"{abs(x):.3f}"


def pfmt(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def test_text(r, short=False):
    ci = f"{f3(r.ci_low)} to {f3(r.ci_high)}"
    return f"{sgn(r.difference)}, 95% CI {ci}; {pfmt(r.p)}" if not short else f"{sgn(r.difference)} [{f3(r.ci_low)}, {f3(r.ci_high)}]"


def load_tests():
    t = pd.read_csv(RES / "primary_comparison_corrected_tests.csv")
    e3 = pd.read_csv(D / "revision_experiments/E3_repeated_cv/results/e3_nadeau_bengio_tests.csv")
    s3 = pd.read_csv(D / "revision_experiments/E3_repeated_cv/results/e3_summary.csv")
    rows = []
    for _, r in e3.iterrows():  # E3 stores ISS minus reference; the paper reports reference minus comparator throughout
        if r.metric not in ("accuracy", "macro_f1", "macro_auc", "mid_recall", "high_recall"):
            continue
        s = s3[s3.setting == r.setting]
        rows.append({"protocol": {"row_level": "10 x 10 row-level", "grouped": "5 x 5 profile-grouped"}[r.setting], "comparison": "reference - ISS", "metric": r.metric,
                     "reference_mean": s[s.method.str.startswith("Reference")][f"{r.metric}_mean"].iloc[0], "comparator_mean": s[s.method.str.startswith("ISS")][f"{r.metric}_mean"].iloc[0],
                     "difference": -r.difference_iss_minus_reference, "ci_low": -r.corrected_95ci_high, "ci_high": -r.corrected_95ci_low, "p": r.two_sided_p, "n_resamples": r.n_resamples})
    return pd.concat([t, pd.DataFrame(rows)], ignore_index=True)


TESTS = load_tests()
PROTO = {"g": "5 x 5 profile-grouped", "r": "10 x 10 row-level", "garg": "Garg et al., 3 x 5 grouped, 1,014 rows"}
COMP = {"plain": "Plain stacking", "pub": "Published ensemble", "lr": "Logistic regression", "lrw": "Logistic regression, class-weighted",
        "ruleA": "Clinical rule A (any criterion: high)", "ruleB": "Clinical rule B (count of criteria)", "iss": "ISS", "xgb": "XGBoost of Garg et al.", "tuned": "Plain stacking, tuned medium-risk threshold"}
MKEY = {"mid": "mid_recall", "f1": "macro_f1", "high": "high_recall", "acc": "accuracy", "auc": "macro_auc"}


def test(proto, comp, metric):
    s = TESTS[(TESTS.protocol == PROTO[proto]) & (TESTS.comparison == f"reference - {COMP[comp]}") & (TESTS.metric == MKEY[metric])]
    return s.iloc[0] if len(s) else None


def values():
    v = {  # numbers of the verified December manuscript (checked by verify_manuscript.py against the result files)
        "acc_orig_ens": "87.8", "acc_orig_ens_sd": "2.6", "acc_dedup_ens": "65.3", "mid_orig_ens": "0.85", "mid_dedup_ens": "0.21",
        "acc_orig_rf": "70.0", "acc_dedup_rf": "72.1", "overlap_orig": "85.0", "overlap_dedup": "13.0",
        "ens_xgb_diff": "0.4", "ens_xgb_p": "0.58", "ens_cat_diff": "1.5", "ens_cat_p": "0.14",
        "mid_plain": "0.180", "mid_ref": "0.312", "auc_plain": "0.799", "auc_ref": "0.802", "low_plain": "0.936", "low_ref": "0.871",
        "iss_mid_single": "0.385", "impl_acc": "0.729", "impl_f1": "0.668", "impl_mid": "0.352",
        "pub_acc_single": "0.653", "ref_acc_single": "0.726", "ref_acc_gu": "0.724",
        "tau_rand": "0.93", "same1_rand": "85.4", "faith_ratio": "3.5", "bg_normal_share": "84.7", "bg_100_share": "8.0", "bg_all_share": "13.3",
        "rel_auc_ref": "0.879", "rel_auc_iss": "0.808", "rel_auc_ref_nd": "0.881", "rel_auc_iss_nd": "0.811", "rel_auc_pub": "0.893", "rel_sens_pub": "0.648",
        "rel_meanp_ref": "0.33", "rel_prev": "0.44", "rel_int_ref": "0.853"}
    gc = pd.read_csv(RES / "grouped_comparators.csv")
    v["pub_acc_gu"] = f3(gc[(gc.protocol.str.startswith("Grouped unique")) & (gc.model == "Published ensemble")].accuracy_mean.iloc[0])
    for p in PROTO:
        for c in COMP:
            for m in MKEY:
                r = test(p, c, m)
                if r is not None:
                    v[f"c1_{p}_{c}_{m}"] = test_text(r)
                    v[f"{c}_{m}_{p}"] = f3(r.comparator_mean); v[f"ref_{m}_{p}"] = f3(r.reference_mean)
    v["abs_c1_g_plain_mid"] = v["c1_g_plain_mid"].replace("95% CI ", "95% CI ")
    v["abs_c1_garg_plain_mid"] = v["c1_garg_plain_mid"]
    rc = pd.read_csv(RES / "related_cohort_recalibration.csv")
    g = lambda m, ver, col: rc[(rc.model == m) & (rc.version == ver)][col].iloc[0]  # noqa: E731
    v["rel_sens05_ref"] = f3(g("Class-weighted reference", "original, P(high) >= 0.5", "sensitivity"))
    v["rel_spec05_ref"] = f3(g("Class-weighted reference", "original, P(high) >= 0.5", "specificity"))
    v["recal_sens_ref"] = f3(g("Class-weighted reference", "intercept-recalibrated, P(high) >= 0.5", "sensitivity"))
    v["recal_spec_ref"] = f3(g("Class-weighted reference", "intercept-recalibrated, P(high) >= 0.5", "specificity"))
    v["recal_brier_ref"] = f3(g("Class-weighted reference", "intercept-recalibrated, P(high) >= 0.5", "brier"))
    dc = pd.read_csv(RES / "decision_curve_uncertainty.csv"); e4 = dc[dc.source == "E4 single split"]
    q = lambda m, t: e4[(e4.model == m) & (e4.threshold.round(2) == t)].iloc[0]  # noqa: E731
    v["dca_ref_refer20"] = f"{q('Class-weighted reference', 0.2).referrals_per_100:.0f}"
    r = q("ISS", 0.3); v["dca_iss_refer30"] = f"{r.referrals_per_100:.1f}"
    v["dca_iss_gain30"] = f"{f3(r.gain_over_best_default)} (95% bootstrap interval {f3(r.gain_low)} to {f3(r.gain_high)})"
    rv = dc[dc.source == "10 x 10 repeated CV"]
    if len(rv):
        ref = rv[rv.model == "Reference class-weighted stack"]
        v["rcv_ref_max_gain"] = f3(ref.gain_over_best_default.max())
        v["rcv_ref_refer20"] = f"{ref[ref.threshold.round(2) == 0.2].referrals_per_100.iloc[0]:.1f}"
        v["rcv_ref_refer30"] = f"{ref[ref.threshold.round(2) == 0.3].referrals_per_100.iloc[0]:.1f}"
        pl = rv[(rv.model == "Plain stacking") & (rv.threshold.round(2) == 0.3)].iloc[0]
        v["rcv_plain_nb30"] = f3(pl.net_benefit); v["rcv_all30"] = f3(pl.treat_all); v["rcv_plain_refer30"] = f"{pl.referrals_per_100:.1f}"
    for p, s in (("g", "grouped"), ("r", "row_level")):
        f10 = R7 / f"r10_{s}_fold_metrics.csv"
        if f10.exists():
            fac = pd.read_csv(f10).mid_factor; v[f"tuned_factor_{p}"] = f"{fac.median():.1f}"; v[f"tuned_factor_range_{p}"] = f"{fac.min():.1f}–{fac.max():.1f}"
    r11 = R7 / "r11_enlarged_background.json"
    if r11.exists():
        j = json.load(open(r11))
        for key, name in (("enl", "234 clinically normal (enlarged)"), ("d40", "40 drawn from the enlarged set")):
            x = j[name]; c = x["cards of the final model"]
            v[f"same1_{key}"] = f"{100 * x['records whose top feature is the same in all 10 models']:.1f}"
            v[f"jac_{key}"] = f"{x['per-record top-3 Jaccard, mean']:.2f}"; v[f"tau_{key}"] = f"{x['global ranking Kendall tau, mean over 45 fold pairs']:.2f}"
            v[f"{key}_changed"] = f"{100 * c['top3_changed_vs_50_random_share']:.1f}"; v[f"{key}_abn"] = f"{100 * c['abnormal_pushes_high_share']:.1f}"
            v[f"{key}_rule"] = f"{100 * c['safety_rule_share']:.1f}"
    r8 = R7 / "r8_background_stability.json"
    if r8.exists():
        j = json.load(open(r8)); n = j["40 clinically normal"]; a = j["50 random"]
        v["tau_norm"] = f"{n['global ranking Kendall tau, mean over 45 fold pairs']:.2f}"
        v["same1_norm"] = f"{100 * n['records whose top feature is the same in all 10 models']:.1f}"
        v["jac_norm"] = f"{n['per-record top-3 Jaccard, mean']:.2f}"; v["jac_rand"] = f"{a['per-record top-3 Jaccard, mean']:.2f}"
        v["top_norm"] = ", ".join(sorted(set(n["most important feature per fold"])))
        v["tau_rand_r8"] = f"{a['global ranking Kendall tau, mean over 45 fold pairs']:.2f}"
    return v


V = values()


# ----------------------------------------------------------------------------------------------------------- tables
def T(header, rows, note="", widths=None, bold_rows=()):
    return {"header": header, "rows": rows, "note": note, "widths": widths, "bold_rows": bold_rows}


def old_tables():
    return [[[c.text for c in r.cells] for r in t.rows] for t in docx.Document(str(OLD)).tables]


OT = old_tables()


def fix(s):
    return s.replace("Mid recall", "Medium R.").replace("-0.", MINUS + "0.")


def main_tables():
    tb = {}
    t0 = OT[0]
    tb["comp"] = ("Comparison with the closest studies", T(t0[0], [[r[0].replace("[2]", "[@malde2025]").replace("[11]", "[@garg2026]").replace("[25]", "[@yesmin2026]")] + r[1:] for r in t0[1:]],
                  "Entries for [@yesmin2026] are from the preprint. “Not mentioned”: the text does not address the point.", widths=[3.0, 2.3, 1.9, 2.6, 2.2, 4.0]))
    tb["repro"] = ("Published versus reproduced test accuracy (%)", T(OT[1][0], OT[1][1:],
                   "Tab. 3: stratified 80/20 split; Tab. 2: random 80/20 split (seed 42) of [@malde2025]. ^a^Not seeded by the authors; the published value occurs in 14 (Tab. 3) and 10 (Tab. 2) of 50 seeds. "
                   "^b^The paper’s Table 2 CatBoost row is identical to its Table 3 row. Random forest uses 179 trees with log2 features in Tab. 3 and the authors’ base-code settings in Tab. 2; the other setting gives 85.2 and 80.8.", widths=[4.4, 2.8, 2.8, 2.8, 2.8]))
    tb["repro"][1]["rows"] = [[r[0].replace("Decision treea", "Decision tree^a^")] + [c.replace("84.7b", "84.7^b^").replace("�", "—") for c in r[1:]] for r in tb["repro"][1]["rows"]]
    tb["dup"] = ("Ten-fold cross-validation before and after removing duplicates", T([fix(c) for c in OT[2][0]], OT[2][1:], "Accuracy in %. Orig.: 1,014 records; dedup.: 452 unique records; Medium R.: medium-risk recall.", widths=[4.0, 2.6, 2.6, 3.2, 3.2]))
    tb["single"] = ("Initial leakage-safe 10-fold cross-validation on the 452 unique records (descriptive)", T(OT[3][0], [[c.replace("�", "±") for c in r] for r in OT[3][1:]],
                    "Means ± SD over the ten folds of one split. AUC: macro one-vs-rest; R.: recall. ISS: internally selected stack (secondary, exploratory).", widths=[4.0, 2.4, 2.4, 2.4, 2.4, 2.4]))
    rows = []
    spec = [("g", "5 × 5 profile-grouped (primary)", ["plain", "tuned", "pub", "lrw", "ruleB", "iss"]), ("r", "10 × 10 row-level", ["plain", "tuned", "pub", "lrw", "ruleB", "iss"]),
            ("garg", "Garg et al., 3 × 5 grouped, 1,014 rows", ["plain", "pub", "xgb"])]
    label = {"plain": "Plain stacking", "tuned": "Plain stacking, tuned threshold", "pub": "Published ensemble", "lrw": "Logistic regression, class-weighted", "ruleB": "Clinical rule B", "iss": "ISS", "xgb": "XGBoost of Garg et al."}
    bold = []
    for p, plab, comps in spec:
        if test(p, "plain", "mid") is None:
            rows.append([plab, "(pending)", "", "", ""]); continue
        for c in comps:
            cells = [plab if c == comps[0] else "", label[c]]
            if test(p, c, "mid") is None:
                continue
            for m in ("mid", "f1", "high"):
                r = test(p, c, m); cells.append(test_text(r, short=True) + chr(10) + pfmt(r.p))
            rows.append(cells)
            if p == "g" and c == "plain":
                bold.append(len(rows) - 1)
    tb["corrected"] = ("Corrected repeated cross-validation: class-weighted reference minus each comparator", T(
        ["Protocol", "Comparator", "Medium-risk recall", "Macro-F1", "High-risk recall"], rows,
        "Difference [95% CI] and p-value; positive values favour the reference. Confidence intervals and p-values: Nadeau–Bengio corrected resampled t-test [@nadeau2003] over 25 (grouped), 100 (row-level) or 15 (Garg et al.) folds. "
        "Bold: the declared primary comparison. Clinical rule B: number of criteria met (systolic ≥140 mmHg, diastolic ≥90 mmHg, blood sugar ≥7.8 mmol/L, temperature ≥100.4 °F): none, low; one, medium; two or more, high. "
        "All comparators, metrics and absolute means: Supplementary Table {supp:alltests}.", widths=[2.3, 2.7, 3.7, 3.7, 3.7], bold_rows=bold))
    gc = pd.read_csv(RES / "grouped_comparators.csv")
    ms = lambda s, m: f"{s[m + '_mean']:.3f} ± {s[m + '_std']:.3f}"  # noqa: E731
    g_rows = [r for r in OT[5][1:]]
    out = []
    for r in g_rows:
        out.append(r)
        if r[1] == "ISS" and not r[0].startswith("Initial"):
            for lab in ("Published ensemble", "Plain stacking"):
                s = gc[(gc.protocol == r[0]) & (gc.model == lab)].iloc[0]; out.append([r[0], lab, ms(s, "accuracy"), ms(s, "macro_f1"), ms(s, "mid_recall")])
        if r[1] == "ISS" and r[0].startswith("Initial"):
            out.append([r[0], "Published ensemble", "0.653 ± 0.043", "0.576 ± 0.064", "0.215 ± 0.159"])
            out.append([r[0], "Plain stacking", "0.728 ± 0.037", "0.627 ± 0.050", "0.180 ± 0.083"])
    prev = None
    for r in out:
        lab = r[0]; r[0] = lab if lab != prev else ""; prev = lab
    tb["grouped"] = ("Single-split results under three validation protocols", T(OT[5][0], out,
                     "Means ± SD over folds (10, 10 and 3 × 5 folds). Grouped cross-validation keeps all records with identical vital signs in the same fold. "
                     "Inference for these comparisons uses the repeated, corrected tests of Table @tab:corrected.", widths=[4.4, 3.6, 2.7, 2.7, 2.7]))
    x = [
        ["Stability across 10 fold models, 50 random records (main analysis)", f"Kendall τ {V['tau_rand']}; top-3 Jaccard {V.get('jac_rand', '0.86')}; first reason identical in all models for {V['same1_rand']}% of records; blood sugar ranked first in all models"],
        ["Stability across 10 fold models, 40 clinically normal records", f"Kendall τ {V.get('tau_norm', '(pending)')}; top-3 Jaccard {V.get('jac_norm', '(pending)')}; first reason identical in all models for {V.get('same1_norm', '(pending)')}% of records"],
        ["Stability across 10 fold models, 234 clinically normal records (enlarged with the related cohort)", f"Kendall τ {V.get('tau_enl', '(pending)')}; top-3 Jaccard {V.get('jac_enl', '(pending)')}; first reason identical in all models for {V.get('same1_enl', '(pending)')}% of records"],
        ["Background sensitivity (top-3 reasons changed, relative to the 50-record background)", f"100 random: 36/452 cards (8.0%); all 452: 60/452 (13.3%); 40 clinically normal: 383/452 (84.7%)"],
        ["Abnormal readings pushing toward high risk", "57.3% with the 50-record background; 72.7% with the clinically normal background"],
        ["Safety rule (50-record background)", "68/452 cards (15.0%); 24/68 misclassified (35.3%) versus 27.4% overall; Fisher’s exact test p = 0.14"],
        ["Faithfulness, top-1 feature masked (50 random draws per record)", "Mean change in P(high) 0.219 versus 0.062 for a random feature; Wilcoxon p < 0.001"]]
    tb["xai"] = ("Evaluation of the explanations of the class-weighted reference (452 records)", T(["Check", "Result"], x,
                 "Clinically normal records: age 20–34 years, systolic pressure <120 mmHg, diastolic pressure <80 mmHg, blood sugar <7.8 mmol/L, temperature <100.4 °F and heart rate ≤100 bpm (all 40 unique records meeting these limits). "
                 "Misclassification uses out-of-fold predictions. Full results: Supplementary Table {supp:xai_full}.", widths=[6.0, 11.0]))
    rc = pd.read_csv(RES / "related_cohort_recalibration.csv")
    rel = [r for r in OT[8][1:]]
    for m, lab in (("Class-weighted reference", "Reference"), ("ISS", "ISS")):
        s = rc[(rc.model == m) & (rc.version == "intercept-recalibrated, P(high) >= 0.5")].iloc[0]
        rel.append([f"{lab}; intercept-recalibrated, P(high) ≥ 0.5 (n = 900)", f3(s.auc), "—", f3(s.sensitivity), f3(s.specificity), "—"])
    tb["related"] = ("Related-cohort comparison on 900 records (not an independent external validation)", T(OT[8][0], rel,
                     "High risk versus not high risk. Sensitivity, specificity and F1 refer to the high-risk class (largest class probability, except in the recalibrated rows). "
                     "Recalibration shifts the intercept of logit P(high) so that the mean prediction equals the cohort prevalence (0.442); it uses the cohort’s own outcomes and is optimistic. "
                     "Full results: Supplementary Table {supp:recal}.", widths=[6.4, 2.2, 2.0, 2.2, 2.2, 1.6]))
    return tb


# ----------------------------------------------------------------------------------------------------------- docx helpers
def setup(doc, lines=True):
    s = doc.sections[0]; s.page_height, s.page_width = Cm(29.7), Cm(21.0)
    s.left_margin = s.right_margin = Cm(2.5); s.top_margin = s.bottom_margin = Cm(2.5)
    ln = OxmlElement("w:lnNumType"); ln.set(qn("w:countBy"), "1"); ln.set(qn("w:restart"), "continuous"); ln.set(qn("w:distance"), "283")
    if lines:
        s._sectPr.append(ln)
    st = doc.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(12)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    pf = st.paragraph_format; pf.line_spacing_rule = WD_LINE_SPACING.DOUBLE; pf.space_after = Pt(0); pf.space_before = Pt(0)
    for h, size in (("Heading 1", 14), ("Heading 2", 12), ("Title", 16)):
        hs = doc.styles[h]; hs.font.name = "Times New Roman"; hs.font.size = Pt(size); hs.font.bold = True; hs.font.italic = h == "Heading 2" and False
        hs.font.color.rgb = None; rpr = hs.element.get_or_add_rPr(); rf = rpr.find(qn("w:rFonts"))
        if rf is None:
            rf = OxmlElement("w:rFonts"); rpr.append(rf)
        for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
            rf.set(qn(a), "Times New Roman")
        for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
            if rf.get(qn(a)) is not None:
                del rf.attrib[qn(a)]
        hs.paragraph_format.space_before = Pt(12); hs.paragraph_format.space_after = Pt(6); hs.paragraph_format.line_spacing_rule = WD_LINE_SPACING.DOUBLE
    # page numbers in the footer
    p = s.footer.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for kind, txt in (("begin", None), (None, "PAGE"), ("end", None)):
        r = p.add_run()
        if kind:
            e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), kind); r._r.append(e)
        else:
            e = OxmlElement("w:instrText"); e.set(qn("xml:space"), "preserve"); e.text = txt; r._r.append(e)


TOK = re.compile(r"(\*\*.+?\*\*|\^[^^]+?\^|~[^~]+?~)")


def runs(p, text, bold=False, size=None, italic=False):
    for part in TOK.split(text):
        if not part:
            continue
        b, sup, sub = bold, False, False
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            part, b = part[2:-2], True
        elif part.startswith("^") and part.endswith("^") and len(part) > 2:
            part, sup = part[1:-1], True
        elif part.startswith("~") and part.endswith("~") and len(part) > 2:
            part, sub = part[1:-1], True
        r = p.add_run(part); r.bold = b or None; r.italic = italic or None
        if sup:
            r.font.superscript = True
        if sub:
            r.font.subscript = True
        if size:
            r.font.size = Pt(size)
    return p


class Cites:
    def __init__(self, bib):
        self.bib, self.order = bib, []

    def num(self, k):
        if k not in self.bib:
            raise KeyError(f"unknown reference key {k}")
        if k not in self.order:
            self.order.append(k)
        return self.order.index(k) + 1

    def sub(self, text):
        def rep(m):
            ns = sorted(self.num(k.strip().lstrip("@")) for k in m.group(1).split(";"))
            out, i = [], 0
            while i < len(ns):
                j = i
                while j + 1 < len(ns) and ns[j + 1] == ns[j] + 1:
                    j += 1
                out.append(f"{ns[i]}–{ns[j]}" if j - i >= 2 else (f"{ns[i]}, {ns[j]}" if j == i + 1 else f"{ns[i]}"))
                i = j + 1
            return "[" + ", ".join(out) + "]"
        return re.sub(r"\[(@[^\]]+)\]", rep, text)


def order_supplement(body):
    """Reorder the {{TABLE:..}} and {{FIG:..}} placeholders of a supplement so that their sequence follows SUPP."""
    out = list(body)
    for pat in (r"\{\{TABLE:(\w+)\}\}", r"\{\{FIG:(\w+)\}\}"):
        idx = [i for i, ln in enumerate(out) if re.fullmatch(pat, ln.strip())]
        keys = sorted((re.fullmatch(pat, out[i].strip()).group(1) for i in idx), key=lambda k: int(SUPP[k][1:]))
        for i, k in zip(idx, keys):
            out[i] = pat.replace(r"\{\{", "{{").replace(r"\}\}", "}}").replace(r"(\w+)", k)
    return out


SUPP = {}   # supplementary item key -> "S<n>", numbered in order of first mention in the main text (assign_supp)
SUPP_FIGS = {"dup", "midfolds", "faith", "related"}


def assign_supp(src, tables, figures, supp_order):
    """Number supplementary tables and figures (separately) in order of first mention in the main text, table notes and
    figure captions included at the place where the table or figure appears. Items never mentioned follow in supp_order."""
    seen = []
    for ln in Path(src).read_text(encoding="utf-8").splitlines():
        m = re.fullmatch(r"\{\{TABLE:(\w+)\}\}", ln.strip()); f = re.fullmatch(r"\{\{FIG:(\w+)\}\}", ln.strip())
        txt = (tables[m.group(1)][0] + " " + tables[m.group(1)][1]["note"]) if m else (figures[f.group(1)]["caption"] if f else ln)
        seen += [k for k in re.findall(r"\{supp:(\w+)\}", txt) if k not in seen]
    seen += [k for k in supp_order if k not in seen]
    SUPP.clear(); nt = nf = 0
    for k in seen:
        if k in SUPP_FIGS:
            nf += 1; SUPP[k] = f"S{nf}"
        else:
            nt += 1; SUPP[k] = f"S{nt}"
    return dict(SUPP)


def fill(text, missing):
    def rep(m):
        k = m.group(1)
        if k not in V:
            missing.add(k); return f"[[{k}]]"
        return V[k]

    def rep_s(m):
        if m.group(1) not in SUPP:
            missing.add("supp:" + m.group(1)); return f"[[supp:{m.group(1)}]]"
        return SUPP[m.group(1)]
    return re.sub(r"\{supp:([A-Za-z0-9_]+)\}", rep_s, re.sub(r"\{v:([A-Za-z0-9_]+)\}", rep, text))


def border(cell, **kw):
    tcPr = cell._tc.get_or_add_tcPr(); b = tcPr.find(qn("w:tcBorders"))
    if b is None:
        b = OxmlElement("w:tcBorders"); tcPr.append(b)
    for edge, val in kw.items():
        e = OxmlElement(f"w:{edge}"); e.set(qn("w:val"), val); e.set(qn("w:sz"), "8"); e.set(qn("w:space"), "0"); e.set(qn("w:color"), "000000"); b.append(e)


def mark9(p):
    ppr = p._p.get_or_add_pPr(); r = OxmlElement("w:rPr"); sz = OxmlElement("w:sz"); sz.set(qn("w:val"), "18"); r.append(sz); ppr.append(r)


def single(p, after=0):
    pf = p.paragraph_format; pf.line_spacing_rule = WD_LINE_SPACING.SINGLE; pf.space_after = Pt(after); pf.space_before = Pt(0)


def no_lines(p):
    e = OxmlElement("w:suppressLineNumbers"); p._p.get_or_add_pPr().append(e)


def add_table(doc, num, caption, t, cites, missing):
    p = doc.add_paragraph(); single(p, 4); p.paragraph_format.keep_with_next = True
    runs(p, f"**Table {num}** ", size=10); runs(p, caption, size=10)
    hdr = t["header"]; tab = doc.add_table(rows=1 + len(t["rows"]), cols=len(hdr)); tab.alignment = WD_TABLE_ALIGNMENT.CENTER
    tab.autofit = t["widths"] is None
    if t["widths"]:
        lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "fixed"); tab._tbl.tblPr.append(lay)
    for i, row in enumerate([hdr] + t["rows"]):
        for j, txt in enumerate(row):
            c = tab.cell(i, j); c.text = ""; q = c.paragraphs[0]; single(q); q.paragraph_format.keep_with_next = i < len(t["rows"]); mark9(q)
            runs(q, cites.sub(fill(txt, missing)), bold=(i == 0) or (i - 1 in t["bold_rows"]), size=9)
            if t["widths"]:
                c.width = Cm(t["widths"][j])
            if i == 0:
                border(c, top="single", bottom="single")
            if i == len(t["rows"]):
                border(c, bottom="single")
    if t["note"]:
        p = doc.add_paragraph(); single(p, 10); runs(p, cites.sub(fill(t["note"], missing)), size=9)
    else:
        doc.paragraphs[-1].paragraph_format.space_after = Pt(10)


def add_figure(doc, num, caption, img=None, cards=None, cites=None, missing=None, width=15.0):
    if img:
        p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; single(p, 4); p.add_run().add_picture(str(img), width=Cm(width)); p.paragraph_format.keep_with_next = True
    if cards is not None:
        tab = doc.add_table(rows=1, cols=1); tab.alignment = WD_TABLE_ALIGNMENT.CENTER; c = tab.cell(0, 0); c.width = Cm(15.5)
        border(c, top="single", bottom="single", left="single", right="single")
        first = c.paragraphs[0]._p
        for el in cards:
            e = copy.deepcopy(el); first.addprevious(e)
        first.getparent().remove(first)
        for q in c.paragraphs:
            single(q, 2)
            for r in q.runs:
                r.font.size = Pt(10); r.font.name = "Times New Roman"
    p = doc.add_paragraph(); single(p, 10); runs(p, f"**Fig. {num}** ", size=10); runs(p, cites.sub(fill(caption, missing)), size=10)


def old_equations():
    d = docx.Document(str(OLD)); eqs = []
    for p in d.paragraphs:
        if p._p.findall(".//" + qn("m:oMath")):
            eqs.append(p._p)
    return eqs


def old_cards():
    d = docx.Document(str(OLD)); t = d.tables[7]
    return [p._p for p in t.cell(0, 0).paragraphs]


# ----------------------------------------------------------------------------------------------------------- build
def build(src, out, tables, figures, bib, supplement=False, lines=True):
    doc = docx.Document(); setup(doc, lines); cites = Cites(bib); missing = set()
    lines = src.read_text(encoding="utf-8").splitlines()
    meta = {}; body = []
    for ln in lines:
        if ln.startswith("%"):
            continue
        if ln.startswith("@"):
            k, _, val = ln[1:].partition(" "); meta.setdefault(k, []).append(val)
        else:
            body.append(ln)
    # numbering of tables and figures in order of placeholders
    if supplement and SUPP:
        body = order_supplement(body)
    tnum = {}; fnum = {}
    prefix = "S" if supplement else ""
    for ln in body:
        for k in re.findall(r"\{\{TABLE:(\w+)\}\}", ln):
            tnum[k] = f"{prefix}{len(tnum) + 1}"
        for k in re.findall(r"\{\{FIG:(\w+)\}\}", ln):
            fnum[k] = f"{prefix}{len(fnum) + 1}"

    def refs(text):
        text = re.sub(r"@tab:(\w+)", lambda m: tnum[m.group(1)], text)
        return re.sub(r"@fig:(\w+)", lambda m: fnum[m.group(1)], text)

    # title page
    p = doc.add_paragraph(style="Title"); single(p, 12); runs(p, meta["title"][0], bold=True, size=16)
    for b in doc.styles["Title"].element.findall(".//" + qn("w:pBdr")):
        b.getparent().remove(b)
    for k in ("authors", "affil", "corr", "emails"):
        for val in meta.get(k, []):
            p = doc.add_paragraph(); single(p, 6); runs(p, val, size=12 if k == "authors" else 11, bold=k == "authors")
    if "abstract" in meta:
        p = doc.add_paragraph(); single(p, 6); p.paragraph_format.space_before = Pt(12); runs(p, "**Abstract**")
        words = 0
        for val in meta["abstract"]:
            head, _, txt = val.partition("|"); txt = cites.sub(fill(txt, missing)); words += len((head + " " + txt).split())
            p = doc.add_paragraph(); runs(p, f"**{head}** "); runs(p, txt)
        print("abstract words:", words)
    if "keywords" in meta:
        p = doc.add_paragraph(); p.paragraph_format.space_before = Pt(6); runs(p, "**Keywords** "); runs(p, meta["keywords"][0].replace(";", " ·"))
    h1 = h2 = 0; eqs = old_equations() if not supplement else []
    for ln in body:
        s = ln.strip()
        if not s:
            continue
        if s.startswith("#* "):
            doc.add_paragraph(s[3:], style="Heading 1")
            if s[3:] == "References":
                for i, k in enumerate(cites.order, 1):
                    p = doc.add_paragraph(); single(p, 4); p.paragraph_format.left_indent = Cm(0.8); p.paragraph_format.first_line_indent = Cm(-0.8)
                    runs(p, f"{i}.\t{bib[k]}", size=11)
            continue
        if s.startswith("## "):
            h2 += 1; doc.add_paragraph(f"{h1}.{h2} {s[3:]}", style="Heading 2"); continue
        if s.startswith("# "):
            h1 += 1; h2 = 0; doc.add_paragraph(f"{h1} {s[2:]}", style="Heading 1"); continue
        m = re.fullmatch(r"\{\{TABLE:(\w+)\}\}", s)
        if m:
            cap, t = tables[m.group(1)]; add_table(doc, tnum[m.group(1)], refs(cap), {**t, "note": refs(t["note"]), "rows": [[refs(c) for c in r] for r in t["rows"]]}, cites, missing); continue
        m = re.fullmatch(r"\{\{FIG:(\w+)\}\}", s)
        if m:
            f = figures[m.group(1)]; add_figure(doc, fnum[m.group(1)], refs(f["caption"]), img=f.get("img"), cards=f.get("cards"), cites=cites, missing=missing, width=f.get("width", 15.0)); continue
        m = re.fullmatch(r"\{\{EQ:(\d)\}\}", s)
        if m:
            src_p = eqs[int(m.group(1)) - 1]; p = doc.add_paragraph()
            p.paragraph_format.tab_stops.add_tab_stop(Cm(8.0), WD_TAB_ALIGNMENT.CENTER); p.paragraph_format.tab_stops.add_tab_stop(Cm(16.0), WD_TAB_ALIGNMENT.RIGHT)
            p.add_run("\t")
            for om in src_p.findall(".//" + qn("m:oMath")):
                p._p.append(copy.deepcopy(om))
            p.add_run(f"\t({m.group(1)})"); continue
        if s.startswith("- "):
            p = doc.add_paragraph(style="List Bullet"); runs(p, cites.sub(fill(refs(s[2:]), missing))); continue
        p = doc.add_paragraph(); p.paragraph_format.first_line_indent = Cm(0.6) if not (s.startswith("**") or s.startswith("where ")) else None
        runs(p, cites.sub(fill(refs(s), missing)))
    doc.core_properties.title = meta["title"][0]; doc.core_properties.author = "Lakshya Singh, Bhuwan Bhaskar, Dinesh Tiwari"
    doc.save(str(out)); print("saved", out, "| missing values:", sorted(missing) or "none", "| references:", len(cites.order))
    return missing


if __name__ == "__main__":
    from bib import BIB
    from supplement_tables import supp_tables
    figs = {"workflow": {"img": D / "figures/fig1_workflow.png", "caption": "Overview of the study. Left: main pipeline; right: the analysis attached to each stage.", "width": 15.5},
            "cards": {"cards": old_cards(), "caption": "Explanation cards of the class-weighted reference. (a) Illustrative reading; (b) a record of the dataset (true label: medium risk) for which the safety rule replaced a misleading sentence. ▲ marks a sentence set by the safety rule; all other sentences follow the model explanation."},
            "dca": {"img": D / "figures/fig3_springer_calibration_decision_curve.png", "caption": "Calibration and decision curves for the class-weighted reference and the ISS. (a) Out-of-fold calibration of P(high), n = 452. (b) Calibration of P(high) on the related cohort, n = 900. (c) Net benefit of referring medium- or high-risk women, out-of-fold, n = 452, with 95% bootstrap bands (2,000 resamples). Repeated-CV curves and referrals per 100 women: Supplementary Table {supp:dca}.", "width": 13.0}}
    figs["workflow"]["img"] = D / "figures/fig1_workflow_v2.png"
    figs["workflow"]["caption"] = "Overview of the study. Left: main pipeline; right: the analyses attached to each step; dashed boxes: secondary analyses."
    mt = main_tables()
    supp_keys = re.findall(r"\{\{(?:TABLE|FIG):(\w+)\}\}", (HERE / "supplement.md").read_text(encoding="utf-8"))
    print("supplementary numbering:", assign_supp(HERE / "paper.md", mt, figs, supp_keys))
    json.dump(SUPP, open(HERE / "supp_numbers.json", "w"), indent=1)
    m1 = build(HERE / "paper.md", HERE / "Maternal_Risk_Springer.docx", mt, figs, BIB)
    st, sf = supp_tables(D, V, OT, test, TESTS)
    V["fmt_intro"] = "The manuscript has been converted to the Springer Nature format."
    V["fmt_c5"] = ("The manuscript is converted to a single-column, double-spaced layout with continuous line numbers, Keywords (six) and Springer-style references. "
                   "The Statements and declarations section now includes CRediT roles for each named author, an AI-use statement, and data and code availability.")
    if (HERE / "response.md").exists():   # response letter: not part of the public repository
        build(HERE / "response.md", HERE / "Response_to_third_review.docx", {}, {}, BIB, lines=False)
    m2 = build(HERE / "supplement.md", HERE / "Maternal_Risk_Supplementary_Information.docx", st, sf, BIB, supplement=True)
