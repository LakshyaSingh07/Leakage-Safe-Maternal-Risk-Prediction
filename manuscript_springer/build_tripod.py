"""TRIPOD+AI checklist (Collins et al., BMJ 2024;385:e078378) with the location of each item in the Springer manuscript.

DRAFT for the authors to check against the official checklist before submission. Item texts are short paraphrases.
Usage: python build_tripod.py <python-docx dir>
"""
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
import docx  # noqa: E402
from docx.enum.section import WD_ORIENT  # noqa: E402
from docx.shared import Cm, Pt  # noqa: E402

M, S = "Main text", "Supplementary Information"
ITEMS = [
    ("Title", "1", "Identify the study as developing or evaluating a prediction model, the target population and the outcome", "Title (reproduction study of maternal risk prediction from vital signs)"),
    ("Abstract", "2", "See TRIPOD+AI for Abstracts checklist", "Structured abstract (Background, Methods, Results, Conclusions)"),
    ("Background", "3a", "Healthcare context and rationale for the model", "Sect. 1, paragraphs 1–2"),
    ("", "3b", "Target population and place of the model in the care pathway", "Sect. 1 (rural screening, mobile health); Sect. 5 (not ready for deployment)"),
    ("", "3c", "Known health inequalities between groups", "Not assessed: the data contain no sociodemographic variables (Sect. 5, Limitations)"),
    ("Objectives", "4", "Study objectives, including development and/or validation", "Sect. 1, audit questions and contributions"),
    ("Data", "5a", "Sources of data and why they were chosen", "Sect. 3.1"),
    ("", "5b", "Dates of data collection", "Not stated in the cited dataset documentation; authors to confirm"),
    ("Participants", "6a", "Study setting, number and location of centres", "Sect. 3.1 (rural Bangladesh; General Hospital, Kurigram)"),
    ("", "6b", "Eligibility criteria", "Sect. 3.1 (all records of the public datasets; exact duplicates removed)"),
    ("", "6c", "Details of any treatments received", "Not available in the datasets (Sect. 5, Limitations)"),
    ("Data preparation", "7", "Data pre-processing and quality checks, consistency across groups", "Sect. 3.1 (duplicates, conflicting profiles, implausible values); Sect. 3.3"),
    ("Outcome", "8a", "Outcome, how and when assessed, rationale", "Sect. 3.1 (assigned risk category; provenance uncertain; not a verified outcome)"),
    ("", "8b", "Qualifications and demographics of outcome assessors", "Not reported by the data source (Sect. 3.1)"),
    ("", "8c", "Blinding of outcome assessment", "Not reported by the data source; the label may depend on the same inputs (Sect. 3.1)"),
    ("Predictors", "9a", "Choice of initial predictors and any pre-selection", "Sect. 3.1 (the six recorded vital signs and age)"),
    ("", "9b", "Definition of predictors and how they were measured", "Sect. 3.1 (units and conversions)"),
    ("", "9c", "Qualifications and demographics of predictor assessors", "Not reported by the data source"),
    ("Sample size", "10", "How the study size was arrived at", "Fixed by the public datasets (1,014 records, 452 unique; 900 related-cohort records), Sect. 3.1"),
    ("Missing data", "11", "How missing data were handled", "No missing values in either dataset (Sect. 3.1)"),
    ("Analytical methods", "12a", "How data were used for development and evaluation", "Sect. 3.3 (row-level, profile-grouped and repeated cross-validation)"),
    ("", "12b", "How predictors were handled", "Sect. 3.4 (raw inputs; standardised for logistic regression; engineered features only in the ISS)"),
    ("", "12c", "Model type, building, hyperparameter tuning and internal validation", "Sect. 3.4; Supplementary Table {supp:ablation}"),
    ("", "12d", "Heterogeneity of estimates and performance across clusters", "Profile-grouped validation, Sect. 3.3; related cohort, Sect. 3.6"),
    ("", "12e", "Performance measures and their rationale", "Sects. 3.6–3.7 (accuracy, macro-F1, macro-AUC, class recalls, calibration, net benefit)"),
    ("", "12f", "Any model updating (e.g. recalibration)", "Sect. 3.6 (intercept-only recalibration on the related cohort, flagged as optimistic)"),
    ("", "12g", "How model predictions were calculated for evaluation", "Sects. 3.4 and 3.6"),
    ("Class imbalance", "13", "Methods used to handle class imbalance and their rationale", "Sect. 3.4 (class-weighted meta-learner, Eqs. 2–3)"),
    ("Fairness", "14", "Approaches to address model fairness", "Not assessed: no sociodemographic variables (Sect. 5, Limitations)"),
    ("Model output", "15", "Model output and any thresholds", "Sects. 3.4–3.6 (category = largest probability; referral score and thresholds)"),
    ("Training versus evaluation", "16", "Differences between development and evaluation data", "Sect. 3.1 (related cohort: binary labels, other hospital, near duplicates)"),
    ("Ethical approval", "17", "Ethics committee and consent", "Statements and declarations (public de-identified data; not required)"),
    ("Funding", "18a", "Sources of funding and role of funders", "Statements and declarations"),
    ("Conflicts of interest", "18b", "Conflicts of interest and financial disclosures", "Statements and declarations"),
    ("Protocol", "18c", "Where the study protocol can be accessed", "No separate protocol; analysis order and pre-specified rules: Supplementary Note “Order of the analyses”"),
    ("Registration", "18d", "Study registration", "Not registered (methodological reproduction study)"),
    ("Data sharing", "18e", "Data availability", "Statements and declarations"),
    ("Code sharing", "18f", "Analytical code availability", "Statements and declarations (GitHub; Zenodo DOI to be added before publication)"),
    ("Patient and public involvement", "19", "Details of patient and public involvement", "None (Sect. 5, Limitations)"),
    ("Participants", "20a", "Flow of participants and numbers with and without the outcome", "Sect. 3.1 (counts by class); Fig. 1"),
    ("", "20b", "Characteristics overall and by data source", "Sect. 3.1; Supplementary Table {supp:normal} (clinically normal subsets)"),
    ("", "20c", "Comparison of development and evaluation data", "Sect. 3.1; Sect. 4.6"),
    ("Model development", "21", "Number of participants and outcome events in each analysis", "Sects. 3.1 and 3.3; table notes"),
    ("Model specification", "22", "Full model details to allow predictions", "Sect. 3.4; code repository"),
    ("Model performance", "23a", "Performance estimates with confidence intervals", "Tables 4–8; Supplementary Tables {supp:iss}, {supp:calib}, {supp:dca}, {supp:recal}, {supp:alltests}"),
    ("", "23b", "Results of any heterogeneity analysis", "Tables 5–6 (row-level versus grouped protocols); Table 8"),
    ("Model updating", "24", "Results of any model updating", "Sect. 4.6; Table 8; Supplementary Table {supp:recal}"),
    ("Interpretation", "25", "Overall interpretation of main results, including fairness", "Sect. 5"),
    ("Limitations", "26", "Limitations, including non-representative sample and overfitting", "Sect. 5, Limitations"),
    ("Usability", "27a", "How poor-quality or unavailable input data should be handled", "Not addressed: research prototype, not for deployment (Sect. 5)"),
    ("", "27b", "Whether users need to interact with the model or need expertise", "Sect. 3.5 and Sect. 5 (cards need clinician-chosen background before use)"),
    ("", "27c", "Future research steps and generalisability", "Sect. 5 (independent data with verified outcomes; clinician rating of cards)"),
]

import json
import re as _re
SUPP = json.load(open(Path(__file__).with_name("supp_numbers.json")))   # written by build_springer.py
ITEMS = [(a, b, c, _re.sub(r"\{supp:(\w+)\}", lambda m: SUPP[m.group(1)], e)) for a, b, c, e in ITEMS]
IEEE = "--ieee" in sys.argv   # IEEE version: Roman section and table numbers
if IEEE:
    import re
    ROM = ["", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX"]; LET = " ABCDEFGHIJ"
    sec = lambda t: ROM[int(t.split(".")[0])] + (f"-{LET[int(t.split('.')[1])]}" if "." in t else "")  # noqa: E731

    def conv(x):
        x = re.sub(r"\b(Sects?)\.\s+(\d(?:\.\d)?)((?:\s*(?:,|and|–)\s*\d(?:\.\d)?)*)",
                   lambda m: ("Secs." if m.group(1) == "Sects" else "Sec.") + " " + sec(m.group(2)) + re.sub(r"\d(?:\.\d)?", lambda n: sec(n.group(0)), m.group(3)), x)
        return re.sub(r"\b(Tables?)\s+(\d)\b((?:\s*(?:,|and|–)\s*\d\b)*)", lambda m: m.group(1) + " " + ROM[int(m.group(2))] + re.sub(r"\d", lambda n: ROM[int(n.group(0))], m.group(3)), x)
    ITEMS = [(a, b, c, conv(e)) for a, b, c, e in ITEMS]

d = docx.Document(); s = d.sections[0]; s.orientation = WD_ORIENT.LANDSCAPE; s.page_width, s.page_height = Cm(29.7), Cm(21.0)
for m in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
    setattr(s, m, Cm(1.8))
st = d.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(10)
d.add_heading("TRIPOD+AI checklist", level=1)
d.add_paragraph("Duplicate Leakage, Class-Weighted Stacking and Safe Explanations for Maternal Risk Prediction from Vital Signs: A Reproduction Study. "
                "Checklist of Collins et al., BMJ 2024;385:e078378. Item descriptions are abbreviated; please complete and check against the official checklist "
                "(https://www.tripod-statement.org) before submission. Sect. = section of the main text.")
p = d.add_paragraph(); r = p.add_run("DRAFT – to be checked by all authors."); r.bold = True
t = d.add_table(rows=1, cols=4); t.style = "Table Grid"
for c, h in zip(t.rows[0].cells, ("Section / topic", "Item", "Checklist item (abbreviated)", "Reported in")):
    c.text = h; c.paragraphs[0].runs[0].bold = True
for sec, item, desc, loc in ITEMS:
    cells = t.add_row().cells
    for c, v in zip(cells, (sec, item, desc, loc)):
        c.text = v
for row in t.rows:
    for c, w in zip(row.cells, (4.0, 1.2, 10.0, 10.8)):
        c.width = Cm(w)
out = Path(__file__).with_name("TRIPOD_AI_checklist_IEEE.docx" if IEEE else "TRIPOD_AI_checklist.docx"); d.save(str(out)); print("saved", out)
