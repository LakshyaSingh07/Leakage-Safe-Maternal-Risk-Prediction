"""IEEE two-column version of the third-review manuscript, from the same sources as build_springer.py.

Same text (paper.md), same numbers ({v:...} from the result files), same tables and figures; only the layout differs:
two columns, Times 10 pt, single spacing, Roman section and table numbers, IEEE reference style (reference texts of the
verified 4 Dec IEEE version), "Abstract—" and "Index Terms—". The Supplementary Information, response letter and TRIPOD+AI
checklist are rebuilt with IEEE numbering.
Usage: python build_ieee.py <final_dir> <python-docx dir>
"""
import copy
import re
import sys

import build_springer as B
from build_springer import Cm, OxmlElement, Pt, WD_ALIGN_PARAGRAPH, WD_LINE_SPACING, WD_TAB_ALIGNMENT, WD_TABLE_ALIGNMENT, qn, docx
from docx.enum.section import WD_SECTION

ROM = ["", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"]
LET = " ABCDEFGHIJ"
HERE = B.HERE
KEYS = ["who2025", "malde2025", "acog2020", "uci", "ahmed2020", "mondal2023", "pavagada2025", "verma2026", "uddin2025", "maldecode", "garg2026", "wolpert1992",
        "breiman2001", "chen2016", "prokhorenkova2018", "sandstrom2021", "li2022", "eberhard2025", "lin2024", "maric2020", "lundberg2017", "ribeiro2016", "ranjbar2024",
        "saleh2024", "yesmin2026", "rudin2019", "hooker2019", "kaufman2012", "kapoor2023", "varma2006", "cawley2010", "nadeau2003", "collins2024", "kapoor2024",
        "snell2020", "mojumdar2024", "mojumdar2025", "he2009", "wilcoxon1945", "platt1999", "frank2001", "dietterich1998", "demsar2006", "pedregosa2011", "sundararajan2020"]


def ieee_bib():
    """Reference texts of the verified 4 Dec IEEE manuscript, keyed by the keys of bib.py (order of that manuscript)."""
    d = docx.Document(str(B.OLD)); refs = {}; on = False
    for p in d.paragraphs:
        if p.text.strip() == "References":
            on = True; continue
        m = re.match(r"\[(\d+)\]\s*(.*)", p.text.strip())
        if on and m:
            refs[int(m.group(1))] = m.group(2).strip()
    assert len(refs) == len(KEYS) == 45, len(refs)
    bib = {k: refs[i + 1] for i, k in enumerate(KEYS)}
    assert "Malde" in bib["malde2025"] and "Garg" in bib["garg2026"] and "Sundararajan" in bib["sundararajan2020"] and "Nadeau" in bib["nadeau2003"]
    bib.update({  # added in the fourth review (D1)
        "vickers2006": "A. J. Vickers and E. B. Elkin, “Decision curve analysis: A novel method for evaluating prediction models,” Med. Decis. Making, vol. 26, no. 6, pp. 565–574, 2006.",
        "vancalster2019": "B. Van Calster, D. J. McLernon, M. van Smeden, L. Wynants, and E. W. Steyerberg, “Calibration: The Achilles heel of predictive analytics,” BMC Med., vol. 17, art. 230, 2019.",
        "steyerberg2019": "E. W. Steyerberg, Clinical Prediction Models: A Practical Approach to Development, Validation, and Updating, 2nd ed. Cham, Switzerland: Springer, 2019.",
        "efron1993": "B. Efron and R. J. Tibshirani, An Introduction to the Bootstrap. New York, NY, USA: Chapman & Hall, 1993."})
    return bib


class CitesIEEE(B.Cites):
    def sub(self, text):
        def rep(m):
            ns = sorted(self.num(k.strip().lstrip("@")) for k in m.group(1).split(";"))
            out, i = [], 0
            while i < len(ns):
                j = i
                while j + 1 < len(ns) and ns[j + 1] == ns[j] + 1:
                    j += 1
                out.append(f"[{ns[i]}]–[{ns[j]}]" if j - i >= 2 else (f"[{ns[i]}], [{ns[j]}]" if j == i + 1 else f"[{ns[i]}]"))
                i = j + 1
            return ", ".join(out)
        return re.sub(r"\[(@[^\]]+)\]", rep, text)


def sec(tok):
    a, _, b = tok.partition(".")
    return ROM[int(a)] + (f"-{LET[int(b)]}" if b else "")


def ieee_secs(text):
    """Section 4.3 -> Section IV-C."""
    return re.sub(r"\b(Sections?|Sects?\.|Secs?\.)\s+(\d(?:\.\d)?)((?:\s*(?:,|and|–)\s*\d(?:\.\d)?)*)",
                  lambda m: ("Sections" if m.group(1) in ("Sections", "Sects.", "Secs.") else "Section") + " " + sec(m.group(2)) +
                  re.sub(r"\d(?:\.\d)?", lambda n: sec(n.group(0)), m.group(3)), text)


def ieee_refs(text):
    """Section and table references of our own documents -> IEEE (Table 5 -> Table V). Not for text citing the base paper's tables."""
    text = ieee_secs(text)
    text = re.sub(r"\b(Tables?)\s+(\d)\b((?:\s*(?:,|and|–)\s*\d\b)*)", lambda m: m.group(1) + " " + ROM[int(m.group(2))] + re.sub(r"\d", lambda n: ROM[int(n.group(0))], m.group(3)), text)
    text = re.sub(r"main-text Table (\d)", lambda m: f"main-text Table {ROM[int(m.group(1))]}", text)
    return text


# ----------------------------------------------------------------------------------------------------------- layout
def set_cols(section, n):
    sp = section._sectPr
    for c in sp.findall(qn("w:cols")):
        sp.remove(c)
    c = OxmlElement("w:cols"); c.set(qn("w:num"), str(n)); c.set(qn("w:space"), "245"); sp.append(c)


def setup(doc):
    s = doc.sections[0]; s.page_height, s.page_width = Cm(27.94), Cm(21.59)
    s.left_margin = s.right_margin = Cm(1.65); s.top_margin = Cm(1.9); s.bottom_margin = Cm(2.54)
    st = doc.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(10); st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    pf = st.paragraph_format; pf.line_spacing_rule = WD_LINE_SPACING.SINGLE; pf.space_after = Pt(0); pf.space_before = Pt(0)
    for h in ("Heading 1", "Heading 2", "Title"):
        hs = doc.styles[h]; hs.font.name = "Times New Roman"; hs.font.color.rgb = None; hs.font.bold = False; hs.font.italic = False
        rpr = hs.element.get_or_add_rPr(); rf = rpr.find(qn("w:rFonts"))
        if rf is None:
            rf = OxmlElement("w:rFonts"); rpr.append(rf)
        for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
            rf.set(qn(a), "Times New Roman")
        for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
            if rf.get(qn(a)) is not None:
                del rf.attrib[qn(a)]
        for b in hs.element.findall(".//" + qn("w:pBdr")):
            b.getparent().remove(b)
        hs.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE; hs.paragraph_format.keep_with_next = True
    h1 = doc.styles["Heading 1"]; h1.font.size = Pt(10); h1.font.small_caps = True; h1.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    h1.paragraph_format.space_before = Pt(8); h1.paragraph_format.space_after = Pt(4)
    h2 = doc.styles["Heading 2"]; h2.font.size = Pt(10); h2.font.italic = True; h2.paragraph_format.space_before = Pt(6); h2.paragraph_format.space_after = Pt(3)
    doc.styles["Title"].font.size = Pt(22); doc.styles["Title"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    lb = doc.styles["List Bullet"]; lb.font.size = Pt(10); lb.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE


def body_par(doc, text, cites, missing, indent=True):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if indent:
        p.paragraph_format.first_line_indent = Cm(0.36)
    B.runs(p, cites.sub(B.fill(text, missing)))
    return p


def add_table(doc, num, caption, t, cites, missing, wide):
    width = 17.9 if wide else 8.8
    if wide:
        set_cols(doc.add_section(WD_SECTION.CONTINUOUS), 1)
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_before = Pt(6); p.paragraph_format.keep_with_next = True
    B.runs(p, f"TABLE {num}", size=8)
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after = Pt(3); p.paragraph_format.keep_with_next = True
    r = p.add_run(cites.sub(B.fill(caption, missing))); r.font.size = Pt(8); r.font.small_caps = True
    hdr = t["header"]; tab = doc.add_table(rows=1 + len(t["rows"]), cols=len(hdr)); tab.alignment = WD_TABLE_ALIGNMENT.CENTER; tab.autofit = False
    lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "fixed"); tab._tbl.tblPr.append(lay)
    if t.get("cell_margin"):   # narrower left/right cell padding (twips) for dense column tables
        mar = OxmlElement("w:tblCellMar")
        for side in ("left", "right"):
            e = OxmlElement(f"w:{side}"); e.set(qn("w:w"), str(t["cell_margin"])); e.set(qn("w:type"), "dxa"); mar.append(e)
        tab._tbl.tblPr.append(mar)
    w = t["widths"] or [1.0] * len(hdr); w = [x * width / sum(w) for x in w]
    for i, row in enumerate([hdr] + t["rows"]):
        for j, txt in enumerate(row):
            c = tab.cell(i, j); c.text = ""; q = c.paragraphs[0]; q.paragraph_format.keep_with_next = i < len(t["rows"]); B.mark9(q)
            B.runs(q, cites.sub(B.fill(txt, missing)), bold=(i == 0) or (i - 1 in t["bold_rows"]), size=7.5)
            c.width = Cm(w[j])
            if i == 0:
                B.border(c, top="single", bottom="single")
            if i == len(t["rows"]):
                B.border(c, bottom="single")
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY; p.paragraph_format.space_after = Pt(8)
    if t["note"]:
        B.runs(p, cites.sub(B.fill(t["note"], missing)), size=7.5)
    if wide:
        set_cols(doc.add_section(WD_SECTION.CONTINUOUS), 2)


def add_figure(doc, num, caption, cites, missing, img=None, cards=None):
    if img:
        p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_before = Pt(6); p.paragraph_format.keep_with_next = True
        p.add_run().add_picture(str(img), width=Cm(8.6))
    if cards is not None:
        tab = doc.add_table(rows=1, cols=1); tab.alignment = WD_TABLE_ALIGNMENT.CENTER; c = tab.cell(0, 0); c.width = Cm(8.6)
        B.border(c, top="single", bottom="single", left="single", right="single")
        first = c.paragraphs[0]._p
        for el in cards:
            first.addprevious(copy.deepcopy(el))
        first.getparent().remove(first)
        for q in c.paragraphs:
            q.paragraph_format.space_after = Pt(1); q.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
            for r in q.runs:
                r.font.size = Pt(8); r.font.name = "Times New Roman"
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY; p.paragraph_format.space_before = Pt(3); p.paragraph_format.space_after = Pt(8)
    B.runs(p, f"Fig. {num}. ", size=8); B.runs(p, cites.sub(B.fill(caption, missing)), size=8)


IEEE_W = {"grouped": [1.4, 1.8, 1.87, 1.87, 1.87], "related": [3.0, 1.15, 1.15, 1.2, 1.2, 0.95]}


def build_paper(src, out, tables, figures, bib, wide=("corrected", "single")):
    doc = docx.Document(); setup(doc); cites = CitesIEEE(bib); missing = set()
    meta, body = {}, []
    for ln in src.read_text(encoding="utf-8").splitlines():
        if ln.startswith("%"):
            continue
        if ln.startswith("@"):
            k, _, val = ln[1:].partition(" "); meta.setdefault(k, []).append(val)
        else:
            body.append(ieee_secs(ln))
    tnum, fnum = {}, {}
    for ln in body:
        for k in re.findall(r"\{\{TABLE:(\w+)\}\}", ln):
            tnum[k] = ROM[len(tnum) + 1]
        for k in re.findall(r"\{\{FIG:(\w+)\}\}", ln):
            fnum[k] = str(len(fnum) + 1)
    refs = lambda x: re.sub(r"@fig:(\w+)", lambda m: fnum[m.group(1)], re.sub(r"@tab:(\w+)", lambda m: tnum[m.group(1)], x))  # noqa: E731

    title_block(doc, meta, cites, missing)
    set_cols(doc.add_section(WD_SECTION.CONTINUOUS), 2)
    author_footnote(doc, meta)

    h1 = h2 = 0; eqs = B.old_equations(); ack = None
    for ln in body:
        s = ln.strip()
        if not s:
            continue
        if s.startswith("**Use of generative AI.**"):   # IEEE: AI use is disclosed in the Acknowledgment
            ack = s.replace("**Use of generative AI.**", "").strip(); continue
        if s.startswith("#* "):
            title = s[3:].replace("Statements and declarations", "Declarations")
            if title == "References" and ack:
                doc.add_paragraph("Acknowledgment", style="Heading 1"); body_par(doc, ack, cites, missing)
            doc.add_paragraph(title, style="Heading 1")
            if title == "References":
                for i, k in enumerate(cites.order, 1):
                    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY; p.paragraph_format.left_indent = Cm(0.6); p.paragraph_format.first_line_indent = Cm(-0.6)
                    p.paragraph_format.space_after = Pt(1); B.runs(p, f"[{i}]\t{bib[k]}", size=8)
            continue
        if s.startswith("## "):
            h2 += 1; doc.add_paragraph(f"{LET[h2]}. {s[3:]}", style="Heading 2"); continue
        if s.startswith("# "):
            h1 += 1; h2 = 0; doc.add_paragraph(f"{ROM[h1]}. {s[2:]}", style="Heading 1"); continue
        m = re.fullmatch(r"\{\{TABLE:(\w+)\}\}", s)
        if m:
            cap, t = tables[m.group(1)]
            t = {**t, "widths": IEEE_W.get(m.group(1), t["widths"])}
            t = {**t, "note": ieee_secs(refs(t["note"])), "rows": [[refs(c) for c in r] for r in t["rows"]]}
            add_table(doc, tnum[m.group(1)], refs(cap), t, cites, missing, m.group(1) in wide); continue
        m = re.fullmatch(r"\{\{FIG:(\w+)\}\}", s)
        if m:
            f = figures[m.group(1)]; add_figure(doc, fnum[m.group(1)], ieee_secs(refs(f["caption"])), cites, missing, img=f.get("img"), cards=f.get("cards")); continue
        m = re.fullmatch(r"\{\{EQ:(\d)\}\}", s)
        if m:
            p = doc.add_paragraph(); p.paragraph_format.space_before = Pt(3); p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.tab_stops.add_tab_stop(Cm(4.4), WD_TAB_ALIGNMENT.CENTER); p.paragraph_format.tab_stops.add_tab_stop(Cm(8.9), WD_TAB_ALIGNMENT.RIGHT)
            p.add_run("\t")
            for om in eqs[int(m.group(1)) - 1].findall(".//" + qn("m:oMath")):
                p._p.append(copy.deepcopy(om))
            p.add_run(f"\t({m.group(1)})"); continue
        if s.startswith("- "):
            p = doc.add_paragraph(style="List Bullet"); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY; B.runs(p, cites.sub(B.fill(refs(s[2:]), missing))); continue
        body_par(doc, refs(s), cites, missing, indent=not (s.startswith("**") or s.startswith("where ")))
    doc.core_properties.title = meta["title"][0]; doc.core_properties.author = "Lakshya Singh, Bhuwan Bhaskar, Dinesh Tiwari"
    doc.save(str(out)); print("saved", out, "| missing values:", sorted(missing) or "none", "| references:", len(cites.order))


def title_block(doc, meta, cites, missing, size=22):
    """IEEE journal title block: title, author names, one-paragraph abstract (no section labels), Index Terms."""
    p = doc.add_paragraph(style="Title"); p.paragraph_format.space_after = Pt(8); B.runs(p, meta["title"][0], size=size)
    names = re.sub(r"\^[^^]*\^", "", meta["authors"][0]).replace(", Dinesh", ", and Dinesh")
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after = Pt(10); B.runs(p, names, size=11)
    if "abstract" not in meta:
        return
    words = 0; p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY; p.paragraph_format.space_after = Pt(4)
    r = p.add_run("Abstract—"); r.bold = True; r.italic = True; r.font.size = Pt(9)
    for val in meta["abstract"]:
        _, _, txt = val.partition("|"); txt = cites.sub(B.fill(txt, missing)); words += len(txt.split())
        r = p.add_run(txt + " "); r.bold = True; r.font.size = Pt(9)
    print("abstract words:", words)
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY; p.paragraph_format.space_after = Pt(10)
    r = p.add_run("Index Terms—"); r.bold = True; r.italic = True; r.font.size = Pt(9)
    r = p.add_run(meta["keywords"][0].replace(";", ",") + "."); r.bold = True; r.font.size = Pt(9)


def author_footnote(doc, meta):
    """Affiliations and e-mails as an IEEE-style first-page footnote: a frame anchored at the foot of the first column."""
    emails = meta["emails"][0].split(": ", 1)[1].replace(";", ",") + ", dinesh.tiwari@galgotiasuniversity.edu.in"
    txt = ("L. Singh, B. Bhaskar, and D. Tiwari are with the " + re.sub(r"\^[^^]*\^", "", meta["affil"][0]) +
           f" (e-mail: {emails}). Corresponding author: Dinesh Tiwari.")
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pPr = p._p.get_or_add_pPr()
    fr = OxmlElement("w:framePr")
    for k, v in (("w:w", "5060"), ("w:wrap", "around"), ("w:vAnchor", "page"), ("w:hAnchor", "margin"), ("w:x", "0"), ("w:y", "13250"), ("w:hSpace", "0"), ("w:vSpace", "120")):
        fr.set(qn(k), v)
    pPr.insert(0, fr)
    bd = OxmlElement("w:pBdr"); top = OxmlElement("w:top")
    for k, v in (("w:val", "single"), ("w:sz", "4"), ("w:space", "2"), ("w:color", "000000")):
        top.set(qn(k), v)
    bd.append(top); pPr.append(bd)
    B.runs(p, txt, size=8)


def transpose_comp(entry):
    """Table I with studies as columns and criteria as rows, so that it fits one IEEE column without broken words (D4)."""
    cap, t = entry; hdr, rows = t["header"], t["rows"]
    new_hdr = ["Criterion"] + [r[0] for r in rows]
    new_rows = [[hdr[j]] + [r[j] for r in rows] for j in range(1, len(hdr))]
    return cap, {**t, "header": new_hdr, "rows": new_rows, "widths": [1.75, 1.65, 1.75, 1.9, 1.75], "cell_margin": 45}


def single_spaced(path, size=11):
    d = docx.Document(str(path)); st = d.styles["Normal"]; st.font.size = Pt(size); st.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    st.paragraph_format.space_after = Pt(4)
    for h in ("Heading 1", "Heading 2"):
        d.styles[h].paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    d.save(str(path))


if __name__ == "__main__":
    from supplement_tables import supp_tables
    bib = ieee_bib()
    B.V["fmt_intro"] = "The manuscript keeps the IEEE two-column layout."
    B.V["fmt_c5"] = ("The manuscript keeps the IEEE two-column template, with Index Terms and IEEE-style references, because the authors are targeting an IEEE journal. "
                     "A Declarations section now gives CRediT roles for each named author, an AI-use statement, and data and code availability. "
                     "A Springer-format version (single column, double spacing, line numbers, Keywords) is also available if a Springer journal is chosen.")
    figs = {"workflow": {"img": B.D / "figures/fig1_workflow.png", "caption": "Overview of the study. Left: main pipeline; right: the analysis attached to each stage."},
            "cards": {"cards": B.old_cards(), "caption": "Explanation cards of the class-weighted reference. (a) Illustrative reading; (b) a record of the dataset (true label: medium risk) for which the safety rule replaced a misleading sentence. ▲ marks a sentence set by the safety rule; all other sentences follow the model explanation."},
            "dca": {"img": B.D / "figures/fig3_springer_calibration_decision_curve.png", "caption": "Calibration and decision curves for the class-weighted reference and the ISS. (a) Out-of-fold calibration of P(high), n = 452. (b) Calibration of P(high) on the related cohort, n = 900. (c) Net benefit of referring medium- or high-risk women, out-of-fold, n = 452, with 95% bootstrap bands (2,000 resamples). Repeated-CV curves and referrals per 100 women: Supplementary Table {supp:dca}."}}
    figs["workflow"] = {"img": B.D / "figures/fig1_workflow_v2.png", "caption": "Overview of the study. Left: main pipeline; right: the analyses attached to each step; dashed boxes: secondary analyses."}
    mt = B.main_tables(); mt["comp"] = transpose_comp(mt["comp"])
    supp_keys = re.findall(r"\{\{(?:TABLE|FIG):(\w+)\}\}", (HERE / "supplement.md").read_text(encoding="utf-8"))
    print("supplementary numbering:", B.assign_supp(HERE / "paper.md", mt, figs, supp_keys))
    build_paper(HERE / "paper.md", HERE / "Maternal_Risk_IEEE.docx", mt, figs, bib)
    # Supplementary Information and response letter with IEEE numbering (single column, single spacing, IEEE references)
    tmp = HERE / "_ieee_tmp"; tmp.mkdir(exist_ok=True)
    (tmp / "supplement.md").write_text(ieee_refs((HERE / "supplement.md").read_text(encoding="utf-8")).replace("Table 2 of the main text", "Table II of the main text"), encoding="utf-8")
    st, sf = supp_tables(B.D, B.V, B.OT, B.test, B.TESTS)
    for k, (cap, t) in st.items():
        t["note"] = ieee_refs(t["note"])
    for f in sf.values():
        f["caption"] = ieee_refs(f["caption"])
    B.Cites = CitesIEEE
    # response letters to the internal reviews: built only where their sources exist (not part of the public repository)
    for src, out in (("response.md", "Response_to_third_review_IEEE.docx"), ("response4.md", "Response_to_fourth_review_IEEE.docx")):
        if (HERE / src).exists():
            (tmp / src).write_text(ieee_refs((HERE / src).read_text(encoding="utf-8")), encoding="utf-8")
            B.build(tmp / src, HERE / out, {}, {}, bib, lines=False); single_spaced(HERE / out)
    B.build(tmp / "supplement.md", HERE / "Maternal_Risk_IEEE_Supplementary_Information.docx", st, sf, bib, supplement=True, lines=False)
    single_spaced(HERE / "Maternal_Risk_IEEE_Supplementary_Information.docx")
