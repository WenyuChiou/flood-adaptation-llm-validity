"""Consolidate ALL Results tables into ONE Word document: outputs/Results_Tables.docx

Section 4.1 (CFA alpha/CR/AVE, 3-run) and 4.2 (levels + Welch, 3-run) are embedded
as 3-run aggregates (stable unless the elicitation is re-run -- regenerate with the
two commands in the doc header). Section 4.3 (pooled path concordance) and 4.4
(within-group paths) are read LIVE from outputs/sem_paths_{survey,TAG}_s.csv via
fig_struct_dropsc.load_paths, so they stay in sync with the figures.

Verdict / loading columns are DROPPED per the locked decision (alpha/CR/AVE only;
below-threshold cells are bolded). Usage:  python src/build_results_tables_docx.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, "src")
import fig_struct_dropsc as FS          # PATHS, load_paths, star  (keeps 4.3/4.4 live)
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

OUT = "outputs"
NAVY = RGBColor(0x1F, 0x3A, 0x5F); GREY = RGBColor(0x55, 0x55, 0x55)
HEADER_FILL = "1F3A5F"; ALT_FILL = "EAF2F8"
TAG = "fiwg12bD3"; MODEL = "gemma4:12b + demographics"; N = "937 (MG 148 / NMG 789)"


def shade(cell, fill):
    sh = OxmlElement("w:shd"); sh.set(qn("w:val"), "clear"); sh.set(qn("w:fill"), fill)
    cell._tc.get_or_add_tcPr().append(sh)


def set_cell(cell, text, *, bold=False, white=False, size=9, align="left"):
    cell.text = ""
    p = cell.paragraphs[0]
    p.alignment = {"left": WD_ALIGN_PARAGRAPH.LEFT, "center": WD_ALIGN_PARAGRAPH.CENTER,
                   "right": WD_ALIGN_PARAGRAPH.RIGHT}[align]
    r = p.add_run(str(text)); r.bold = bold; r.font.size = Pt(size)
    if white:
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)


def _borders(table):
    b = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{edge}"); e.set(qn("w:val"), "single")
        e.set(qn("w:sz"), "4"); e.set(qn("w:color"), "BFC9D4"); b.append(e)
    table._tbl.tblPr.append(b)


def add_table(doc, headers, rows, widths, aligns=None, fontsize=9, caption=None, bold_mask=None):
    if caption:
        cap = doc.add_paragraph(); cr = cap.add_run(caption)
        cr.bold = True; cr.font.size = Pt(9); cr.font.color.rgb = NAVY
    t = doc.add_table(rows=1, cols=len(headers)); t.alignment = WD_TABLE_ALIGNMENT.CENTER; t.autofit = False
    aligns = aligns or ["left"] * len(headers)
    for j, h in enumerate(headers):
        c = t.rows[0].cells[j]; set_cell(c, h, bold=True, white=True, size=fontsize, align="center"); shade(c, HEADER_FILL)
    for i, row in enumerate(rows):
        cells = t.add_row().cells
        for j, val in enumerate(row):
            bold = bool(bold_mask[i][j]) if bold_mask else False
            set_cell(cells[j], val, size=fontsize, align=aligns[j], bold=bold)
            if i % 2 == 1:
                shade(cells[j], ALT_FILL)
    for j, w in enumerate(widths):
        for r in t.rows:
            r.cells[j].width = w
    _borders(t); doc.add_paragraph(); return t


def note(doc, text, size=8.5):
    p = doc.add_paragraph(); p.paragraph_format.space_after = Pt(8)
    r = p.add_run(text); r.italic = True; r.font.size = Pt(size); r.font.color.rgb = GREY


# ── 4.1 CFA reliability/validity, HUMAN vs AI (pooled). Human = published CFA (Tables S2/S3,
# AMOS, authoritative); AI = our 3-run pipeline mean. Cronbach alpha is estimator-free -> directly
# comparable. Tuple: (construct, human(a,cr,ave), AI(a,a_below, cr,cr_below, ave,ave_below)). ──
CFA = [
    ("Social capital",      ("0.89", "0.89", "0.67"), ("0.57", True,  "0.58", True,  "0.26", True)),
    ("Place attachment",    ("0.90", "0.90", "0.61"), ("0.82", False, "0.84", False, "0.47", True)),
    ("Threat appraisal",    ("0.87", "0.88", "0.58"), ("0.87", False, "0.88", False, "0.58", False)),
    ("Coping appraisal",    ("0.75", "0.76", "0.65"), ("0.83", False, "0.85", False, "0.54", False)),
    ("Institutional trust", ("0.81", "0.81", "0.76"), ("0.50", True,  "0.56", True,  "0.32", True)),
]
# ── 4.2 levels: construct, Human m(SD), AI m(SD)[run range], Welch t ──
LEVELS = [
    ("Social capital",   "3.67 (0.71)", "4.21 (0.28) [4.21–4.22]", "t = +21.6, p < .001"),
    ("Place attachment", "3.32 (0.82)", "3.82 (0.52) [3.82–3.83]", "t = +15.7, p < .001"),
    ("Threat",           "2.86 (0.91)", "3.64 (0.75) [3.63–3.64]", "t = +20.0, p < .001"),
    ("Coping",           "2.99 (0.74)", "2.65 (0.96) [2.63–2.67]", "t = −8.1, p < .001"),
    ("Stakeholder",      "2.78 (0.90)", "2.55 (0.56) [2.55–2.56]", "t = −6.8, p < .001"),
]


def cell(P, path, group):
    v = P.get((path, group))
    if v is None:
        return "—"
    est, p = v
    return f"{est:+.2f}{FS.star(p)}"


def main():
    HP, AP = FS.load_paths("survey"), FS.load_paths(TAG)

    doc = Document()
    st = doc.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(10.5)
    for sec in doc.sections:
        sec.page_width, sec.page_height = Inches(8.5), Inches(11)
        sec.top_margin = sec.bottom_margin = sec.left_margin = sec.right_margin = Inches(0.9)
    for hs, sz in (("Heading 1", 15), ("Heading 2", 12)):
        s = doc.styles[hs]; s.font.name = "Calibri"; s.font.size = Pt(sz); s.font.color.rgb = NAVY; s.font.bold = True

    title = doc.add_paragraph(); title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    tr = title.add_run("Results Tables — AI-generated-household flood-adaptation fidelity study")
    tr.bold = True; tr.font.size = Pt(15); tr.font.color.rgb = NAVY
    note(doc, f"Model: {MODEL} (answer-blind, itemwise, 3 runs, temperature 0.7). n = {N}. "
              "Human column is the surveyed reference, not ground-truth reality. 4.1/4.2 are 3-run "
              "aggregates (regenerate: python src/cfa_ai_3run.py fiwg12bD3 ; python src/levels_spread_3run.py "
              "fiwg12bD3). 4.3/4.4 are read live from outputs/sem_paths_*_s.csv. * p<.05  ** p<.01  *** p<.001.")

    # 4.1 — Human vs AI reliability/validity (justifies dropping SC + SP from the structural comparison)
    doc.add_heading("Table 4.1 — Measurement: surveyed (Human) vs AI", level=1)
    rows = [[c, h[0], h[1], h[2], ai[0], ai[2], ai[4]] for c, h, ai in CFA]
    mask = [[False, False, False, False, ai[1], ai[3], ai[5]] for c, h, ai in CFA]
    add_table(doc, ["Construct", "α (H)", "CR (H)", "AVE (H)", "α (AI)", "CR (AI)", "AVE (AI)"], rows,
              widths=[Inches(1.55), Inches(0.85), Inches(0.85), Inches(0.9),
                      Inches(0.85), Inches(0.85), Inches(0.9)],
              aligns=["left"] + ["center"] * 6, bold_mask=mask, fontsize=8.5,
              caption="Table 4.1. Reliability and convergent validity, surveyed (H) vs AI, pooled (n = 937). "
                      "Human = published CFA (Tables S2/S3); AI = 3-run pipeline mean. Cronbach α is "
                      "estimator-independent and directly comparable. Thresholds: α and CR ≥ .60, AVE ≥ .50; "
                      "bold = AI below threshold.")
    note(doc, "The AI coheres only place attachment, threat, and coping; it fails to form social capital "
              "(α .57) and institutional trust (α .50) that the surveyed households measure well (α .89, .81). "
              "The structural comparison (Tables 4.3-4.4) is therefore restricted to the AI-reliable constructs "
              "(place attachment, threat, coping) + flood-insurance intention. Discriminant validity (HTMT): all "
              "pairs < .85 for both (human max ~.77, AI max .79). AI institutional trust reduces to a near-single "
              "indicator. Human CP AVE is the published AMOS value (.65); our one-pipeline re-fit returns .40, an "
              "estimator artifact on the heterogeneous efficacy/affordability battery (α is unaffected).")

    # 4.2
    doc.add_heading("Table 4.2 — Construct levels and spread", level=1)
    add_table(doc, ["Construct", "Human m (SD)", "AI m (SD) [run range]", "Welch t (Human vs AI)"], LEVELS,
              widths=[Inches(1.6), Inches(1.5), Inches(2.1), Inches(1.5)],
              aligns=["left", "center", "center", "center"],
              caption="Table 4.2. Per-construct mean (SD): surveyed vs AI households. AI = mean (SD) across 3 runs, "
                      "with the across-run range of the mean in brackets. Welch's two-sample t (unequal variances), "
                      "n = 937 per group, on a single representative run; all five p < .001 in every run. Spread is "
                      "read from the two SDs (AI markedly narrower), no ratio column.")

    # 4.3
    doc.add_heading("Table 4.3 — Decision-path concordance (pooled)", level=1)
    rows43 = [[lab, cell(HP, k, "POOLED"), cell(AP, k, "POOLED")] for k, lab in FS.PATHS]
    add_table(doc, ["Path", "Human β", "AI β"], rows43,
              widths=[Inches(2.8), Inches(1.6), Inches(1.6)],
              aligns=["left", "center", "center"],
              caption="Table 4.3. Standardized structural path coefficients, pooled sample, surveyed vs AI. "
                      "Restricted to the AI-reliable constructs: social capital and stakeholder perception are "
                      "omitted (the AI cannot measure them; Table 4.1) and flood experience is a supplied attribute "
                      "(sec 5). Both sides fit this identical reduced model. Compare sign and existence, not magnitude.")

    # 4.4
    doc.add_heading("Table 4.4 — Within-group paths (MG vs NMG)", level=1)
    rows44 = [[lab, f"{cell(HP, k, 'MG')} / {cell(AP, k, 'MG')}", f"{cell(HP, k, 'NMG')} / {cell(AP, k, 'NMG')}"]
              for k, lab in FS.PATHS]
    add_table(doc, ["Path", "MG  Human / AI", "NMG  Human / AI"], rows44,
              widths=[Inches(2.6), Inches(1.9), Inches(1.9)],
              aligns=["left", "center", "center"],
              caption="Table 4.4. Standardized paths within the marginalized (MG) and non-marginalized (NMG) groups, "
                      "surveyed / AI. Restricted to the AI-reliable constructs (Table 4.1); social capital and "
                      "stakeholder perception are excluded (AI cannot measure them) and flood experience is a "
                      "supplied attribute (sec 5).")

    # ── SI: human full Fig-3 model baseline (full structure incl. SC/SP) + model fit ──
    doc.add_heading("Supplementary — Human baseline (full Fig-3 model, AMOS)", level=1)
    note(doc, "The validated human structural model (Figure 3: social capital + place attachment -> threat / "
              "coping / stakeholder -> flood-insurance intention; flood experience is a supplied attribute, "
              "analysed in sec 5). Standardized AMOS estimates, full sample and multigroup (MG / NMG). This is the "
              "baseline the AI is compared against. The main-text comparison (Tables 4.3-4.4) drops social capital "
              "and stakeholder perception because the AI cannot measure them (Table 4.1), so its coefficients differ "
              "from these full-model values: e.g. PA->TP is +0.26 here (with SC co-present) vs +0.10 in the reduced "
              "comparison model -- the difference is the effect of conditioning on social capital, not an AI effect.")
    # (path, Full, MG, NMG) standardized betas, AMOS Full_modelv1 (n=937) + MGA_modelv1 (unconstrained)
    HUMAN_FULL = [
        ("social capital -> TP",   "-0.25", "-0.14", "-0.27"),
        ("social capital -> CP",   "-0.20", "+0.08", "-0.25"),
        ("social capital -> SP",   "+0.01", "+0.31", "-0.06"),
        ("place attachment -> TP", "+0.29", "+0.25", "+0.29"),
        ("place attachment -> CP", "+0.37", "+0.23", "+0.40"),
        ("place attachment -> SP", "+0.39", "+0.03", "+0.47"),
        ("TP -> flood insurance",  "+0.30", "+0.26", "+0.30"),
        ("CP -> flood insurance",  "-0.01", "+0.10", "-0.01"),
        ("SP -> flood insurance",  "+0.16", "-0.05", "+0.18"),
    ]
    add_table(doc, ["Path (human full Fig-3 model)", "Full β", "MG β", "NMG β"],
              [[a, f, m, n] for a, f, m, n in HUMAN_FULL],
              widths=[Inches(2.9), Inches(1.0), Inches(1.0), Inches(1.0)],
              aligns=["left", "center", "center", "center"],
              caption="Table S1. Human full-model standardized structural paths (Figure 3, AMOS): full sample and "
                      "within-group (MG / NMG). Several paths differ markedly by group, e.g. PA->SP (MG +0.03 vs "
                      "NMG +0.47) and SC->SP (MG +0.31 vs NMG -0.06).")
    add_table(doc, ["Model (AMOS)", "n", "χ²/df", "CFI", "TLI", "RMSEA (90% CI)"],
              [["Full sample", "937", "4.17", "0.93", "0.92", "0.058 (.055–.062)"],
               ["Multigroup MG / NMG (unconstrained)", "148 / 789", "2.64", "0.93", "0.92", "0.042 (.039–.045)"]],
              widths=[Inches(2.5), Inches(0.9), Inches(0.7), Inches(0.6), Inches(0.6), Inches(1.4)],
              aligns=["left", "center", "center", "center", "center", "center"], fontsize=8.5,
              caption="Table S2. Human full-model fit (AMOS, no bootstrap). All meet conventional thresholds "
                      "(CFI ≥ .90, RMSEA ≤ .08, χ²/df < 5). Full sample and multigroup both use n = 937.")

    path = f"{OUT}/Results_Tables.docx"
    doc.save(path)
    print("saved ->", path)


if __name__ == "__main__":
    main()
