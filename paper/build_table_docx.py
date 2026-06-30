"""Generic CSV -> Elsevier/PiDS-style DOCX table (per .paper/journal_format.md).
Style: caption ABOVE (bold "Table N." + sentence-case), three horizontal rules only
(top / below header / bottom), NO vertical rules, footnote BELOW (italic), Times New Roman.
Reusable: edit the MANIFEST below and run `python paper/build_table_docx.py`.
"""
import csv as csvmod
from pathlib import Path
from docx import Document
from docx.shared import Pt, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parent.parent

def _edge(cell, which, on, sz=8):
    tcPr = cell._tc.get_or_add_tcPr()
    b = tcPr.find(qn('w:tcBorders'))
    if b is None:
        b = OxmlElement('w:tcBorders'); tcPr.append(b)
    e = b.find(qn(f'w:{which}'))
    if e is None:
        e = OxmlElement(f'w:{which}'); b.append(e)
    if on:
        e.set(qn('w:val'), 'single'); e.set(qn('w:sz'), str(sz)); e.set(qn('w:color'), '000000')
    else:
        e.set(qn('w:val'), 'nil')

_ABBR = {"med": "median", "sd": "SD", "sdr": "SD ratio", "ai": "", "p": "p", "d": "d",
         "cohen": "Cohen's", "gap": "gap", "n": "n", "ci": "CI", "lo": "low", "hi": "high"}
def _pretty(h):
    parts = h.replace("-", "_").split("_")
    out = []
    for p in parts:
        lp = p.lower()
        out.append(_ABBR.get(lp, p[:1].upper() + p[1:] if p.islower() else p))
    return " ".join(w for w in out if w).strip()

def make_table(csv_path, out_path, label, caption, footnote, header_override=None, decimals=2):
    rows = list(csvmod.reader(open(csv_path, encoding="utf-8")))
    header, data = rows[0], rows[1:]
    header = header_override or [_pretty(h) for h in header]
    doc = Document()
    sec = doc.sections[0]; sec.page_width = Inches(8.5); sec.page_height = Inches(11)
    for m in ("top_margin", "bottom_margin", "left_margin", "right_margin"):
        setattr(sec, m, Inches(1))
    doc.styles["Normal"].font.name = "Times New Roman"; doc.styles["Normal"].font.size = Pt(9)
    cap = doc.add_paragraph()
    r = cap.add_run(f"{label}. "); r.bold = True; r.font.size = Pt(9)
    cap.add_run(caption).font.size = Pt(9)
    t = doc.add_table(rows=1 + len(data), cols=len(header)); t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, h in enumerate(header):
        t.cell(0, j).text = h
    for i, row in enumerate(data):
        for j, v in enumerate(row):
            try:
                v = f"{float(v):.{decimals}f}"
            except (ValueError, TypeError):
                pass
            t.cell(1 + i, j).text = str(v)
    last = len(t.rows) - 1
    for ri, rowcells in enumerate(t.rows):
        for ci, cell in enumerate(rowcells.cells):
            for p in cell.paragraphs:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if ci == 0 else WD_ALIGN_PARAGRAPH.CENTER
                for run in p.runs:
                    run.font.size = Pt(8.5); run.font.name = "Times New Roman"
                    if ri == 0:
                        run.bold = True
            for w in ('left', 'right'):
                _edge(cell, w, False)
            _edge(cell, 'top', ri == 0)
            _edge(cell, 'bottom', ri == 0 or ri == last)
    if footnote:
        fp = doc.add_paragraph(); fr = fp.add_run(footnote); fr.italic = True; fr.font.size = Pt(8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out_path)
    return out_path.name

GV = ROOT / "outputs" / "gemma_vs_sonnet" / "tables"
SI = ROOT / "outputs" / "cross_model_si"
MAIN_OUT = ROOT / "paper" / "main" / "tables"
SM_OUT = ROOT / "paper" / "SM" / "tables"
SONNET_NOTE = " claude-sonnet-4-6 statistics are directional only, given measurement below validity thresholds."

MANIFEST = [
    (GV / "T4.2_distribution.csv", MAIN_OUT / "Table_2_distribution.docx", "Table 2",
     "Construct-level distribution, surveyed versus LLM-generated households (median of 10 runs).",
     "Notes: Cohen's d and SD ratio compare LLM-generated to surveyed households; SD ratio below 1 indicates compressed between-household variation. Human n = 937." + SONNET_NOTE),
    (GV / "T4.3_structure.csv", MAIN_OUT / "Table_3_structure.docx", "Table 3",
     "Standardized structural path coefficients, surveyed versus LLM-generated households.",
     "Notes: Paths P1-P12 of the unified 12-path model; beta = standardized coefficient, p = significance. Human n = 937." + SONNET_NOTE),
    (GV / "T4.4B_manufacture.csv", MAIN_OUT / "Table_4_manufacture.docx", "Table 4",
     "Manufactured between-group differences, LLM-generated versus surveyed households.",
     "Notes: Values compare the marginalized minus non-marginalized contrast in LLM-generated versus surveyed households. Human n = 937 (marginalized 148, non-marginalized 789)." + SONNET_NOTE),
    (SI / "SI_reliability_human.csv", SM_OUT / "Table_S1_reliability_human.docx", "Table S1",
     "Measurement reliability and convergent validity, surveyed households.",
     "Notes: alpha = Cronbach's alpha, AVE = average variance extracted, CR = composite reliability. Maximum HTMT 0.76 (all pairs below 0.85). Human n = 937."),
    (SI / "SI_reliability_AI.csv", SM_OUT / "Table_S2_reliability_AI.docx", "Table S2",
     "Measurement reliability and convergent validity, LLM-generated households.",
     "Notes: gemma4:12b constructs largely meet thresholds; claude-sonnet-4-6 fails discriminant validity (HTMT 1.03) and convergent validity on four of five constructs, so its structural results are read by sign only."),
    (SI / "TS_level_bias_bygroup.csv", SM_OUT / "Table_S3_level_bias_bygroup.docx", "Table S3",
     "Construct-level bias by group, LLM-generated versus surveyed households (Welch's t).",
     "Notes: diff = LLM-generated minus surveyed mean; negative indicates the LLM under-states the group. Read Cohen's d (non-marginalized n = 789 is over-powered). Run 1." + SONNET_NOTE),
]

if __name__ == "__main__":
    for csv_path, out_path, label, cap, fn in MANIFEST:
        if csv_path.exists():
            print("  ok ", make_table(csv_path, out_path, label, cap, fn))
        else:
            print("  MISS", csv_path.name)
