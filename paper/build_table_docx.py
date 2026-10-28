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
    header_pr = t.rows[0]._tr.get_or_add_trPr()
    header_repeat = OxmlElement('w:tblHeader')
    header_repeat.set(qn('w:val'), 'true')
    header_pr.append(header_repeat)
    for data_row in t.rows[1:]:
        data_row._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))
    for j, h in enumerate(header):
        t.cell(0, j).text = h
    for i, row in enumerate(data):
        for j, v in enumerate(row):
            if decimals is not None:   # decimals=None -> keep pre-formatted strings verbatim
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

# This module is the renderer only. The paper carries NO main-text tables; every table it renders
# is an SI table. Which tables, and their numbers, are owned by paper/si_numbering.py -- naming a
# range here is how it goes stale, and it had: the range said S1-S9 long after the set had grown.
if __name__ == "__main__":
    print("make_table is the renderer. Build the SI table set with:")
    print("  PYTHONPATH=. python -m paper.build_si_tables")
