"""Regenerate the extended-outline DOCX from the markdown source.
Source of truth = analysis/PIDS_EXTENDED_OUTLINE.md; edit there, then re-run:
    python paper/build_outline_docx.py
Output: paper/main/text/PIDS_Extended_Outline.docx (example format: format note +
Title + section/subsection headings + first-sentence-per-paragraph; [Fig/Table] markers in brown italic).
"""
import re
from pathlib import Path
from docx import Document
from docx.shared import Pt, RGBColor, Inches

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "analysis" / "PIDS_EXTENDED_OUTLINE.md"
OUT = ROOT / "paper" / "main" / "text" / "PIDS_Extended_Outline.docx"



def build():
    """Render the outline DOCX from the markdown source.

    This used to be module-level code, so merely IMPORTING this module rewrote
    paper/main/text/PIDS_Extended_Outline.docx and printed to stdout -- which any
    import-smoke check over paper/build_*.py would trigger as a side effect."""
    lines = SRC.read_text(encoding="utf-8").splitlines()
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Inches(8.5), Inches(11)
    for m in ("top_margin", "bottom_margin", "left_margin", "right_margin"):
        setattr(sec, m, Inches(1))
    doc.styles["Normal"].font.name = "Times New Roman"; doc.styles["Normal"].font.size = Pt(11)
    for h, sz in (("Heading 1", 14), ("Heading 2", 12), ("Title", 20)):
        s = doc.styles[h]; s.font.name = "Times New Roman"; s.font.size = Pt(sz); s.font.color.rgb = RGBColor(0, 0, 0)

    MARK = re.compile(r"(\[(?:Fig|Table|SI)[^\]]*\])")
    def note(txt):
        r = doc.add_paragraph().add_run(txt)
        r.italic = True; r.font.size = Pt(9); r.font.color.rgb = RGBColor(0x66, 0x66, 0x66)
    def para(txt):
        p = doc.add_paragraph()
        for i, seg in enumerate(MARK.split(txt)):
            if not seg:
                continue
            r = p.add_run(seg)
            if i % 2 == 1:
                r.italic = True; r.font.size = Pt(9.5); r.font.color.rgb = RGBColor(0x88, 0x55, 0x00)

    for ln in lines:
        s = ln.rstrip()
        if not s.strip():
            continue
        if s.startswith("> "):
            note(s[2:])
        elif s.startswith("# "):
            t = s[2:].strip()
            note(t) if "Extended Outline" in t else doc.add_paragraph(t, style="Title")
        elif s.startswith("## "):
            doc.add_heading(s[3:].strip(), level=1)
        elif s.startswith("### "):
            doc.add_heading(s[4:].strip(), level=2)
        elif s == "---":
            continue
        elif s.startswith("*") and s.endswith("*"):
            note(s.strip("*"))
        else:
            para(s)

    doc.save(OUT)
    print(f"saved {OUT}")


if __name__ == "__main__":
    build()
