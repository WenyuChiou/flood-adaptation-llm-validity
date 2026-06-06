"""Minimal Markdown -> .docx converter (python-docx) for internal reports.

Handles the subset used in our reports: #/##/### headings, GitHub-style
pipe tables (with a --- separator row), images ![alt](relpath) with the alt
text rendered as an italic caption, '- ' bullets, '---' rules, **bold**
inline runs, and plain paragraphs. Relative image paths resolve against the
.md file's directory.

Usage: python md_to_docx.py <in.md> <out.docx>
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root on sys.path (config / run_elicitation live there)
import os
import re
import sys

from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH


def add_runs(paragraph, text):
    """Add text, rendering **bold** and *italic* spans as styled runs."""
    pos = 0
    for m in re.finditer(r"\*\*(.+?)\*\*|\*(.+?)\*", text):
        if m.start() > pos:
            paragraph.add_run(text[pos:m.start()])
        if m.group(1) is not None:
            paragraph.add_run(m.group(1)).bold = True
        else:
            paragraph.add_run(m.group(2)).italic = True
        pos = m.end()
    if pos < len(text):
        paragraph.add_run(text[pos:])


def _is_sep_row(cells):
    return all(set(c) <= set("-: ") and "-" in c for c in cells)


def main(md_path, docx_path):
    with open(md_path, encoding="utf-8") as fh:
        lines = fh.read().split("\n")
    base = os.path.dirname(os.path.abspath(md_path))
    doc = Document()
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)

    i = 0
    while i < len(lines):
        stripped = lines[i].strip()

        # ---- pipe table block ----
        if stripped.startswith("|") and stripped.endswith("|"):
            block = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                block.append(lines[i].strip())
                i += 1
            rows = [[c.strip() for c in tl.strip("|").split("|")] for tl in block]
            data = [r for r in rows if not _is_sep_row(r)]
            if data:
                ncol = max(len(r) for r in data)
                table = doc.add_table(rows=0, cols=ncol)
                table.style = "Table Grid"
                for ri, r in enumerate(data):
                    cells = table.add_row().cells
                    for ci in range(ncol):
                        para = cells[ci].paragraphs[0]
                        add_runs(para, r[ci] if ci < len(r) else "")
                        if ri == 0:
                            for run in para.runs:
                                run.bold = True
            continue

        # ---- image ----
        m = re.match(r"!\[(.*?)\]\((.*?)\)", stripped)
        if m:
            alt, rel = m.group(1), m.group(2)
            img = os.path.join(base, rel)
            try:
                doc.add_picture(img, width=Inches(6.3))
                doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            except Exception as e:                              # noqa: BLE001
                doc.add_paragraph(f"[image not embedded: {rel} ({e})]")
            cap = doc.add_paragraph()
            cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = cap.add_run(alt)
            run.italic = True
            run.font.size = Pt(9)
            i += 1
            continue

        # ---- headings / bullets / rules / paragraphs ----
        if stripped.startswith("### "):
            doc.add_heading(stripped[4:], level=3)
        elif stripped.startswith("## "):
            doc.add_heading(stripped[3:], level=2)
        elif stripped.startswith("# "):
            doc.add_heading(stripped[2:], level=1)
        elif stripped.startswith("- "):
            add_runs(doc.add_paragraph(style="List Bullet"), stripped[2:])
        elif stripped and stripped != "---":
            add_runs(doc.add_paragraph(), stripped)
        i += 1

    doc.save(docx_path)
    print("saved", docx_path)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
