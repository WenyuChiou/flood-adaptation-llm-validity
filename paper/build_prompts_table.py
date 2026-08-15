"""MAIN-TEXT table: the persona, measurement and flood-insurance prompts, verbatim.

This is NOT a supplementary table. It briefly was -- both the retired addendum document and the
repo's SI set carried it as a numbered supplementary table -- but it belongs to the manuscript body
(author direction 2026-08-14, "prompt 是要放在正文"). Its number is therefore owned by the main
text, NOT by paper/si_numbering.py, and it must not be added back to that ORDER: doing so would
renumber every SI table after it.

The senior-author review asked for the example persona prompt to be lifted out of the design figure
and given its own table, so the figure's remaining boxes can be enlarged. The prompt text is
GENERATED here by the live code (floodllm.prompts) for a real household profile rather than
transcribed, so it cannot drift from what was actually sent to the model.

    PYTHONHASHSEED=0 python -m paper.build_prompts_table

Writes the DOCX and its backing CSV under paper/main/text/. Text only: it reads the survey and the
prompt builders, so it needs no elicitation arm, no run checkpoints and no model fit.

It is Table 1 of the manuscript. That number is the main text's and is not modelled in
si_numbering -- adding it there would renumber the supplement.

Rendering note: this is the one table whose cells carry real line breaks, because the prompts
have to appear on the page exactly as the model received them. make_table() in
paper.build_table_docx centres every cell but the first and offers no monospace or per-line
handling, so the three-line Elsevier frame is drawn here from the same _edge() primitive
make_table uses, with the prompt column left-aligned, monospaced and split line by line.
"""
import csv as csvmod
import warnings

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt

from floodllm.paths import ROOT
from paper.build_table_docx import _edge

warnings.filterwarnings("ignore")

OUT_DIR = ROOT / "paper" / "main" / "text"
# The manuscript already carries this as Table 1 ("Table 1. Examples of persona and measurement
# prompts used for LLM response generation.", Anonymized_Main_Manuscript_v2). The number is the
# MAIN TEXT's, not the supplement's, so it is written here rather than resolved through
# si_numbering -- but it is written ONCE, and it must track the manuscript if the manuscript
# renumbers.
STEM = "Table_1_prompts"
CAPTION_LABEL = "Table 1"
HEADER = ["Prompt type", "Example"]
WIDTHS = [1.7, 4.8]

# Which measurement prompt to show. ONE only: the six prompts issued per household share an
# identical structure and differ only in which question group they carry, so a second example would
# add length without adding information. Threat perception is shown rather than an adaptation-action
# prompt because a multi-item group is what makes the "one prompt = one question group" design
# visible.
SHOWN_CONSTRUCT = "TP"
SHOWN_CONSTRUCT_NAME = "Threat Perception"
SHOWN_GROUP = "MG"
VARIANT = "itemwise_nothink"

CAPTION = "Example persona and measurement prompts used for LLM response generation."
NOTES = (
    "The same persona prompt precedes every question prompt issued to a household. Five are "
    "measurement prompts, each carrying one question group (SC, PA, TP, CP or SP) and "
    "following the format shown in the second row; only survey questions retained after the "
    "human CFA were included. The sixth, shown in the third row, elicits flood insurance "
    "willingness (FI) and has a different format because it puts the survey's own insurance "
    "question to the model verbatim, on the same agreement scale the surveyed households "
    "used, so that the outcome variable is measured identically on both sides. The "
    "flood-insurance values reported in this study were collected before this item was "
    "adopted, using a prompt that instead rated five adaptation actions together on a "
    "willingness scale, and are being re-collected with the item shown here. The household "
    "shown is one profile; every household received the same wording with its own attribute "
    "values."
)


def example_prompts():
    """The three prompts as the model receives them, built by the live prompt code.

    Returns (persona, measurement, flood insurance). The persona prefix is stripped from the two
    question prompts because it is already shown, in full, in its own row."""
    from floodllm.personas import load_survey, build_profile
    from floodllm.prompts import (build_persona_prompt, build_measurement_prompt,
                                  build_insurance_prompt)
    from floodllm import config as C

    raw = load_survey().reset_index(drop=True)
    row = raw[raw["_group"] == SHOWN_GROUP].iloc[0]
    prof = build_profile(row, SHOWN_GROUP, 1)
    persona = build_persona_prompt(prof)
    items = [(c, C.ITEM_TEXT[c]) for c in C.CONSTRUCT_ITEMS[SHOWN_CONSTRUCT]]
    meas = build_measurement_prompt(persona, items, variant=VARIANT, construct=SHOWN_CONSTRUCT)
    # FI is elicited with the survey's own question (questionnaire Q24 -> data column Q27), so the
    # outcome variable is worded and scaled identically on the human and the generated side.
    act = build_insurance_prompt(persona)
    return persona, _strip_persona(persona, meas), _strip_persona(persona, act)


def _strip_persona(persona, prompt):
    """Drop the persona prefix and the separator rule the question prompts are built on top of."""
    return prompt[len(persona):].strip().lstrip("-").strip()


def _render(rows, out_path):
    """PiDS 3-line table: rule on top, under the header, and at the bottom. No vertical rules.

    The prompt column carries real line breaks; each source line becomes its own paragraph so the
    prompt renders exactly as the model received it."""
    left_align_cols, mono_cols, wrap_cols = (0, 1), (1,), (1,)

    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Inches(8.5), Inches(11)
    for m in ("top_margin", "bottom_margin", "left_margin", "right_margin"):
        setattr(sec, m, Inches(1))
    doc.styles["Normal"].font.name = "Times New Roman"
    doc.styles["Normal"].font.size = Pt(9)

    cap = doc.add_paragraph()
    r = cap.add_run(f"{CAPTION_LABEL}. "); r.bold = True; r.font.size = Pt(9)
    cap.add_run(CAPTION).font.size = Pt(9)

    t = doc.add_table(rows=1 + len(rows), cols=len(HEADER))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, h in enumerate(HEADER):
        t.cell(0, j).text = h
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            cell = t.cell(1 + i, j)
            if j in wrap_cols and "\n" in str(v):
                lines = str(v).split("\n")
                cell.text = lines[0]
                for extra in lines[1:]:
                    cell.add_paragraph(extra)
            else:
                cell.text = str(v)
    last = len(t.rows) - 1
    for ri, rowcells in enumerate(t.rows):
        for cj, cell in enumerate(rowcells.cells):
            for p in cell.paragraphs:
                p.alignment = (WD_ALIGN_PARAGRAPH.LEFT if cj in left_align_cols
                               else WD_ALIGN_PARAGRAPH.CENTER)
                p.paragraph_format.space_after = Pt(1)
                for run in p.runs:
                    run.font.size = Pt(8)
                    run.font.name = "Consolas" if cj in mono_cols else "Times New Roman"
                    if ri == 0:
                        run.bold = True
            _edge(cell, "left", False); _edge(cell, "right", False)
            _edge(cell, "top", ri == 0)
            _edge(cell, "bottom", ri == 0 or ri == last)
    for row in t.rows:
        for j, w in enumerate(WIDTHS):
            row.cells[j].width = Inches(w)

    # PiDS/Elsevier: table footnotes are labelled "Notes: ..." (below the table, italic).
    fp = doc.add_paragraph()
    fr = fp.add_run(f"Notes: {NOTES}"); fr.italic = True; fr.font.size = Pt(8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out_path)
    return out_path.name


def build():
    persona, meas, insurance = example_prompts()
    rows = [["Persona prompt", persona],
            [f"Measurement prompt — example: {SHOWN_CONSTRUCT_NAME}", meas],
            ["Flood-insurance prompt", insurance]]

    out_csv = OUT_DIR / f"{STEM}.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csvmod.writer(f)
        w.writerow(HEADER)
        w.writerows(rows)

    out_docx = OUT_DIR / f"{STEM}.docx"
    _render(rows, out_docx)

    print(f"WROTE {out_docx}")
    print(f"WROTE {out_csv}")
    print(f"  main-text prompts table: persona, measurement ({SHOWN_CONSTRUCT}) and flood-insurance, "
          f"generated verbatim from one {SHOWN_GROUP} household profile")


if __name__ == "__main__":
    build()
