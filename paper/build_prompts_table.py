"""MAIN-TEXT table: readable prompt example backed by the verbatim request text.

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

The CSV preserves the exact prompt text. The DOCX omits machine-only separators and
response-template symbols for readability, without changing the household attributes,
survey questions, or response scale. Its three-line Elsevier frame uses the same
_edge() primitive as paper.build_table_docx.
"""
import csv as csvmod
from io import BytesIO
import sys
import warnings
from zipfile import ZipFile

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
WIDTHS = [1.45, 5.05]

# Show one of the five decision-variable question blocks. Adaptation questions are
# tenure-routed and are not necessarily a single sixth call. Threat perception makes
# the one-question-group-per-call design visible; flood insurance illustrates an
# adaptation question separately.
SHOWN_CONSTRUCT = "TP"
SHOWN_CONSTRUCT_NAME = "Threat Perception"
SHOWN_GROUP = "MG"
VARIANT = "itemwise_nothink_fullscale"

CAPTION = ("Example household profile and survey questions used for LLM response generation.")
NOTES = (
    "Fixed wording is italic; variable content is bold italic. All 11 items and five response "
    "options are shown; machine-only delimiters and output tags are omitted for readability."
)


def example_prompts():
    """The three user-prompt components, built by the live prompt code.

    Returns (persona, measurement, flood insurance). The persona prefix is stripped from the two
    question prompts because it is already shown in its own row; the literal separator is kept."""
    from floodllm.personas import load_survey, build_profile
    from floodllm.prompts import (build_adaptation_prompt, build_measurement_prompt,
                                  build_persona_prompt)
    from floodllm import config as C

    raw = load_survey().reset_index(drop=True)
    row = raw[raw["_group"] == SHOWN_GROUP].iloc[0]
    prof = build_profile(row, SHOWN_GROUP, 1)
    persona = build_persona_prompt(prof)
    # THE INSTRUMENT THE REPORTED ARM ASKED, not the one an earlier arm asked. Two things were
    # wrong here and both made this table describe an elicitation that did not happen:
    #   CONSTRUCT_ITEMS is the human-purified 24. gemma_survey was asked CONSTRUCT_ITEMS_FULL, all
    #   37, so the example showed a shorter question block than the model received.
    #   ITEM_TEXT is the submitted supplement's retyped wording. The arm asked the instrument AS
    #   FIELDED, which differs on seven items -- Q25_5 and Q25_8 substantively.
    text = C.administered_item_text()
    items = [(c, text[c]) for c in C.CONSTRUCT_ITEMS_FULL[SHOWN_CONSTRUCT]]
    meas = build_measurement_prompt(persona, items, variant=VARIANT, construct=SHOWN_CONSTRUCT)
    # Flood insurance is asked through the ADAPTATION battery, the same builder and the same survey
    # item the tenure-routed questions use. build_insurance_prompt exists but its own docstring says
    # it is "NOT wired into the elicitation path" -- showing it here put a prompt in the manuscript
    # that no household ever received.
    act = build_adaptation_prompt(persona, "FI")
    return persona, _strip_persona(persona, meas), _strip_persona(persona, act)


def table_rows():
    """Verbatim components of the configured score-only Sonnet prompt exchange."""
    from floodllm.backends import _FORMAT_SYSTEM
    persona, meas, insurance = example_prompts()
    return [["Claude system instruction", _FORMAT_SYSTEM],
            ["Household persona", persona],
            [f"Measurement question block: {SHOWN_CONSTRUCT_NAME}", meas],
            ["Flood-insurance question block", insurance]]


def display_rows(raw_rows=None):
    """Readable Table 1 rendering; never use these strings for model elicitation."""
    from floodllm import config as C

    rows = [row.copy() for row in (table_rows() if raw_rows is None else raw_rows)]
    measurement = rows[2][1]
    insurance = rows[3][1]
    if not measurement.startswith("---\n\n") or not insurance.startswith("---\n\n"):
        raise ValueError("prompt separator changed; review the display formatter")
    measurement = measurement.removeprefix("---\n\n")
    insurance = insurance.removeprefix("---\n\n")

    exact_format = (
        "Output ONE line per statement, EXACTLY this:\n"
        f"ITEM <number> | score: <integer 1-5; {C.INSURANCE_SURVEY_SCALE}>"
    )
    if exact_format not in measurement:
        raise ValueError("rating output template changed; review the display formatter")
    measurement = measurement.replace(
        exact_format,
        f"Response scale for each statement:\n{C.INSURANCE_SURVEY_SCALE}",
    )
    count = len(C.CONSTRUCT_ITEMS_FULL[SHOWN_CONSTRUCT])
    exact_closing = f"Output exactly {count} lines (ITEM 1 .. ITEM {count}) in order. Nothing else."
    if exact_closing not in measurement:
        raise ValueError("rating closing instruction changed; review the display formatter")
    measurement = measurement.replace(
        exact_closing,
        f"Provide {count} ratings in the order shown, with no additional text.",
    )
    measurement = measurement.replace(
        " (This says WHAT they are about; it does NOT suggest how to answer.)", ""
    )
    measurement = measurement.replace(
        "Answer AS this household, using your household's specific situation to inform "
        "your answers. For EACH statement, give your rating.",
        "Answer as this household, using your household's specific situation to rate each statement.",
    )
    insurance = insurance.replace("Scale: ", "Response scale: ")
    insurance = insurance.replace(
        "Reply with ONLY one integer from 1 to 5. Output nothing else.",
        "Respond with one number from 1 to 5, with no additional text.",
    )
    if any(token in value for value in (measurement, insurance) for token in ("---", "<", ">", "|")):
        raise ValueError("machine-only syntax remains in the display table")
    rows[2][1], rows[3][1] = measurement, insurance
    return rows


def variable_line(label, line):
    """Reader-only emphasis matching the reference supplement's bold-italic convention."""
    persona_attribute = label == "Household persona" and line.startswith("- ")
    group_content = (label.startswith("Measurement question block") and
                     (line.startswith("The following ") or
                      (line[:1].isdigit() and ") \"" in line) or
                      line.startswith("Provide ")))
    return persona_attribute or group_content


def _strip_persona(persona, prompt):
    """Drop only the repeated persona prefix, keeping the actual three-dash separator."""
    assert prompt.startswith(persona)
    return prompt[len(persona):].strip()


def _render(rows, out_path, header=None, widths=None, caption_label=None, caption=None,
            notes=None, prompt_col=1, emphasize_variables=False):
    """PiDS 3-line table: rule on top, under the header, and at the bottom. No vertical rules.

    The prompt column carries real line breaks; each display line becomes its own paragraph.

    Parameterised so the adaptation-prompt table (Table 2) can reuse it rather than copy it. The
    default leaves the prompt text unstyled; Table 1 opts into reader-only emphasis.
    `prompt_col` is the column rendered line by line; other tables retain their earlier
    monospace style unless `emphasize_variables` is enabled for Table 1."""
    header = HEADER if header is None else header
    widths = WIDTHS if widths is None else widths
    caption_label = CAPTION_LABEL if caption_label is None else caption_label
    caption = CAPTION if caption is None else caption
    notes = NOTES if notes is None else notes
    left_align_cols = tuple(range(prompt_col + 1))
    wrap_cols = (prompt_col,)

    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Inches(8.5), Inches(11)
    for m in ("top_margin", "bottom_margin", "left_margin", "right_margin"):
        setattr(sec, m, Inches(1))
    doc.styles["Normal"].font.name = "Times New Roman"
    doc.styles["Normal"].font.size = Pt(9.5 if emphasize_variables else 9)

    cap = doc.add_paragraph()
    r = cap.add_run(f"{caption_label}. "); r.bold = True; r.font.size = Pt(10 if emphasize_variables else 9)
    cap.add_run(caption).font.size = Pt(10 if emphasize_variables else 9)

    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, h in enumerate(header):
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
                if not p.text:
                    p.paragraph_format.line_spacing = Pt(3 if emphasize_variables else 2)
                for run in p.runs:
                    run.font.size = Pt(9.5 if emphasize_variables else 8)
                    run.font.name = ("Times New Roman" if emphasize_variables or cj != prompt_col
                                     else "Consolas")
                    if ri == 0:
                        run.bold = True
                    elif cj == prompt_col and emphasize_variables:
                        run.italic = True
                        if variable_line(rowcells.cells[0].text, p.text):
                            run.bold = True
            _edge(cell, "left", False); _edge(cell, "right", False)
            _edge(cell, "top", ri == 0)
            _edge(cell, "bottom", ri == 0 or ri == last)
    for row in t.rows:
        for j, w in enumerate(widths):
            row.cells[j].width = Inches(w)

    # PiDS/Elsevier: place the explanatory note immediately below the table.
    fp = doc.add_paragraph()
    if emphasize_variables:
        prefix = fp.add_run("Notes: ")
        prefix.italic = True
        prefix.font.size = Pt(9)
        fp.add_run(notes).font.size = Pt(9)
    else:
        fr = fp.add_run(f"Notes: {notes}")
        fr.italic = True
        fr.font.size = Pt(8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out_path)
    return out_path.name


def build():
    rows = table_rows()

    out_csv = OUT_DIR / f"{STEM}.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csvmod.writer(f)
        w.writerow(HEADER)
        w.writerows(rows)

    out_docx = OUT_DIR / f"{STEM}.docx"
    _render(display_rows(rows), out_docx, emphasize_variables=True)

    print(f"WROTE {out_docx}")
    print(f"WROTE {out_csv}")
    print(f"  main-text prompts table: system instruction, persona, measurement "
          f"({SHOWN_CONSTRUCT}) and flood-insurance, "
          f"generated verbatim from one {SHOWN_GROUP} household profile")


def sync_manuscript(source, destination):
    """Update only Table 1 in a copy of the user's manuscript; never overwrite the source."""
    from docx.shared import Pt

    doc = Document(source)
    captions = [p for p in doc.paragraphs if p.text.startswith("Table 1.")]
    if len(captions) != 1 or len(doc.tables) != 1:
        raise ValueError("expected exactly one Table 1 caption and table")
    caption = captions[0]
    caption.clear()
    run = caption.add_run(f"{CAPTION_LABEL}. ")
    run.bold = True
    caption.add_run(CAPTION)

    table = doc.tables[0]
    rows = display_rows()
    while len(table.rows) < len(rows) + 1:
        table.add_row()
    for j, width in enumerate(WIDTHS):
        table.columns[j].width = Inches(width)
    for ri, values in enumerate([HEADER, *rows]):
        for ci, value in enumerate(values):
            cell = table.cell(ri, ci)
            cell.text = ""
            for pi, line in enumerate(value.split("\n")):
                paragraph = cell.paragraphs[0] if pi == 0 else cell.add_paragraph()
                paragraph.paragraph_format.space_after = Pt(0)
                paragraph.paragraph_format.space_before = Pt(0)
                if not line:
                    paragraph.paragraph_format.line_spacing = Pt(3)
                run = paragraph.add_run(line)
                run.font.name = "Times New Roman"
                run.font.size = Pt(9.5)
                if ri == 0:
                    run.bold = True
                elif ci == 1:
                    run.italic = True
                    run.bold = variable_line(values[0], line)

    # The original document has an empty paragraph immediately following Table 1.
    # Reuse it for the legend, preserving all later paragraphs, figures, and notes.
    from docx.text.paragraph import Paragraph
    next_element = table._element.getnext()
    if next_element is None or not next_element.tag.endswith("}p"):
        raise ValueError("Table 1 is not followed by an editable paragraph")
    notes_paragraph = Paragraph(next_element, table._parent)
    if notes_paragraph.text.strip():
        raise ValueError("expected an empty paragraph after Table 1; source changed")
    notes_paragraph.clear()
    notes_paragraph.paragraph_format.line_spacing = 1.0
    notes_paragraph.paragraph_format.keep_together = True
    notes_paragraph.paragraph_format.space_before = Pt(0)
    notes_paragraph.paragraph_format.space_after = Pt(0)
    notes_paragraph.paragraph_format.first_line_indent = Pt(0)
    notes_prefix = notes_paragraph.add_run("Notes: ")
    notes_prefix.italic = True
    notes_prefix.font.size = Pt(9)
    notes_paragraph.add_run(NOTES).font.size = Pt(9)

    # python-docx serializes unrelated package parts on save. Transfer only the edited
    # document XML into a copy of the original package so comments, styles, media and
    # relationships retain their exact original bytes.
    stream = BytesIO()
    doc.save(stream)
    stream.seek(0)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(source) as original, ZipFile(stream) as edited, ZipFile(destination, "w") as out:
        for entry in original.infolist():
            data = edited.read(entry.filename) if entry.filename == "word/document.xml" else original.read(entry.filename)
            out.writestr(entry, data)
    return destination


if __name__ == "__main__":
    build()
    if "--sync-manuscript" in sys.argv:
        source = OUT_DIR / "Anonymized_Main_Manuscript_v2_2_FiguresUpdated.docx"
        destination = OUT_DIR / "Anonymized_Main_Manuscript_v2_2_PromptTableUpdated.docx"
        print(f"WROTE {sync_manuscript(source, destination)}")
