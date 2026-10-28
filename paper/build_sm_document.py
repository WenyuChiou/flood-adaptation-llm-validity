"""Assemble the whole supplement into one document, in si_numbering order.

The repo builds every exhibit as its own DOCX, which is right for regenerating one table without
touching the rest -- and it means the SM a reviewer reads has never actually existed as a file. It
was assembled by hand, which is where an exhibit gets dropped, duplicated, or left at a number the
manuscript no longer uses.

    PYTHONHASHSEED=0 python -m paper.build_sm_document

Reads paper/SM/tables/*.docx and concatenates them in the order si_numbering defines, Text series
then Table series. It COMPOSES; it never computes. Anything wrong in a table is wrong in its own
builder, and rerunning this will not fix it.

It REFUSES to write a partial supplement. A missing exhibit is not a warning here: a supplement
assembled with a hole in it looks complete, gets sent, and the hole is found by a reviewer. Run the
builders it names, then run this.
"""
import warnings

from docx import Document
from docx.enum.text import WD_BREAK
from docx.shared import Inches, Pt

from floodllm.paths import ROOT
from paper.si_numbering import ORDER, TEXT_ORDER, TITLE, docx, label

warnings.filterwarnings("ignore")

OUT_PATH = ROOT / "paper" / "SM" / "Supplementary_Material.docx"

# key -> the module that produces it, for the message when one is missing
OWNER = {
    "survey_instrument": "paper.build_instrument_tables",
    "item_coding_scheme": "paper.build_instrument_tables",
    "poverty_thresholds": "paper.build_instrument_tables",
    "marginalization_indicators": "paper.build_instrument_tables",
    "reliability_indicators": "paper.build_text_sections",
    "modelfit_indices": "paper.build_text_sections",
    "sample_characteristics": "paper.build_demographics_table",
    "reliability_runs": "paper.build_run_measurement_fit",
    "modelfit_runs": "paper.build_run_measurement_fit",
    "run_range": "paper.build_runrange_table",
    "cfa_stability": "paper.build_cfa_stability_table",
    "quality_verdicts": "paper.build_measurement_comparison_tables",
    "threshold_sensitivity": "paper.build_measurement_comparison_tables",
    "verdict_stability": "paper.build_verdict_stability_table",
    "group_level_contrasts": "paper.build_group_comparison_tables",
    "human_mga": "paper.build_group_comparison_tables",
}
DEFAULT_OWNER = "paper.build_si_tables"


def _new_doc():
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Inches(8.5), Inches(11)
    for m in ("top_margin", "bottom_margin", "left_margin", "right_margin"):
        setattr(sec, m, Inches(1))
    doc.styles["Normal"].font.name = "Times New Roman"
    doc.styles["Normal"].font.size = Pt(9)
    return doc


def _append(target, source_path):
    """Copy every block of source_path into target, preserving its own formatting.

    Deep-copies the body elements rather than re-rendering, so an exhibit appears in the assembled
    document exactly as its builder produced it -- the alternative is a second layout pass that can
    silently differ from the file the builder was checked against."""
    from copy import deepcopy

    src = Document(str(source_path))
    for child in src.element.body.iterchildren():
        if child.tag.endswith("}sectPr"):        # the source's page setup, not wanted here
            continue
        # Word requires w:sectPr to remain the final body child. Appending after it makes the
        # document order invalid; subsequent page-break paragraphs inserted by python-docx then
        # collect before sectPr while all exhibit content sits after it, producing a run of blank
        # pages at the front. Insert each copied block immediately before sectPr instead.
        body = target.element.body
        sect_pr = body.sectPr
        body.insert(body.index(sect_pr), deepcopy(child))


def build(out_path=OUT_PATH):
    every = [(k, True) for k, _ in TEXT_ORDER] + [(k, False) for k, _ in ORDER]

    missing = [(k, docx(k)) for k, _ in every if not docx(k).exists()]
    if missing:
        owners = sorted({OWNER.get(k, DEFAULT_OWNER) for k, _ in missing})
        lines = "\n".join(f"    {label(k):10} {TITLE[k][:64]}" for k, _ in missing)
        raise RuntimeError(
            f"REFUSING to assemble: {len(missing)} of {len(every)} exhibits are missing.\n"
            f"{lines}\n"
            f"  Build them first:\n"
            + "\n".join(f"    PYTHONHASHSEED=0 python -m {m}" for m in owners)
            + "\n  A supplement assembled with a hole in it looks complete and gets sent.")

    doc = _new_doc()
    doc.add_paragraph().add_run("Supplementary Material").bold = True

    for i, (key, _is_text) in enumerate(every):
        if i:                                     # each exhibit starts on its own page
            doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
        _append(doc, docx(key))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out_path)
    print(f"assembled {len(every)} exhibits -> {out_path}")
    for key, _ in every:
        print(f"  {label(key):10} {TITLE[key][:66]}")
    return out_path


if __name__ == "__main__":
    build()
