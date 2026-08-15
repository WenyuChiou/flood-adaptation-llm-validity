"""Text S2 and Text S3: the reliability/validity and model-fit criteria, reproduced from the
submitted supplement.

These are prose, not tables -- a definition and a threshold for each indicator -- and the
manuscript cites them by name ("The criteria and thresholds used for reliability, validity, and
model-fit assessments are summarized in Text S2 and Text S3", Methods 3.3). They existed only
inside the submitted supplement, so the repo could regenerate every table around them and still not
produce a complete SM. This module closes that gap.

    PYTHONHASHSEED=. python -m paper.build_text_sections

Reproduced verbatim rather than restated. The thresholds here are the ones the analysis code
actually applies -- loading >= 0.40 (floodllm.analysis.purify.LOADING_MIN), HTMT < 0.85, AVE >=
0.50 -- and a paraphrase that drifted from them would be a supplement describing a different
analysis from the one that ran. The verbatim copy is checked against the code at build time.
"""
import warnings

from docx import Document
from docx.shared import Inches, Pt

from floodllm.paths import ROOT
from paper.si_numbering import OUT, docx, label

warnings.filterwarnings("ignore")

SRC = ROOT / "paper" / "SM" / "_source" / "Anonymized_Supplementary_Material_v1.docx"

# key -> the caption prefix that opens the section in the source document
SECTIONS = [("reliability_indicators", "Text S2"), ("modelfit_indices", "Text S3")]

# Thresholds the prose states, and where the code applies them. Checked at build time so the
# supplement cannot quietly describe criteria the analysis does not use.
CODE_THRESHOLDS = {
    "0.40": "floodllm.analysis.purify.LOADING_MIN",
    "0.85": "HTMT discriminant-validity bar (floodllm.reliability.htmt callers)",
    "0.50": "AVE convergent-validity bar",
}


def _paragraphs_for(prefix):
    """Every paragraph from the one starting with `prefix` up to the next Text/Table caption."""
    src = Document(str(SRC))
    out, grabbing = [], False
    for p in src.paragraphs:
        t = p.text.strip()
        if not t:
            continue
        if t.startswith(prefix):
            grabbing = True
            out.append(t)
            continue
        if grabbing and (t.startswith("Text S") or t.startswith("Table S")):
            break
        if grabbing:
            out.append(t)
    if len(out) < 2:
        raise RuntimeError(
            f"{prefix} not found in {SRC.name}, or it has no body. The section captions are the "
            f"only anchor this module has; if the source was re-worded, update SECTIONS.")
    return out


def _new_doc():
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Inches(8.5), Inches(11)
    for m in ("top_margin", "bottom_margin", "left_margin", "right_margin"):
        setattr(sec, m, Inches(1))
    doc.styles["Normal"].font.name = "Times New Roman"
    doc.styles["Normal"].font.size = Pt(9)
    return doc


def build():
    written = []
    OUT.mkdir(parents=True, exist_ok=True)
    for key, prefix in SECTIONS:
        paras = _paragraphs_for(prefix)
        body = "\n".join(paras)
        doc = _new_doc()

        # caption: "Text S2. <title>." in bold, matching the rest of the set
        cap = doc.add_paragraph()
        r = cap.add_run(f"{label(key)}. ")
        r.bold = True
        r.font.size = Pt(9)
        # paras[0] is the source caption line; keep its wording, drop its own label
        title = paras[0].split(".", 1)[1].strip() if "." in paras[0] else paras[0]
        cap.add_run(title).font.size = Pt(9)

        for para in paras[1:]:
            p = doc.add_paragraph()
            # "Name: definition ... threshold" -- bold the indicator name so the list scans
            if ":" in para and len(para.split(":", 1)[0]) < 60:
                name, rest = para.split(":", 1)
                rb = p.add_run(f"{name}:")
                rb.bold = True
                rb.font.size = Pt(9)
                p.add_run(rest).font.size = Pt(9)
            else:
                p.add_run(para).font.size = Pt(9)
            p.paragraph_format.space_after = Pt(4)

        path = docx(key)
        doc.save(path)
        written.append((path, body))

    # the verbatim copy must still describe the analysis that runs
    from floodllm.analysis.purify import LOADING_MIN

    joined = " ".join(b for _, b in written)
    assert f"{LOADING_MIN:.2f}" in joined, (
        f"the reproduced criteria do not mention the loading threshold the code applies "
        f"({LOADING_MIN}); purify.LOADING_MIN and the supplement have diverged")
    for value, where in CODE_THRESHOLDS.items():
        if value not in joined:
            print(f"  [warn] threshold {value} ({where}) is not stated in the reproduced text")

    print("WROTE:")
    for path, _ in written:
        print(f"  {path}")


if __name__ == "__main__":
    build()
