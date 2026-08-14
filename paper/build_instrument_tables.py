"""Carry the survey instrument + operationalization tables over from the prior SEM manuscript's
supplementary material into THIS paper's SI: the survey_instrument, item_coding_scheme,
poverty_thresholds and marginalization_indicators tables that open the supplement. Their numbers
live in paper/si_numbering.py and are never written down here.

The prior SM (sem_paper_base/SCS_SM_Clean.docx) held the survey questionnaire, the item coding
scheme, and the marginalization-group operationalization -- none of which were in the recomputed
results set. These are INSTRUMENT / DEFINITION tables (static), so each is reproduced by
deep-copying the source <w:tbl> XML and restyling to the Elsevier/PiDS look: caption above,
Times New Roman, no vertical rules, "Notes:" footnote. Unlike the strict 3-line RESULTS tables
(built by build_table_docx.py), these dense instrument/reference tables deliberately keep
horizontal rules BETWEEN rows for readability (an 86-row codebook, Likert matrices); only the
vertical rules are stripped. One non-verbatim touch, re-baked so it renders identically to the
source: the coding scheme's "Part I..IX" section-header numbering is a list definition (numId)
that a bare <w:tbl> copy does not carry, so those prefixes are re-inserted as literal text.

    PYTHONPATH=. python -m paper.build_instrument_tables

  survey_instrument           the questionnaire administered to respondents, by section
                              (bundles the prior SM's 10 question-group matrices)
  item_coding_scheme          variable names / codes / question mapping / scale / source
  poverty_thresholds          2024 U.S. poverty guidelines used to flag the poverty indicator
  marginalization_indicators  the 3 indicators + count distribution defining MG vs NMG

The first three are static (instrument / external reference) -> faithful verbatim reproduction.
marginalization_indicators is data-dependent AND its exact poverty rule is NOT recoverable from the
current pipeline (only the final Indicators_Satisfied flag is stored; a best-effort re-derivation
matches it for 935/937 households, MG 150 vs the stored 148). Re-deriving would contradict the MG
grouping used everywhere, so it is reproduced from the prior study (base n=936) with a note stating
THIS paper's canonical split is n=937 / MG 148 / NMG 789 (= the recomputed sample-characteristics
table).
"""
import warnings
from copy import deepcopy

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, Inches

from floodllm.paths import ROOT
from paper.si_numbering import OUT, docx, label

warnings.filterwarnings("ignore")

SRC = ROOT / "sem_paper_base" / "SCS_SM_Clean.docx"

# CT_TblPrBase child order (ECMA-376 17.4.60): tblBorders must precede shd/tblLayout/tblCellMar/
# tblLook, so a naive append after those is schema-invalid and order-sensitive renderers may drop it.
_TBLPR_ORDER = ["tblStyle", "tblpPr", "tblOverlap", "bidiVisual", "tblStyleRowBandSize",
                "tblStyleColBandSize", "tblW", "jc", "tblCellSpacing", "tblInd", "tblBorders",
                "shd", "tblLayout", "tblCellMar", "tblLook", "tblCaption", "tblDescription"]
_ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"]


def _insert_ordered(parent, elem):
    """Insert elem into parent (a <w:tblPr>) at its schema-correct position, by local tag name."""
    local = elem.tag.split('}')[1]
    after = set(_TBLPR_ORDER[_TBLPR_ORDER.index(local) + 1:])
    for child in parent:
        if child.tag.split('}')[1] in after:
            child.addprevious(elem)
            return
    parent.append(elem)


def _bake_section_numbers(tbl_el):
    """The coding scheme's full-width section-header rows carry a 'Part %1.' upper-roman list
    numbering (a numId) in the source; a bare <w:tbl> deep-copy does not carry the numbering
    definition, so the 'Part N.' prefixes would silently vanish. Re-bake them as literal text
    (and drop the now-dangling numPr) so the reproduction renders identically to the source."""
    n = 0
    for tr in tbl_el.findall(qn('w:tr')):
        tcs = tr.findall(qn('w:tc'))
        if len(tcs) != 1:                       # single full-width cell == a section header
            continue
        p = tcs[0].find(qn('w:p'))
        if p is None:
            continue
        pPr = p.find(qn('w:pPr'))
        if pPr is not None:
            for np_ in pPr.findall(qn('w:numPr')):
                pPr.remove(np_)
        r = p.find(qn('w:r'))
        t = r.find(qn('w:t')) if r is not None else None
        if t is None:
            continue
        n += 1
        t.text = f"Part {_ROMAN[n - 1]}. " + (t.text or "")
        t.set(qn('xml:space'), 'preserve')
    return n


def _blocks(doc):
    """Yield (kind, obj) over the body in document order: kind is 'p' or 'tbl'."""
    from docx.table import Table
    from docx.text.paragraph import Paragraph
    for child in doc.element.body.iterchildren():
        if child.tag.endswith('}p'):
            yield "p", Paragraph(child, doc)
        elif child.tag.endswith('}tbl'):
            yield "tbl", Table(child, doc)


def _source_tables(doc):
    """Return (questionnaire, coding, poverty, indicators) source Table objects.

    Questionnaire = every table BEFORE the 'Item list and coding scheme' table, each paired with
    its nearest preceding non-empty paragraph (the section title). The three numbered tables are
    located by caption signature so a re-order of the source can't grab the wrong one."""
    q, coding, poverty, indic = [], None, None, None
    last = ""
    coding_seen = False
    for kind, obj in _blocks(doc):
        if kind == "p":
            t = obj.text.strip()
            if t:
                last = t
            continue
        cap = last.lower()
        if "item list and coding" in cap:
            coding = obj; coding_seen = True
        elif "poverty threshold" in cap:
            poverty = obj
        elif "distribution of indicator" in cap:
            indic = obj
        elif not coding_seen:
            q.append((last, obj))   # (section title, table)
        last = ""
    assert coding is not None and poverty is not None and indic is not None, \
        f"missing source table(s): coding={coding is not None}, poverty={poverty is not None}, indic={indic is not None}"
    assert len(q) == 10, f"expected 10 questionnaire tables, found {len(q)}"
    return q, coding, poverty, indic


def _restyle(tbl_el):
    """In-place: TNR font on every run, and PiDS borders (horizontal rules only, no vertical).
    Operates on a <w:tbl> lxml element (already deep-copied into the target doc)."""
    # 1) borders: drop the inherited TableGrid style + any per-cell borders, set table-level
    #    horizontal-only rules.
    tblPr = tbl_el.find(qn('w:tblPr'))
    if tblPr is None:
        tblPr = OxmlElement('w:tblPr'); tbl_el.insert(0, tblPr)
    for st in tblPr.findall(qn('w:tblStyle')):
        tblPr.remove(st)
    for b in tblPr.findall(qn('w:tblBorders')):
        tblPr.remove(b)
    borders = OxmlElement('w:tblBorders')
    for edge, val in [('top', 'single'), ('bottom', 'single'), ('insideH', 'single'),
                      ('left', 'nil'), ('right', 'nil'), ('insideV', 'nil')]:
        e = OxmlElement(f'w:{edge}'); e.set(qn('w:val'), val)
        if val == 'single':
            e.set(qn('w:sz'), '6'); e.set(qn('w:space'), '0'); e.set(qn('w:color'), '000000')
        borders.append(e)
    _insert_ordered(tblPr, borders)
    for tc in tbl_el.iter(qn('w:tc')):          # clear per-cell borders so tblBorders governs
        tcPr = tc.find(qn('w:tcPr'))
        if tcPr is not None:
            for cb in tcPr.findall(qn('w:tcBorders')):
                tcPr.remove(cb)
    # 2) font: TNR 8.5 pt on every run
    for r in tbl_el.iter(qn('w:r')):
        rPr = r.find(qn('w:rPr'))
        if rPr is None:
            rPr = OxmlElement('w:rPr'); r.insert(0, rPr)
        for tag in ('w:rFonts', 'w:sz', 'w:szCs'):
            for ex in rPr.findall(qn(tag)):
                rPr.remove(ex)
        rf = OxmlElement('w:rFonts')
        for a in ('w:ascii', 'w:hAnsi', 'w:cs'):
            rf.set(qn(a), 'Times New Roman')
        rPr.insert(0, rf)
        sz = OxmlElement('w:sz'); sz.set(qn('w:val'), '17'); rPr.append(sz)
        szcs = OxmlElement('w:szCs'); szcs.set(qn('w:val'), '17'); rPr.append(szcs)


def _new_doc():
    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Inches(8.5); sec.page_height = Inches(11)
    for m in ("top_margin", "bottom_margin", "left_margin", "right_margin"):
        setattr(sec, m, Inches(1))
    doc.styles["Normal"].font.name = "Times New Roman"; doc.styles["Normal"].font.size = Pt(9)
    return doc


def _caption(doc, label_text, text):
    p = doc.add_paragraph()
    r = p.add_run(f"{label_text}. "); r.bold = True; r.font.size = Pt(9)
    p.add_run(text).font.size = Pt(9)
    return p


def _append_table(doc, src_tbl, after_para):
    """Deep-copy src_tbl's XML into doc right after after_para, restyle, return the new <w:tbl>."""
    new_el = deepcopy(src_tbl._tbl)
    after_para._p.addnext(new_el)
    _restyle(new_el)
    return new_el


def _notes(doc, text):
    fp = doc.add_paragraph()
    note = text if text.lower().lstrip().startswith("note") else f"Notes: {text}"
    r = fp.add_run(note); r.italic = True; r.font.size = Pt(8)


def _subhead(doc, text):
    p = doc.add_paragraph()
    r = p.add_run(text); r.bold = True; r.italic = True; r.font.size = Pt(9)
    return p


def build():
    src = Document(str(SRC))
    q, coding, poverty, indic = _source_tables(src)
    OUT.mkdir(parents=True, exist_ok=True)
    written = []

    # ---- survey_instrument (bundle the 10 question-group matrices) ---------------
    doc = _new_doc()
    _caption(doc, label("survey_instrument"),
             "Survey instrument. The questionnaire administered to respondents, "
             "reproduced by section from the prior SEM study; response scales are shown as presented.")
    prev_title = ""
    for i, (title, tbl) in enumerate(q):
        if title:
            sec_title = title; prev_title = title
        elif prev_title:                       # e.g. the Q20 attention check has no header of its own
            sec_title = f"{prev_title} (cont.)"
        else:
            sec_title = f"Section {i + 1}"
        sub = _subhead(doc, sec_title)
        _append_table(doc, tbl, sub)
        doc.add_paragraph()   # spacer between question-group tables
    _notes(doc, "Reproduced verbatim from the prior SEM manuscript's supplementary material. "
                "Item wording and response options are unchanged; blank response cells are the "
                "scale points offered to respondents.")
    p = docx("survey_instrument"); doc.save(p); written.append(p)

    # ---- item_coding_scheme -----------------------------------------------------
    doc = _new_doc()
    cap = _caption(doc, label("item_coding_scheme"),
                   "Item list and coding scheme. Variable names, short codes, "
                   "the corresponding questionnaire item, response scale/type, and source.")
    coding_el = _append_table(doc, coding, cap)
    nsec = _bake_section_numbers(coding_el)   # restore the 'Part I..N.' section-header prefixes
    assert nsec == 9, f"expected 9 coding-scheme section headers, baked {nsec}"
    _notes(doc, "Reproduced verbatim from the prior SEM manuscript's supplementary material "
                "(item list and coding scheme). MCQ = multiple-choice question.")
    p = docx("item_coding_scheme"); doc.save(p); written.append(p)

    # ---- poverty_thresholds (static external reference) --------------------------
    doc = _new_doc()
    cap = _caption(doc, label("poverty_thresholds"),
                   "Federal poverty thresholds by household size. U.S. federal "
                   "poverty guidelines (annual income) at 100-400% of the poverty level, used to "
                   "flag the poverty indicator in the marginalization index.")
    _append_table(doc, poverty, cap)
    _notes(doc, "U.S. Department of Health and Human Services poverty guidelines (a fixed external "
                "reference). The poverty indicator flags households below 150% of the guideline for "
                "their household size.")
    p = docx("poverty_thresholds"); doc.save(p); written.append(p)

    # ---- marginalization_indicators + distribution (provenance note) -------------
    doc = _new_doc()
    cap = _caption(doc, label("marginalization_indicators"),
                   "Marginalization indicators and their distribution in the "
                   "sample. The three binary indicators and the count-of-indicators distribution "
                   "that operationalize the marginalized (MG) vs non-marginalized (NMG) split.")
    _append_table(doc, indic, cap)
    _notes(doc, "Operationalization reproduced from the prior SEM study (base sample n=936; MG "
                "satisfies >=2 of 3 indicators). THIS paper's analysis sample is n=937 (MG 148 / "
                "NMG 789) -- the one-respondent difference is the same update carried by the "
                f"recomputed sample-characteristics table ({label('sample_characteristics')}). The "
                "exact income-to-threshold rule for the poverty indicator is not reproduced in the "
                "current pipeline (only the final group flag is stored), so the per-indicator "
                "counts are shown as reported by the prior study.")
    p = docx("marginalization_indicators"); doc.save(p); written.append(p)

    print("WROTE:")
    for path in written:
        print(f"  {path}")


if __name__ == "__main__":
    build()
