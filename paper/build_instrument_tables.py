"""Build the instrument + operationalization exhibits that open the supplement: the survey
instrument (a Text item), item_coding_scheme, poverty_thresholds and marginalization_indicators.
Their numbers live in paper/si_numbering.py and are never written down here.

SOURCE: paper/SM/_source/Anonymized_Supplementary_Material_v1.docx -- THIS paper's submitted
supplement, which is what collaborators and reviewers hold. It was previously the PRIOR study's SM
(sem_paper_base/, removed 2026-08-14); that was wrong once this paper had a supplement of its own, and
the two disagree on item wording (see _apply_administered_wording).

These are INSTRUMENT / DEFINITION tables (static), so each is reproduced by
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
import re
import warnings
from copy import deepcopy

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, Inches

from floodllm import config
from floodllm.paths import ROOT
from paper.si_numbering import OUT, docx, label

warnings.filterwarnings("ignore")

SRC = ROOT / "paper" / "SM" / "_source" / "Anonymized_Supplementary_Material_v1.docx"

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
        if "question list and coding" in cap or "item list and coding" in cap:
            coding = obj; coding_seen = True
        elif "poverty guideline" in cap or "poverty threshold" in cap:
            poverty = obj
        elif "marginalization indicator" in cap or "distribution of indicator" in cap:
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


def _norm(t):
    """Compare item wording without tripping on typography or numbering."""
    t = (t or "").replace("’", "'").replace("‘", "'")
    t = t.replace("“", '"').replace("”", '"')
    t = re.sub(r"^\s*\d+\.\s*", "", t)          # the questionnaire numbers items within each block
    return re.sub(r"\s+", " ", t).strip().rstrip(".").lower()


def _apply_administered_wording(tbl):
    """Rewrite questionnaire cells to the wording Qualtrics actually administered.

    The submitted supplement's instrument disagrees with the fielded instrument on seven items --
    "affordable" for "cost-effective", "my house" for "houses", and, for Q21_10/Q21_11, the two
    item texts appear against each other's numbers. Respondents and the LLM arm both saw the
    administered version, so an instrument table printing the other one shows wording nobody
    answered.

    Done as ONE simultaneous pass keyed on the ORIGINAL cell text. Q21_10/Q21_11 are a SWAP, so a
    naive second pass over already-rewritten cells would put them straight back."""
    swaps = {}
    for key, admin in config.ITEM_TEXT_ADMINISTERED.items():
        published = config.ITEM_TEXT.get(key)
        if published and _norm(published) != _norm(admin):
            swaps[_norm(published)] = admin
    if not swaps:
        return 0
    fixed, seen = 0, set()
    for row in tbl.rows:
        for cell in row.cells:
            # Dedup on the ELEMENT, not id(element). python-docx hands out a fresh lxml proxy each
            # time, and a collected proxy's id() is reused for an unrelated element -- so an id()
            # set silently skipped real cells (measured: 1 of 3 matches survived in one table).
            # Keeping the elements also keeps their proxies alive for the length of the pass.
            if cell._tc in seen:                # merged cells surface once per spanned position
                continue
            seen.add(cell._tc)
            for para in cell.paragraphs:
                new = swaps.get(_norm(para.text))
                if new is None or not para.runs:
                    continue
                m = re.match(r"^\s*(\d+\.\s*)", para.text)
                para.runs[0].text = (m.group(1) if m else "") + new
                for extra in para.runs[1:]:     # single-run cells in practice; be safe anyway
                    extra.text = ""
                fixed += 1
    return fixed


def build():
    src = Document(str(SRC))
    q, coding, poverty, indic = _source_tables(src)
    n_fixed = sum(_apply_administered_wording(tbl) for _, tbl in q)
    expected = len({_norm(config.ITEM_TEXT[k]) for k in config.ITEM_TEXT_ADMINISTERED
                    if k in config.ITEM_TEXT
                    and _norm(config.ITEM_TEXT[k]) != _norm(config.ITEM_TEXT_ADMINISTERED[k])})
    assert n_fixed == expected, (
        f"administered-wording pass rewrote {n_fixed} cells but {expected} items differ from the "
        f"submitted instrument -- the source wording changed, so the corrections no longer match "
        f"and the instrument table would silently ship the wrong text")
    OUT.mkdir(parents=True, exist_ok=True)
    written = []

    # ---- survey_instrument (bundle the 10 question-group matrices) ---------------
    doc = _new_doc()
    _caption(doc, label("survey_instrument"),
             "Flood adaptation household survey instrument. The questionnaire as administered, "
             "by section; response scales are shown as presented.")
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
    _notes(doc, "Reproduced from the submitted supplementary material, with the wording of "
                f"{n_fixed} items corrected to what Qualtrics actually administered (see "
                "floodllm/config.py::ITEM_TEXT_ADMINISTERED). Blank response cells are the scale "
                "points offered to respondents.")
    p = docx("survey_instrument"); doc.save(p); written.append(p)

    # ---- item_coding_scheme -----------------------------------------------------
    doc = _new_doc()
    cap = _caption(doc, label("item_coding_scheme"),
                   "Item list and coding scheme. Variable names, short codes, "
                   "the corresponding questionnaire item, response scale/type, and source.")
    coding_el = _append_table(doc, coding, cap)
    nsec = _bake_section_numbers(coding_el)   # restore the 'Part I..N.' section-header prefixes
    assert nsec == 9, f"expected 9 coding-scheme section headers, baked {nsec}"
    _notes(doc, "Reproduced verbatim from the submitted supplementary material. "
                "MCQ = multiple-choice question.")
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
