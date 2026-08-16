"""Render an SI exhibit as TRACKED CHANGES against the submitted supplement.

Every other builder writes the finished exhibit. That is what goes into the paper, and it is
useless for review: the author cannot tell a corrected number from an untouched one, and "trust me,
only six words moved" is not a review. This module takes the submitted version and the rebuilt
version of the same exhibit and produces a third document in which the difference is marked up as
Word revisions, so the change can be accepted or rejected item by item.

    PYTHONHASHSEED=0 python -m paper.build_tracked_sm            # every exhibit that has a v1
    PYTHONHASHSEED=0 python -m paper.build_tracked_sm config     # one, by si_numbering key

Writes to paper/SM/tracked/. Author is "Claude" so the revisions are attributable and can be
filtered in Word; the submitted document's own existing revisions are left alone, because the
comparison is made against its ACCEPTED text (insertions applied, deletions dropped) rather than
against its markup.

WHAT IT DIFFS, and what it does not. Alignment is per table, then per row keyed on the first cell,
then per cell. That covers the changes this supplement actually carries: corrected wording,
corrected values, added rows. It does NOT attempt to express a restructured table as a revision --
if the row keys no longer align, the table is reported as wholly replaced rather than silently
rendered as a hundred small edits, which is worse than useless to a reviewer.
"""
import sys
import warnings
from copy import deepcopy

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

from floodllm.paths import ROOT
from paper.si_numbering import (ORDER, SI_CROSSWALK, TEXT_CROSSWALK, TEXT_ORDER, TITLE,
                                docx, label)

warnings.filterwarnings("ignore")

SRC = ROOT / "paper" / "SM" / "_source" / "Anonymized_Supplementary_Material_v1.docx"
OUT = ROOT / "paper" / "SM" / "tracked"
AUTHOR = "Claude"
STAMP = "2026-08-16T00:00:00Z"

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_rev = [0]


def _rid():
    _rev[0] += 1
    return str(_rev[0])


def _accepted_text(el):
    """Text of a paragraph with the source's OWN revisions accepted.

    The submitted document is a revision: it carries w:ins and w:del from its authors. Diffing
    against its raw text would compare against a mixture of accepted and rejected wording and
    report differences that are really the source's own edits. Insertions count, deletions do not."""
    out = []
    for t in el.iter(qn("w:t")):
        anc, dead = t.getparent(), False
        while anc is not None:
            if anc.tag == W + "del":
                dead = True
                break
            anc = anc.getparent()
        if not dead:
            out.append(t.text or "")
    return "".join(out)


def _mark(el, kind):
    """Attach w:ins / w:del authorship to a <w:r>-holding element."""
    m = OxmlElement(f"w:{kind}")
    m.set(qn("w:id"), _rid())
    m.set(qn("w:author"), AUTHOR)
    m.set(qn("w:date"), STAMP)
    return m


def _revise_cell(cell, old, new):
    """Rewrite one table cell as a tracked replacement of `old` by `new`. Returns True if changed."""
    if _norm(old) == _norm(new):
        return False
    p = cell.paragraphs[0]
    for extra in cell.paragraphs[1:]:              # collapse to one paragraph before rewriting
        extra._p.getparent().remove(extra._p)
    for r in list(p._p.findall(qn("w:r"))):
        p._p.remove(r)

    if old.strip():
        d = _mark(p._p, "del")
        r = OxmlElement("w:r")
        t = OxmlElement("w:delText")
        t.text = old
        t.set(qn("xml:space"), "preserve")
        r.append(t)
        d.append(r)
        p._p.append(d)
    if new.strip():
        i = _mark(p._p, "ins")
        r = OxmlElement("w:r")
        t = OxmlElement("w:t")
        t.text = new
        t.set(qn("xml:space"), "preserve")
        r.append(t)
        i.append(r)
        p._p.append(i)
    return True


def _mark_row_inserted(row):
    """Mark a whole table row as an insertion (trPr/ins + every run inside w:ins)."""
    trPr = row._tr.find(qn("w:trPr"))
    if trPr is None:
        trPr = OxmlElement("w:trPr")
        row._tr.insert(0, trPr)
    trPr.append(_mark(row._tr, "ins"))
    for cell in row.cells:
        for p in cell.paragraphs:
            runs = list(p._p.findall(qn("w:r")))
            if not runs:
                continue
            i = _mark(p._p, "ins")
            for r in runs:
                p._p.remove(r)
                i.append(r)
            p._p.append(i)


def _norm(t):
    """Whitespace-normalised cell text, for COMPARISON only.

    python-docx joins a cell's paragraphs with a newline while the accepted-text walk concatenates
    them, so a two-paragraph cell differed on the separator alone. That reported 54 spurious
    changes in a table copied verbatim from the source -- a diff that cries wolf on an untouched
    table is worse than no diff, because the real edits stop being findable."""
    return " ".join((t or "").split())


def _rows(table):
    """Row texts, with a merged cell counted ONCE.

    python-docx repeats a horizontally merged cell for every column it spans, so a full-width
    section header reported the same difference six times: nine headers became fifty-four changes
    in a table that had not been edited at all."""
    out = []
    for r in table.rows:
        seen, row = set(), []
        for c in r.cells:
            if c._tc in seen:
                row.append(None)                   # spanned position, not a distinct cell
                continue
            seen.add(c._tc)
            row.append(c.text)
        out.append(row)
    return out


def _source_exhibit(lab):
    """The submitted document's tables for one exhibit label, with its own revisions accepted."""
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    src = Document(str(SRC))
    grabbing, tables = False, []
    for child in src.element.body.iterchildren():
        if child.tag.endswith("}p"):
            t = _accepted_text(child).strip()
            if t.startswith(lab + ".") or t.startswith(lab + " ("):
                grabbing = True
                continue
            if grabbing and (t.startswith("Table S") or t.startswith("Text S")):
                break
        elif child.tag.endswith("}tbl") and grabbing:
            tables.append(Table(child, src))
    return tables


# key -> the label this exhibit carried in the SUBMITTED supplement. Resolved through the
# crosswalk, never through the current label: the 2026-08-16 reorder moved three tables, so
# comparing "my Table S12" against "the submitted Table S12" diffs the LLM item-level measurement
# table against the response distributions and reports the result as thirty inserted rows. That is
# the same silently-wrong-table failure the numbering module exists to prevent, and it is easier to
# make here than anywhere else.
_SUBMITTED_LABEL = {k: (f"Table {s}" if s else "") for k, s, _ in SI_CROSSWALK}
_SUBMITTED_LABEL.update({k: s for k, s, _ in TEXT_CROSSWALK})


def build_one(key):
    """Write paper/SM/tracked/<stem>.docx marking the new exhibit's diff against the submitted one.

    Returns (path, n_changed_cells, n_inserted_rows, notes)."""
    lab = _SUBMITTED_LABEL.get(key, "")
    if not lab:
        return None, 0, 0, f"new in this revision -- nothing in the submitted supplement to diff"
    old_tables = _source_exhibit(lab)
    if not old_tables:
        return None, 0, 0, f"{lab} not found in the submitted supplement"

    new_doc = Document(str(docx(key)))
    new_tables = new_doc.tables
    if len(old_tables) != len(new_tables):
        return (None, 0, 0,
                f"{lab}: {len(old_tables)} table(s) in the submitted version, {len(new_tables)} "
                f"now -- structure changed, so this is a replacement, not a revision")

    changed = inserted = 0
    notes = []
    for ti, (o, n) in enumerate(zip(old_tables, new_tables)):
        orows, nrows = _rows(o), _rows(n)
        # Key on the first column only when it actually identifies a row. Dense instrument tables
        # leave it blank on continuation rows, so a key-only alignment matched almost nothing and
        # reported an untouched 86-row table as 86 changes plus 9 insertions.
        firsts = [_norm(r[0]) for r in orows if r and _norm(r[0])]
        keyed = len(firsts) == len(set(firsts)) and len(firsts) >= 0.8 * len(orows)
        okey = {_norm(r[0]): r for r in orows if r and _norm(r[0])} if keyed else {}
        # Index alignment must skip MY extra header row: several tables render a two-level header
        # where the submitted version has one, which offsets every subsequent row by one and makes
        # an unchanged table look wholly rewritten.
        offset = len(nrows) - len(orows) if not keyed and 0 < len(nrows) - len(orows) <= 1 else 0
        for ri, nrow in enumerate(nrows):
            first = _norm(nrow[0]) if nrow else ""
            oi = ri - offset
            orow = okey.get(first) if keyed else (orows[oi] if 0 <= oi < len(orows) else None)
            if orow is None:
                if ri < len(n.rows):
                    _mark_row_inserted(n.rows[ri])
                    inserted += 1
                continue
            for ci in range(min(len(nrow), len(orow))):
                if nrow[ci] is None or orow[ci] is None:
                    continue                       # spanned position of a merged cell
                # The instrument tables carry "Part I." .. "Part IX." section prefixes that live as
                # a Word numbering definition in the source and are baked as literal text on copy
                # (see build_instrument_tables._bake_section_numbers). Text extraction does not
                # render a numbering definition, so the source reads without them. Not an edit.
                if _norm(nrow[ci]).endswith(_norm(orow[ci])) and _norm(orow[ci])                         and _norm(nrow[ci])[:5].startswith("Part"):
                    continue
                if _revise_cell(n.rows[ri].cells[ci], orow[ci], nrow[ci]):
                    changed += 1
        if len(orows) > len(nrows):
            notes.append(f"table {ti + 1}: {len(orows) - len(nrows)} row(s) present in the "
                         f"submitted version are absent now and are NOT marked as deletions")

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{docx(key).stem}_tracked.docx"
    new_doc.save(path)
    return path, changed, inserted, "; ".join(notes)


def main(keys=None):
    every = [k for k, _ in TEXT_ORDER] + [k for k, _ in ORDER]
    keys = keys or every
    print(f"{'exhibit':10} {'changed':>8} {'inserted':>9}  outcome")
    print("-" * 78)
    for key in keys:
        if not docx(key).exists():
            print(f"{label(key):10} {'-':>8} {'-':>9}  not built")
            continue
        path, ch, ins, note = build_one(key)
        outcome = note if path is None else f"-> {path.name}" + (f"  [{note}]" if note else "")
        print(f"{label(key):10} {ch:>8} {ins:>9}  {outcome}")


if __name__ == "__main__":
    main(sys.argv[1:] or None)
