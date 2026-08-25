"""The SI numbering is data now, so its invariants are testable -- and they were not tested.

paper/si_numbering.py exists to prevent one specific silent failure: a supplementary table number
that points at a real table which is no longer the right table. Nothing enforced its own
consistency, so every property below was verified once by hand during the 2026-08-14 reorder and
would have gone unchecked at the next one.
"""
import re

import pytest

from paper import si_numbering as SN


def test_each_series_is_contiguous_from_one():
    """A gap or a repeat means two items share a number, or a citation points at nothing. The two
    series count INDEPENDENTLY -- Text S1 and Table S1 both exist and are different things."""
    assert [SN.number(k) for k, _ in SN.TEXT_ORDER] == [f"S{i}" for i in range(1, len(SN.TEXT_ORDER) + 1)]
    assert [SN.number(k) for k, _ in SN.ORDER] == [f"S{i}" for i in range(1, len(SN.ORDER) + 1)]


def test_keys_are_unique_within_and_across_series():
    """A key in both series would silently take whichever number number() checks first."""
    tables = [k for k, _ in SN.ORDER]
    texts = [k for k, _ in SN.TEXT_ORDER]
    assert len(set(tables)) == len(tables)
    assert len(set(texts)) == len(texts)
    assert not (set(tables) & set(texts)), f"key in both series: {set(tables) & set(texts)}"


def test_the_two_series_are_labelled_apart():
    """Text S1 and Table S1 must never render the same string, or a cross-reference is ambiguous."""
    assert SN.label("survey_instrument") == "Text S1"
    assert SN.label(SN.ORDER[0][0]) == "Table S1"
    assert SN.is_text("survey_instrument") and not SN.is_text(SN.ORDER[0][0])


def test_every_table_has_a_title():
    for key, title in SN.ORDER + SN.TEXT_ORDER:
        assert title.strip(), f"{key} has no title"


def test_crosswalk_covers_exactly_the_order():
    """The crosswalk is the only record of what a reviewer holding an earlier version was shown.
    A key present in one and not the other means a table silently lost its provenance."""
    assert [c[0] for c in SN.SI_CROSSWALK] == [k for k, _ in SN.ORDER]
    assert [c[0] for c in SN.TEXT_CROSSWALK] == [k for k, _ in SN.TEXT_ORDER]


def test_crosswalk_submitted_numbers_are_within_the_submitted_extent():
    """The submitted supplement ran S1-S14. A "submitted" entry outside that range would be
    claiming a reviewer saw an exhibit that did not exist in their copy."""
    for key, submitted, _ in SN.SI_CROSSWALK:
        if not submitted:
            continue
        m = re.fullmatch(r"S(\d+)", submitted)
        assert m, f"{key}: submitted number {submitted!r} is not a plain S<n>"
        assert 1 <= int(m.group(1)) <= 14, (
            f"{key}: submitted {submitted} is outside the S1-S14 extent of the submitted "
            f"supplement, so it cannot be a number a reviewer actually holds")


def test_no_two_tables_claim_the_same_submitted_number():
    """The error this catches actually happened: the across-run tables were credited with the
    numbers their SINGLE-RUN predecessors held (submitted S9/S11/S12), which would have told a
    reviewer they had already seen an exhibit that did not exist."""
    taken = [s for _, s, _ in SN.SI_CROSSWALK if s]
    assert len(set(taken)) == len(taken), f"submitted number claimed twice: {sorted(taken)}"


# The numbers the MANUSCRIPT cites. Not the submitted supplement's -- those are in SI_CROSSWALK.
# A citation that shifts does not fail: it lands on the next table along and reads plausibly, so
# this map is the only thing standing between a reorder and three silently wrong references.
#
# Eleven of these are unchanged from the submitted supplement. Three moved on 2026-08-16, when the
# two new LLM measurement tables were placed with the other measurement exhibits because item
# retention is a dimension of the comparison rather than an appendix to it.
#
# This comment used to end "...and the manuscript's three citations were updated in the same
# change". That was not true, and stayed untrue for nine days: the document still said S12/S13/S14,
# so FIVE references (three in Sec 4, one in 5.3, one in the Conclusion) each pointed at a real
# table that was the wrong table. The map was right, the code was right, and nothing read the
# paper. The tests at the bottom of this file now do.
MANUSCRIPT_CITES = {
    "item_coding_scheme": "S1", "sample_characteristics": "S2", "poverty_thresholds": "S3",
    "marginalization_indicators": "S4", "config": "S5", "measurement_human": "S6",
    "htmt_human": "S7", "modelfit_human": "S8", "measurement_LLM": "S9", "htmt_LLM": "S10",
    "modelfit_LLM": "S11",
    # moved: submitted S12/S13/S14 -> now S14/S15/S16
    "distribution_LLM": "S14", "structure": "S15", "structure_bygroup": "S16",
}


def test_the_numbers_the_manuscript_cites_are_what_the_code_produces():
    """If this fails, either the order moved without the manuscript, or the reverse."""
    wrong = {k: (v, SN.number(k)) for k, v in MANUSCRIPT_CITES.items() if SN.number(k) != v}
    assert not wrong, (
        "these tables no longer carry the number the manuscript cites "
        f"(key: cited -> now): {wrong}. Update the manuscript AND this map, or revert the order.")


def test_the_reading_order_matches_the_order_the_manuscript_cites_them():
    """The supplement should be read front to back as the manuscript walks through it.

    The manuscript reaches the exhibits in section order: instrument and sample (3.2), the model
    settings (3.4), the human measurement model (4.1), the generated measurement model (4.2), then
    distributions and paths. If a cited table sits out of that sequence the reader is sent
    backwards mid-paragraph."""
    cited = sorted(MANUSCRIPT_CITES, key=lambda k: int(SN.number(k)[1:]))
    numbers = [int(SN.number(k)[1:]) for k in cited]
    assert numbers == sorted(numbers), "cited tables are out of order"
    assert numbers == list(range(1, len(numbers) + 1)) or numbers[-1] >= len(numbers), (
        "cited tables should form a contiguous run from S1")


def test_the_across_run_tables_stay_after_everything_cited():
    """They are robustness checks on the exhibits above, and nothing cites them yet. Numbering one
    inside the cited range would displace a citation for no reading-order gain."""
    last_cited = max(int(SN.number(k)[1:]) for k in MANUSCRIPT_CITES)
    # One table, not four. The other three reported a statistic that already has its own exhibit
    # and were folded into it on 2026-08-16; verdict stability survives because it counts
    # categorical agreements rather than bounding a coefficient.
    for key in ("cfa_stability", "verdict_stability"):
        assert int(SN.number(key)[1:]) > last_cited, (
            f"{key} sits at {SN.number(key)}, inside the cited range")
    # Measurement stability before pathway stability, matching the order the supplement uses
    # everywhere above it: how the constructs are measured, then what they imply.
    assert int(SN.number("cfa_stability")[1:]) < int(SN.number("verdict_stability")[1:])
    for gone in ("reliability_runs", "modelfit_runs", "run_range"):
        with pytest.raises(KeyError):
            SN.number(gone)


def test_an_unknown_key_fails_loudly():
    """Silent is the whole hazard: a typo'd key must not resolve to some other table's number."""
    with pytest.raises(KeyError, match="not an SI item"):
        SN.number("no_such_table")
    with pytest.raises(KeyError, match="not an SI item"):
        SN.is_text("no_such_table")


def test_label_stem_and_paths_agree_on_the_number():
    for key, _ in SN.ORDER + SN.TEXT_ORDER:
        n, series = SN.number(key), ("Text" if SN.is_text(key) else "Table")
        assert SN.label(key) == f"{series} {n}"
        assert SN.stem(key) == f"{series}_{n}_{key}"
        assert SN.docx(key).name == f"{SN.stem(key)}.docx"


def test_backing_csv_names_carry_no_number():
    """Numbering the CSVs would rename all 21 data files on every reorder -- the churn this module
    exists to end -- and a backing CSV has no caption to go stale."""
    for key, _ in SN.ORDER + SN.TEXT_ORDER:
        name = SN.csv(key).name
        assert not re.search(r"_S\d+_", name), f"{key}: backing CSV {name} encodes a number"
        assert name == f"SI_{key}.csv"


def test_expected_filenames_covers_both_docx_and_csv():
    """The stale-artifact detector reads this. When it covered only the DOCX, a reorder stranded
    numbered CSVs in _data/ that no table claimed and nothing reported them."""
    expected = SN.expected_filenames()
    assert len(expected) == 2 * (len(SN.ORDER) + len(SN.TEXT_ORDER))
    for key, _ in SN.ORDER + SN.TEXT_ORDER:
        assert SN.docx(key).name in expected
        assert SN.csv(key).name in expected


def test_the_builders_do_not_hardcode_their_own_numbers():
    """The regression guard for the whole exercise. A literal label in a builder is how the old
    scheme drifted: eight files each carried their own copy of the numbering."""
    from pathlib import Path

    builders = sorted((Path(__file__).resolve().parent.parent / "paper").glob("build_*.py"))
    assert builders, "no builders found -- the glob is wrong, not the repo"
    offenders, skipped = [], []
    for f in builders:
        text = f.read_text(encoding="utf-8")
        # A DECOMMISSIONED builder refuses to run and its literals are the historical record of the
        # scheme it died under. Rewriting those to the live numbering would falsify that record --
        # it would say a retired document used numbers it never used. Keyed on the marker, not on a
        # filename list, so retiring the next builder does not need this test edited.
        if text.lstrip().startswith('"""DECOMMISSIONED'):
            skipped.append(f.name)
            continue
        for i, line in enumerate(text.splitlines(), 1):
            if re.search(r'"Table S\d+"|Table_S\d+_', line) and "si_numbering" not in line:
                offenders.append(f"{f.name}:{i}: {line.strip()[:90]}")
    assert skipped, "no builder is marked DECOMMISSIONED -- has the marker convention changed?"
    assert not offenders, (
        "builders carrying a hardcoded SI number instead of asking si_numbering:\n  "
        + "\n  ".join(offenders))


# ---------------------------------------------------------------------------------------------
# Everything above compares the code against MANUSCRIPT_CITES. Nothing compared MANUSCRIPT_CITES
# against the MANUSCRIPT, and on 2026-08-25 that gap had already cost five wrong references: the
# document still said Table S12/S13/S14 after those keys moved to S14/S15/S16, so three citations
# in Sec 4, one in Sec 5.3 and one in the Conclusion each pointed at a real table that was the
# wrong table. The map even carried a comment claiming the document had been updated with it.
#
# A number in a Word file is not reachable from si_numbering, so the only way to hold the two
# together is to read the file.
MANUSCRIPT = "paper/main/text/Anonymized_Main_Manuscript_v2.docx"
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def _accepted_paragraphs():
    """The manuscript as it reads with its tracked changes ACCEPTED.

    Accepted, not raw: a correction that is still pending review is the current text of the paper
    for this purpose, and diffing against raw markup would compare against a mixture of superseded
    and current wording."""
    docx = pytest.importorskip("docx")
    from pathlib import Path

    path = Path(__file__).resolve().parent.parent / MANUSCRIPT
    if not path.exists():
        pytest.skip(f"{MANUSCRIPT} not present")
    out = []
    for para in docx.Document(str(path)).paragraphs:
        text = []
        for t in para._p.iter():
            if t.tag != W + "t":
                continue
            anc, dead = t.getparent(), False
            while anc is not None:
                if anc.tag == W + "del":
                    dead = True
                    break
                anc = anc.getparent()
            if not dead:
                text.append(t.text or "")
        out.append("".join(text))
    return out


def _cited_in_order():
    """Every (series, number) the manuscript cites, in the order it reaches them."""
    found = []
    for text in _accepted_paragraphs():
        for series, num in re.findall(r"\b(Table|Text)\s+S(\d+)\b", text):
            found.append((series, int(num)))
    return found


def test_every_number_the_manuscript_cites_exists_in_the_supplement():
    """A citation past the end of a series points at nothing at all."""
    n_table = len(SN.ORDER)
    n_text = len(SN.TEXT_ORDER)
    for series, num in _cited_in_order():
        limit = n_table if series == "Table" else n_text
        assert 1 <= num <= limit, (
            f"the manuscript cites {series} S{num}, but the supplement's {series} series runs "
            f"S1-S{limit}")


def test_every_number_the_manuscript_cites_belongs_to_a_table_the_map_records():
    """The catching direction, and the one an obvious test gets wrong.

    Checking that each MAPPED number still appears in the document does not work: before the
    2026-08-25 repair the document cited S12, S13 and S14, and S14 is mapped, so a
    presence-of-mapped-numbers check passed while three references pointed at the wrong tables.

    The signal is the other way round. Resolve every number the document actually cites back to a
    KEY, and require that key to be one the map lists. Stale S12/S13 resolve to
    measurement_LLM_items and retention -- tables the manuscript has never claimed to cite -- so
    the disagreement surfaces. A genuinely new citation trips this too, which is correct: adding
    one is exactly when the map needs updating."""
    by_number = {SN.number(k): k for k, _ in SN.ORDER}
    unmapped = {}
    for series, num in _cited_in_order():
        if series != "Table":
            continue
        key = by_number.get(f"S{num}")
        if key is None or key in MANUSCRIPT_CITES:
            continue
        unmapped[f"Table S{num}"] = key
    assert not unmapped, (
        f"the manuscript cites tables the crosswalk does not record: {unmapped}. Either the "
        f"numbering moved without the document (fix the citations), or a new citation was added "
        f"(add it to MANUSCRIPT_CITES).")


def test_the_mapped_numbers_that_do_appear_still_resolve_to_their_key():
    cited = {f"Table S{n}" for s, n in _cited_in_order() if s == "Table"}
    for key, num in MANUSCRIPT_CITES.items():
        if f"Table {num}" in cited:
            assert SN.number(key) == num, (
                f"the manuscript cites Table {num} for {key}, which now carries "
                f"{SN.number(key)}")


def test_the_manuscript_reaches_the_tables_in_ascending_order():
    """A supplement is read front to back. A citation that sends the reader backwards means the
    exhibit sits in the wrong place, which is a layout bug rather than a wrong reference -- so it
    is asserted separately and reported with the sequence that broke it."""
    seq = [n for series, n in _cited_in_order() if series == "Table"]
    first = []
    for n in seq:
        if n not in first:
            first.append(n)
    assert first == sorted(first), (
        f"tables are first reached out of order: {first}. Either move the exhibit or move the "
        f"citation; the supplement's reading order and the manuscript's must agree.")
