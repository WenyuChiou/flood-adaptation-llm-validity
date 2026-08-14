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


def test_the_submitted_numbering_is_preserved_for_s1_to_s14():
    """The manuscript cites these numbers, so they are not free to move.

    paper/main/text/Anonymized_Main_Manuscript_v2.docx cites Table S12, S13 and S14 for the
    distributions, the pooled paths and the by-group paths. A citation that shifts does NOT break
    loudly -- it lands on the next table along and reads perfectly plausibly. Anything new must
    therefore go AFTER S14; an earlier pass put retention at S9 and silently invalidated all three.

    If a table genuinely has to move, update the manuscript in the same change and edit this map."""
    submitted = {
        "item_coding_scheme": "S1", "sample_characteristics": "S2", "poverty_thresholds": "S3",
        "marginalization_indicators": "S4", "config": "S5", "measurement_human": "S6",
        "htmt_human": "S7", "modelfit_human": "S8", "measurement_LLM": "S9", "htmt_LLM": "S10",
        "modelfit_LLM": "S11", "distribution_LLM": "S12", "structure": "S13",
        "structure_bygroup": "S14",
    }
    wrong = {k: (v, SN.number(k)) for k, v in submitted.items() if SN.number(k) != v}
    assert not wrong, (
        "these tables moved off the number the submitted supplement and the manuscript use "
        f"(key: submitted -> now): {wrong}")


def test_new_tables_come_after_the_submitted_set():
    """The other half of the same guard: a NEW table (blank in the crosswalk's submitted column)
    must not be numbered inside S1-S14, because that is only possible by displacing something."""
    for key, submitted, _ in SN.SI_CROSSWALK:
        if submitted:
            continue
        n = int(SN.number(key)[1:])
        assert n > 14, (
            f"{key} is new in this revision but sits at S{n}, inside the submitted S1-S14 range -- "
            f"it can only have got there by pushing a cited table along")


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
