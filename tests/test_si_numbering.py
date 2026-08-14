"""The SI numbering is data now, so its invariants are testable -- and they were not tested.

paper/si_numbering.py exists to prevent one specific silent failure: a supplementary table number
that points at a real table which is no longer the right table. Nothing enforced its own
consistency, so every property below was verified once by hand during the 2026-08-14 reorder and
would have gone unchecked at the next one.
"""
import re

import pytest

from paper import si_numbering as SN


def test_numbers_are_contiguous_from_one():
    """A gap or a repeat means two tables share a number, or a citation points at nothing."""
    assert [n for n, _ in SN.roster()] == [f"S{i}" for i in range(1, len(SN.ORDER) + 1)]


def test_keys_are_unique():
    keys = [k for k, _ in SN.ORDER]
    assert len(set(keys)) == len(keys), f"duplicate key: {[k for k in keys if keys.count(k) > 1]}"


def test_every_table_has_a_title():
    for key, title in SN.ORDER:
        assert title.strip(), f"{key} has no title"


def test_crosswalk_covers_exactly_the_order():
    """The crosswalk is the only record of what a reviewer holding an earlier version was shown.
    A key present in one and not the other means a table silently lost its provenance."""
    assert [c[0] for c in SN.SI_CROSSWALK] == [k for k, _ in SN.ORDER]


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


def test_an_unknown_key_fails_loudly():
    """Silent is the whole hazard: a typo'd key must not resolve to some other table's number."""
    with pytest.raises(KeyError, match="not an SI table"):
        SN.number("no_such_table")


def test_label_stem_and_paths_agree_on_the_number():
    for key, _ in SN.ORDER:
        n = SN.number(key)
        assert SN.label(key) == f"Table {n}"
        assert SN.stem(key) == f"Table_{n}_{key}"
        assert SN.docx(key).name == f"{SN.stem(key)}.docx"


def test_backing_csv_names_carry_no_number():
    """Numbering the CSVs would rename all 21 data files on every reorder -- the churn this module
    exists to end -- and a backing CSV has no caption to go stale."""
    for key, _ in SN.ORDER:
        name = SN.csv(key).name
        assert not re.search(r"_S\d+_", name), f"{key}: backing CSV {name} encodes a number"
        assert name == f"SI_{key}.csv"


def test_expected_filenames_covers_both_docx_and_csv():
    """The stale-artifact detector reads this. When it covered only the DOCX, a reorder stranded
    numbered CSVs in _data/ that no table claimed and nothing reported them."""
    expected = SN.expected_filenames()
    assert len(expected) == 2 * len(SN.ORDER)
    for key, _ in SN.ORDER:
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
