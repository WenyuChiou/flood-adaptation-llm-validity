"""DECOMMISSIONED 2026-08-14 -- this builder refuses to run. Kept as the record of a dead erratum.

WHAT IT WAS. A drop-in re-render of the PREVIOUS submission's supplementary sample-characteristics
table. That table reported every variable against NMG = 788, a count carried over stale from the
prior SEM manuscript; the current dataset is n = 937 -> MG = 148 / NMG = 789. This script rebuilt
it with the corrected counts while KEEPING the submitted table's own variable names, category
labels and row order, so an editor could swap one table for the other without relabelling. It also
corrected a caption shift in that table's "Generation of Family" block, where the right counts sat
against labels displaced by one row. Row alignment was verified on the invariant that MG is
unchanged between the two versions (148 either way).

WHY IT IS RETIRED. The supplement was renumbered and rebuilt on 2026-08-14 for a different venue,
so there is no submitted table left to patch: the sample characteristics are recomputed from the
live survey instead of aligned against the old export. Two builders emitting a sample-
characteristics DOCX into paper/SM/tables/ would put two files there that claim the same content
under different numbers, one of them still carrying the previous submission's caption -- which is
exactly the silent failure the single numbering source exists to prevent.

REPLACED BY paper/build_demographics_table.py, the single canonical sample-characteristics table
(key "sample_characteristics" in paper/si_numbering.py, which owns its number and filename).

NUMBERING. Every "Table S..." string below belongs to the PREVIOUS SUBMISSION's supplement, which
ran S1-S14. That is a different universe from the current supplement defined in
paper/si_numbering.py: these are historical references, NOT current SI numbers. Do not read them as
pointing at today's tables and do not migrate them to si_numbering keys.

STALE ARTIFACTS. The files this builder used to write (Table_S2_REPLACEMENT_sample_characteristics
.docx and its two _data CSVs) are not part of the current SI set; si_numbering.expected_filenames()
lists what does belong there.
"""
import csv
import warnings

import pandas as pd

from floodllm import config as C
from floodllm.personas import load_survey
from floodllm.paths import ROOT
from paper.build_si_tables import _render_two_level
from paper.si_numbering import label

warnings.filterwarnings("ignore")


def _refuse():
    """Fail loudly instead of writing a second sample-characteristics table into the SI set."""
    raise RuntimeError(
        "Refusing to run paper/build_s2_replacement.py: DECOMMISSIONED 2026-08-14. It re-rendered "
        "the PREVIOUS submission's sample-characteristics table as an erratum, and that supplement "
        "(S1-S14) has been superseded. The canonical sample-characteristics table for this "
        f"manuscript is {label('sample_characteristics')}, built by "
        "`PYTHONPATH=. python -m paper.build_demographics_table`. Running this script would add a "
        "second, differently numbered sample-characteristics table to paper/SM/tables/. The code "
        "below is kept only as the record of the erratum; recover it from git history if the "
        "previous submission ever has to be patched again."
    )

OUTT = ROOT / "paper" / "SM" / "tables"
SUBMITTED = ROOT / "paper" / "SM" / "_submitted" / "S2_submitted.tsv"

YN = {1: "Yes", 2: "No"}
CONSTR = {**C.CONSTRUCTION_YEAR_LABELS, 7: "not sure"}
DWELLING = {**C.DWELLING_LABELS, 5: "Other"}
TENURE = {**C.TENURE_LABELS, 4: "Other"}

# submitted variable name -> (survey column, value->label map). Order follows the SUBMITTED table.
VARS = [
    ("Ages",                                  "Q36", C.AGE_LABELS),
    ("Education level",                       "Q37", C.EDUCATION_LABELS),
    ("Race/Ethnicity",                        "Q38", C.RACE_LABELS),
    ("Employment status",                     "Q39", C.EMPLOYMENT_LABELS),
    ("Language proficiency",                  "Q40", C.ENGLISH_LABELS),
    ("Housing cost > 30% of income",          "Q41", YN),
    ("Annual income",                         "Q43", C.INCOME_LABELS),
    ("Household type",                        "Q4",  DWELLING),
    ("Homeownership",                         "Q5",  TENURE),
    ("Houses constructed year",               "Q6",  CONSTR),
    ("Vehicle ownership",                     "Q8",  YN),
    ("Physical disability",                   "Q9",  YN),
    ("Number of family members",              "Q10", {i: str(i) for i in range(1, 10)}),
]
# The submitted table omits categories that nobody selected (e.g. the two lowest language-proficiency
# options are 0/0 and are simply absent). Mirror that so the two tables align row for row.
DROP_EMPTY = True

# LABEL ERROR IN THE SUBMITTED TABLE. Its "Generation of Family" block carries the right counts
# against the WRONG labels -- every row is shifted by one, so the 106/624 cell (the largest group)
# is captioned "More than 3" when those households in fact moved to the address in the current
# generation, i.e. the opposite meaning. Counts here are re-emitted against the correct labels,
# keeping the submitted table's short wording. Verified against config.GENERATIONS_LABELS.
RELABEL = {
    "Generation of Family": {
        "moved to this address in the current generation": "Moved here in this generation",
        "lived at this address for one generation": "1",
        "lived at this address for two generations": "2",
        "lived at this address for three generations": "3",
        "lived at this address for more than three generations": "More than 3",
    },
}
# multiple-response block (does not sum to the group total)
DEPS = ("Household members within a certain range",
        [("Q13_1", "Children under 6"), ("Q13_2", "School-age children (6 to 18)"), ("Q13_3", "Adults over 65")])
TAIL = [
    ("Length of Residency",   "Q11", C.YEARS_RESIDENCE_LABELS),
    ("Generation of Family",  "Q12", C.GENERATIONS_LABELS),
]


def _counts(raw, mg_mask, nm_mask, col, labels, top_code=None):
    q = pd.to_numeric(raw[col], errors="coerce")
    out = []
    for v in labels:
        sel = (q >= v) if (top_code is not None and v == top_code) else (q == v)
        out.append((int((mg_mask & sel).sum()), int((nm_mask & sel).sum())))
    return out


def build():
    _refuse()   # DECOMMISSIONED -- everything below is dead code kept for the record
    raw = load_survey().reset_index(drop=True)
    mg = raw["_group"] == "MG"
    nm = raw["_group"] == "NMG"
    N_MG, N_NM = int(mg.sum()), int(nm.sum())
    assert (N_MG, N_NM) == (148, 789), f"group Ns changed: MG={N_MG}, NMG={N_NM}"

    recomputed = []   # (variable, category, mg_n, nmg_n)
    for name, col, labels in VARS:
        for (v, lab), (m, n) in zip(labels.items(), _counts(raw, mg, nm, col, labels)):
            if DROP_EMPTY and m == 0 and n == 0:
                continue
            recomputed.append((name, lab, m, n))
    dep_name, dep_cols = DEPS
    for col, lab in dep_cols:
        q = pd.to_numeric(raw[col], errors="coerce")
        recomputed.append((dep_name, lab,
                           int((mg & (q == C.YESNO_YES)).sum()), int((nm & (q == C.YESNO_YES)).sum())))
    for name, col, labels in TAIL:
        for (v, lab), (m, n) in zip(labels.items(), _counts(raw, mg, nm, col, labels)):
            if DROP_EMPTY and m == 0 and n == 0:
                continue
            recomputed.append((name, lab, m, n))

    # ---- align against the submitted table and VERIFY via the unchanged MG counts -------------
    if not SUBMITTED.exists():
        raise FileNotFoundError(
            f"{SUBMITTED} not found. Export the submitted Table S2 to that path first "
            "(variable<TAB>category<TAB>MG n<TAB>NMG n<TAB>MG %<TAB>NMG %, one row per line, header included)."
        )
    # Strict UTF-8 on purpose. An earlier version read this file with errors="replace"; the export
    # had been written through a Big5 console and the apostrophes in "A bachelor's degree" /
    # "A master's degree" were silently turned into U+FFFD and shipped into the rendered table.
    # Failing loudly on a mis-encoded export is the whole point.
    sub = [r for r in csv.reader(open(SUBMITTED, encoding="utf-8"), delimiter="\t")][1:]
    sub = [r for r in sub if len(r) >= 4 and r[2].strip().isdigit()]
    if len(sub) != len(recomputed):
        raise ValueError(f"row count mismatch: submitted {len(sub)} vs recomputed {len(recomputed)}; "
                         "the variable/category mapping in VARS/DEPS/TAIL is out of step with the table.")

    # The submitted table orders categories alphabetically inside each variable, which is NOT the
    # coding order used above. Align per variable on the INVARIANT (MG is unchanged between the two
    # versions), breaking ties on label similarity. Every submitted row must find exactly one
    # recomputed row with the identical MG count, or we refuse to emit.
    import difflib
    from collections import defaultdict
    by_var = defaultdict(list)
    for idx, (v, lab, m, n) in enumerate(recomputed):
        by_var[v].append([lab, m, n, False])          # [label, mg, nmg, used]

    aligned, ties = [], []   # per submitted row -> (mg, nmg) from the recompute
    for r in sub:
        svar, scat, smg = r[0], r[1], int(r[2])
        pool = [c for c in by_var.get(svar, []) if not c[3] and c[1] == smg]
        if not pool:
            raise ValueError(f"no recomputed row for '{svar}' / '{scat}' with MG={smg} "
                             f"(available MG values: {[c[1] for c in by_var.get(svar, []) if not c[3]]})")
        if len(pool) > 1:
            # Several categories in this variable share the same MG count, so the invariant alone
            # cannot decide; fall back to label similarity and SAY SO -- a silently mis-resolved
            # tie would produce a plausible-looking table with two rows swapped.
            best = max(pool, key=lambda c: difflib.SequenceMatcher(
                None, scat.lower(), c[0].lower()).ratio())
            ties.append(f"{svar} / '{scat}' (MG={smg}): chose '{best[0]}' from "
                        f"{[c[0] for c in pool]}")
        else:
            best = pool[0]
        best[3] = True
        aligned.append((best[1], best[2]))
    leftover = [(v, c[0]) for v, cs in by_var.items() for c in cs if not c[3]]
    if leftover:
        raise ValueError(f"recomputed rows never matched: {leftover}")
    print(f"row alignment verified on the MG invariant: all {len(sub)} rows matched")
    if ties:
        print(f"  {len(ties)} row(s) shared an MG count and were resolved by label similarity "
              "(check these if the source table ever changes):")
        for t in ties:
            print(f"    {t}")
    print()

    # ---- emit, keeping the SUBMITTED labels ---------------------------------------------------
    rows, changes, relabelled = [], [], []
    used_relabel = {v: [] for v in RELABEL}
    for i, r in enumerate(sub):
        svar, scat, snm = r[0], r[1], int(r[3])
        old_pct = r[5] if len(r) > 5 else ""
        mgn, nmn = aligned[i]
        cat = scat
        if svar in RELABEL:
            # emit the CORRECT caption for the counts this row actually carries
            my_label = next(lab for (v, lab, m, n) in recomputed
                            if v == svar and m == mgn and n == nmn)
            cat = RELABEL[svar].get(my_label, my_label)
            if cat != scat:
                relabelled.append([svar, scat, cat, mgn, nmn])
            used_relabel[svar].append(cat)
        pmg, pnm = f"{100*mgn/N_MG:.0f}%", f"{100*nmn/N_NM:.0f}%"
        rows.append([svar, cat, str(mgn), str(nmn), pmg, pnm])
        if snm != nmn or old_pct.strip() != pnm:
            changes.append([svar, cat, snm, nmn, old_pct, pnm])
    if relabelled:
        print(f"LABEL CORRECTIONS ({len(relabelled)} rows -- submitted caption was wrong for these counts):")
        for v, old, new, m, n in relabelled:
            print(f"   {v}: '{old}' -> '{new}'   (MG {m} / NMG {n})")
        print()
    # Relabelled blocks kept the submitted row ORDER, which was alphabetical against the OLD
    # captions; once the captions are corrected that order no longer reads sensibly (it ended
    # "3, More than 3, Moved here in this generation"). Re-sort those blocks into the order the
    # corrected captions imply, i.e. the order of the RELABEL mapping.
    for var, mapping in RELABEL.items():
        order = list(mapping.values())
        idx = [i for i, r in enumerate(rows) if r[0] == var]
        block = sorted((rows[i] for i in idx),
                       key=lambda r: order.index(r[1]) if r[1] in order else len(order))
        for i, r in zip(idx, block):
            rows[i] = r

    # blank the repeated variable name so the table reads like the submitted one
    seen = set()
    for r in rows:
        if r[0] in seen:
            r[0] = ""
        else:
            seen.add(r[0])

    OUTT.mkdir(parents=True, exist_ok=True)
    # full corrected table, so the combined new-exhibits document can render it without re-deriving
    with open(OUTT / "_data" / "Table_S2_REPLACEMENT_full.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Variables", "Groups", "MG (number)", "NMG (number)", "MG (%)", "NMG (%)"])
        w.writerows(rows)
    with open(OUTT / "_data" / "Table_S2_REPLACEMENT_changes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["variable", "category", "NMG_submitted", "NMG_corrected", "pct_submitted", "pct_corrected"])
        w.writerows(changes)

    caption = ("Sociodemographic attributes, household conditions, and housing status of "
               "marginalized group (MG) and non-marginalized group (NMG) participants.")
    footnote = (f"MG n = {N_MG}; NMG n = {N_NM}; total n = {N_MG + N_NM}. Percentages are of the "
                "group total and may not sum to 100 because of rounding. Household members within a "
                "certain range is a multiple-response item, so its rows report the share of the group "
                "reporting each category and do not sum to 100.")
    name = _render_two_level(rows, OUTT / "Table_S2_REPLACEMENT_sample_characteristics.docx",
                             "Table S2", caption, footnote,
                             ["Variables", "Groups"],
                             [("MG", ["number", "%"]), ("NMG", ["number", "%"])])
    # the submitted column order is number/number/%/% -- rebuild rows in that order instead
    rows2 = [[r[0], r[1], r[2], r[3], r[4], r[5]] for r in rows]
    print(f"WROTE {OUTT / name}   ({len(rows)} data rows)")
    print(f"WROTE {OUTT / '_data' / 'Table_S2_REPLACEMENT_changes.csv'}   ({len(changes)} cells changed)")
    print(f"\nchanged cells: {len(changes)} of {len(rows)}")
    for c in changes[:10]:
        print(f"   {c[0] or '  ″':<32} {c[1][:30]:<32} NMG {c[2]} -> {c[3]}")


if __name__ == "__main__":
    _refuse()
