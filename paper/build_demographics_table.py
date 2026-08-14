"""Build the sample-characteristics (demographic / background) SI table from the LATEST survey.

Supersedes the prior SEM manuscript's SM demographics table (captioned Table S10 in
the prior SEM manuscript's SM, removed 2026-08-14), which used NMG = 788 (stale). The current dataset
has n = 937 households -> MG = 148, NMG = 789 (the canonical split load_survey() carries in its
"_group" column). Every count/percent here is recomputed from floodllm's own label maps
(config.py), NOT copied from the old table, so the group Ns and every cell are current.

    PYTHONPATH=. python -m paper.build_demographics_table

Writes CSV -> paper/SM/tables/_data/  and DOCX -> paper/SM/tables/  (Elsevier 3-line, two-level
MG/NMG header). The SI number and both output filenames come from paper/si_numbering.py under the
key "sample_characteristics"; the number is never written down here, so reordering the supplement
is an edit to that module's ORDER alone.

This recomputed table is the CANONICAL sample-characteristics table. The erratum variant that
rebuilt the SUBMITTED table's own rows in place (paper/build_s2_replacement.py) was retired on
2026-08-14.

Percent base = the group total (148 / 789), matching the old table's convention; where a variable
has full coverage the category percents sum to ~100. Dependents (Q13_*) is a multiple-response
block -> each row is the share of the group with that dependent, so those do NOT sum to 100.
"""
import warnings

import pandas as pd

from floodllm import config as C
from floodllm.personas import load_survey
from paper.build_si_tables import _render_two_level
from paper.si_numbering import csv as csv_path, docx as docx_path, label

warnings.filterwarnings("ignore")

KEY = "sample_characteristics"
LABEL = label(KEY)                # the caption label; its number is this key's position in ORDER
YN = {1: "Yes", 2: "No"}
CONSTR = {**C.CONSTRUCTION_YEAR_LABELS, 7: "not sure"}
# Display-only relabel of two survey catch-all options ("home" / "resident") to "Other"; config's
# maps (which drive the persona prompts) are left untouched -- this override is local to the table.
DWELLING = {**C.DWELLING_LABELS, 5: "Other"}
TENURE = {**C.TENURE_LABELS, 4: "Other"}

# (display name, column, value->label map).  Order: person-level demographics, then household/housing.
SINGLE_VARS = [
    ("Age", "Q36", C.AGE_LABELS),
    ("Race / ethnicity", "Q38", C.RACE_LABELS),
    ("Education", "Q37", C.EDUCATION_LABELS),
    ("Employment status", "Q39", C.EMPLOYMENT_LABELS),
    ("Annual household income", "Q43", C.INCOME_LABELS),
    ("Housing cost exceeds 30% of income", "Q41", YN),
    ("English proficiency", "Q40", C.ENGLISH_LABELS),
    ("Physical disability in household", "Q9", YN),
    ("Vehicle ownership", "Q8", YN),
    ("Dwelling type", "Q4", DWELLING),
    ("Homeownership (tenure)", "Q5", TENURE),
    ("Year of construction", "Q6", CONSTR),
    ("Length of residency", "Q11", C.YEARS_RESIDENCE_LABELS),
    ("Generations at this address", "Q12", C.GENERATIONS_LABELS),
]
# Dependents: three yes/no columns -> a single multiple-response block (share answering "Yes").
DEP_VARS = [("Q13_1", "A child under 6"), ("Q13_2", "A school-age child (6 to 18)"),
            ("Q13_3", "An adult over 65")]


def _pct(n, base):
    return f"{100.0 * n / base:.1f}"


def build():
    raw = load_survey().reset_index(drop=True)
    # load_survey() already carries the canonical MG/NMG split in "_group" (personas.py); use it
    # directly -- no positional join against a second, possibly row-filtered frame.
    mg_mask = raw["_group"] == "MG"
    nm_mask = raw["_group"] == "NMG"
    N_MG = int(mg_mask.sum())
    N_NM = int(nm_mask.sum())
    assert (N_MG, N_NM) == (148, 789), f"group Ns changed: MG={N_MG}, NMG={N_NM}"

    rows = []          # each: [variable-or-blank, category, mg_n, mg_%, nmg_n, nmg_%]
    covers = []        # (var, mg_cov, nm_cov) for the reconciliation printout

    def add_var(name, col, labels, top_code=None):
        q = pd.to_numeric(raw[col], errors="coerce")
        cmg = cnm = 0
        first = True
        items = list(labels.items())
        for v, lab in items:
            if top_code is not None and v == top_code[0]:
                sel = q >= top_code[0]           # collapse the top category
            else:
                sel = q == v
            mg = int((mg_mask & sel).sum())
            nm = int((nm_mask & sel).sum())
            cmg += mg; cnm += nm
            rows.append([name if first else "", lab, mg, _pct(mg, N_MG), nm, _pct(nm, N_NM)])
            first = False
        covers.append((name, cmg, cnm))

    for name, col, labels in SINGLE_VARS:
        add_var(name, col, labels)

    # household size (Q10): 1..7 then "8 or more" (top-code 8 collapses 8 and 9)
    q10_lab = {1: "1", 2: "2", 3: "3", 4: "4", 5: "5", 6: "6", 7: "7", 8: "8 or more"}
    add_var("Household size", "Q10", q10_lab, top_code=(8,))

    # dependents (Q13_*): multiple-response, share answering "Yes" (does NOT sum to 100)
    first = True
    for col, lab in DEP_VARS:
        q = pd.to_numeric(raw[col], errors="coerce")
        mg = int((mg_mask & (q == C.YESNO_YES)).sum())
        nm = int((nm_mask & (q == C.YESNO_YES)).sum())
        rows.append(["Dependents in household" if first else "", lab,
                     mg, _pct(mg, N_MG), nm, _pct(nm, N_NM)])
        first = False

    # ---- reconciliation: every single-response variable must cover the FULL group ----
    # A short count means a NaN/unmapped survey code silently dropped a household from that
    # variable -> the SI table would ship a quiet undercount. Fail loud instead (the raw survey
    # has full coverage today; this guards a refreshed export from silently breaking the table).
    print(f"MG total = {N_MG}   NMG total = {N_NM}\n")
    short = []
    for name, cmg, cnm in covers:
        ok = (cmg == N_MG and cnm == N_NM)
        if not ok:
            short.append(f"{name} (MG {cmg}/{N_MG}, NMG {cnm}/{N_NM})")
        print(f"  {name:<38} covered MG {cmg}/{N_MG}  NMG {cnm}/{N_NM}{'' if ok else '   <-- SHORT'}")
    if short:
        raise ValueError("single-response coverage < group total (NaN/unmapped codes present): "
                         + "; ".join(short))

    # ---- CSV --------------------------------------------------------------------
    csv_out = csv_path(KEY)
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows, columns=["variable", "category", "mg_n", "mg_pct", "nmg_n", "nmg_pct"])
    df.to_csv(csv_out, index=False)

    # ---- DOCX (Elsevier 3-line, two-level MG/NMG header) ------------------------
    caption = ("Sample characteristics of the surveyed households, by marginalization status. "
               "Cells give the number of households and the within-group percentage.")
    footnote = (f"MG = marginalized households (n = {N_MG}); NMG = non-marginalized households "
                f"(n = {N_NM}); total N = {N_MG + N_NM}. Percentages are of the group total and, "
                "for single-response items, may not sum to 100 because of rounding. Dependents in "
                "household is a multiple-response item (a household may report more than one), so "
                "its rows are the share of the group reporting each dependent and do not sum to 100.")
    top_groups = [(f"Marginalized (n = {N_MG})", ["n", "%"]),
                  (f"Non-marginalized (n = {N_NM})", ["n", "%"])]
    docx_out = docx_path(KEY)
    _render_two_level(rows, docx_out, LABEL, caption, footnote,
                      ["Characteristic", "Category"], top_groups)
    print(f"\nWROTE {docx_out}  ({len(rows)} data rows)")
    print(f"WROTE {csv_out}")


if __name__ == "__main__":
    build()
