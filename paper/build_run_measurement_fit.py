"""DECOMMISSIONED 2026-08-16 -- this builder refuses to run. Kept as the record of an exhibit
that was folded into another.

WHAT IT WAS. A standalone supplementary table reporting reliability and model fit across all ten runs.

WHY IT IS RETIRED. It reported statistics that already have their own exhibit, with the across-run
range attached -- so the supplement carried each of those numbers twice and a reader had to match
"alpha = 0.874" in one table against "[0.852, 0.877]" in another. Those ranges were folded into
the reliability table and the model-fit table, which now carry their own [min, max] inline. One number, one place.

The verdict-stability table was NOT folded in and survives: it reports how many of the ten runs
agree on a path's sign-and-existence verdict, which is a count of categorical agreements and cannot
be written as a range on a coefficient.

The original docstring follows.
Supplementary tables: reliability and model fit across ALL ten generation runs.

Answers the reviewer question "did you check CFA/SEM for all ten?" -- previously the reliability
and fit tables reported run 1 only. Each run is refitted independently and the table reports the
median across runs with the [min, max] range, so a result that holds in every run can be told
apart from one that happens to hold in the run that was shown.

    PYTHONPATH=. python -m paper.build_run_measurement_fit

Writes two PiDS-formatted tables (+ CSVs) to paper/SM/tables/. Their SI numbers, caption labels and
filenames are not written here: they come from paper/si_numbering.py under the keys
"reliability_runs" and "modelfit_runs", so reordering the supplement is an edit to that file alone.
SI_CROSSWALK there records where each of these two stood under the earlier numbering schemes.
"""
import csv
import warnings

import numpy as np

from floodllm.analysis.run_stability import compute_measurement_fit_runs
from floodllm.analysis.stats_providers import CONS
from paper.build_si_tables import _render_two_level
from paper.si_numbering import csv as si_csv, docx as si_docx, label

warnings.filterwarnings("ignore")

KEY_RELIABILITY = "reliability_runs"
KEY_MODELFIT = "modelfit_runs"
# The arm these report MUST be the arm the single-run tables report. It was "nothink" -- the
# 24-item arm -- while the measurement, fit, distribution and structural tables moved to
# gemma_survey, so the column labelled "Gemma 4:12B" here described a different elicitation from
# the one labelled "gemma" there. The failure was visible in the supplement: Table S9 puts gemma's
# social-capital alpha at 0.874 while the bracket here claimed [0.784, 0.834]. A stability range
# that does not contain the value it is the stability of is worse than no range.
# LEGACY REPORTING SWITCH: sonnet46_nothink is the earlier 24-item arm.
# Move this to sonnet_survey only after the new arm passes the run-completeness gate.
ARMS_SHOWN = [("gemma_survey", "Gemma 4:12B"), ("sonnet46_nothink", "Sonnet 4.6")]

def _arm_items(arm):
    """The arm's OWN retained set for a full-instrument arm, else None (the human set).

    Mirrors paper.build_si_tables._arm_items so the across-run tables are computed under exactly
    the measurement model the single-run tables report."""
    from floodllm.paths import ARMS as _ARMS
    if not _ARMS.get(arm, {}).get("full_instrument"):
        return None
    from floodllm.analysis.retention import retained_items
    return retained_items(arm)

NAMES = {"SC": "social capital (SC)", "PA": "place attachment (PA)",
         "TP": "threat perception (TP)", "CP": "coping perception (CP)",
         "SP": "stakeholder perception (SP)"}


def _rng(med, lo, hi, nd=3):
    if any(x != x for x in (med, lo, hi)):
        return "n.c."
    m, a, b = round(med, nd), round(lo, nd), round(hi, nd)
    return f"{m:.{nd}f}" if a == b == m else f"{m:.{nd}f} [{a:.{nd}f}, {b:.{nd}f}]"



def _refuse():
    raise RuntimeError(
        "Refusing to run paper/build_run_measurement_fit.py: DECOMMISSIONED 2026-08-16. Its content was folded into "
        "the reliability table and the model-fit table. Running it would write a table that duplicates numbers already reported, "
        "under a number paper/si_numbering.py no longer assigns.")



def build():
    _refuse()
    res = {}
    for arm, lab in ARMS_SHOWN:
        print(f"  computing {lab} across runs ...", flush=True)
        res[arm] = compute_measurement_fit_runs(arm, items_by_con=_arm_items(arm))

    # ---------- reliability ----------
    rows = []
    for c in CONS:
        row = [NAMES[c]]
        for arm, _ in ARMS_SHOWN:
            m = res[arm][0].set_index("construct").loc[c]
            row += [_rng(m.alpha, m.alpha_min, m.alpha_max),
                    _rng(m.cr, m.cr_min, m.cr_max),
                    _rng(m.ave, m.ave_min, m.ave_max)]
        rows.append(row)
    n_runs = int(res[ARMS_SHOWN[0][0]][0]["n_runs"].iloc[0])
    si_csv(KEY_RELIABILITY).parent.mkdir(parents=True, exist_ok=True)
    with open(si_csv(KEY_RELIABILITY), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["variable"] + [f"{lab} {k}" for _, lab in ARMS_SHOWN for k in ("alpha", "CR", "AVE")])
        w.writerows(rows)
    _render_two_level(
        rows, si_docx(KEY_RELIABILITY), label(KEY_RELIABILITY),
        f"Reliability and convergent validity of the LLM-generated responses across all "
        f"{n_runs} independent generation runs. Each cell reports the median across runs and, in "
        f"brackets, the smallest and largest value obtained in any single run.",
        "alpha = Cronbach's alpha; CR = composite reliability; AVE = average variance extracted. "
        "Conventional thresholds are alpha and CR at or above 0.60 and AVE at or above 0.50. Every "
        "run was estimated separately on its own 937 households; runs were not combined before "
        "estimation. A bracket is shown only where the smallest and largest run differ at the "
        "reported precision.",
        ["Variable"], [(lab, ["α", "CR", "AVE"]) for _, lab in ARMS_SHOWN])

    # ---------- model fit ----------
    frows, notes = [], []
    for arm, lab in ARMS_SHOWN:
        fit = res[arm][1]
        for r in fit.itertuples():
            frows.append([lab, r.model, r.group,
                          _rng(r.chi2df, r.chi2df_min, r.chi2df_max, 2),
                          _rng(r.CFI, r.CFI_min, r.CFI_max, 2),
                          _rng(r.TLI, r.TLI_min, r.TLI_max, 2),
                          _rng(r.RMSEA, r.RMSEA_min, r.RMSEA_max, 2)])
            if r.n_failed:
                notes.append(f"{lab} {r.model} {r.group}: {r.n_failed} of {r.n_runs} runs did not converge")
    with open(si_csv(KEY_MODELFIT), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["LLM", "Model", "Group", "chi2/df", "CFI", "TLI", "RMSEA"])
        w.writerows(frows)
    conv = (" " + "; ".join(notes) + ". Estimates for those rows are the median across the runs that "
            "did converge, and the marginalized group is small (n = 148), so its fit indices should "
            "be read as indicative rather than as a stable estimate.") if notes else ""
    _render_two_level(
        frows, si_docx(KEY_MODELFIT), label(KEY_MODELFIT),
        f"Measurement (CFA) and structural (SEM) model fit for the LLM-generated responses across "
        f"all {n_runs} independent generation runs, overall and by group. Each cell reports the "
        f"median across runs and, in brackets, the smallest and largest value obtained in any "
        f"single run.",
        "MG = marginalized group; NMG = non-marginalized group. Each run was fitted separately on "
        "its own 937 households; runs were not combined before fitting." + conv,
        ["LLM", "Model", "Group"], [("Model fit", ["χ²/df", "CFI", "TLI", "RMSEA"])])

    print(f"\nWROTE {si_docx(KEY_RELIABILITY)}  ({label(KEY_RELIABILITY)})")
    print(f"WROTE {si_docx(KEY_MODELFIT)}  ({label(KEY_MODELFIT)})")
    if notes:
        print("\nCONVERGENCE WARNINGS (carried into the table footnote):")
        for n in notes:
            print("   " + n)


if __name__ == "__main__":
    build()
