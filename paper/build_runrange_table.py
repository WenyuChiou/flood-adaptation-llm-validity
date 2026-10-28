"""DECOMMISSIONED 2026-08-16 -- this builder refuses to run. Kept as the record of an exhibit
that was folded into another.

WHAT IT WAS. A standalone supplementary table reporting run-to-run stability of the distributional summaries.

WHY IT IS RETIRED. It reported statistics that already have their own exhibit, with the across-run
range attached -- so the supplement carried each of those numbers twice and a reader had to match
"alpha = 0.874" in one table against "[0.852, 0.877]" in another. Those ranges were folded into
the response-distribution table, which now carries median, SD and SD ratio each with its [min, max] inline. One number, one place.

The verdict-stability table was NOT folded in and survives: it reports how many of the ten runs
agree on a path's sign-and-existence verdict, which is a count of categorical agreements and cannot
be written as a range on a coefficient.

The original docstring follows.
Run-to-run stability of the distributional summaries (new supplementary table).

The submitted Limitations cite the supplement's distributional summary as evidence that "the
ten-run comparison showed stable distributional summaries", but that summary reports a single
median/SD pair per variable and carries no run information at all, so that claim currently has no
supporting exhibit. This table supplies it: for every variable, the value obtained in each of the
ten independent generation runs, reduced to the median across runs and the [minimum, maximum]
across runs.

It is also the direct answer to the reviewer question "why run ten times but only show one result?".
The distributional figures (Fig. 7, 9 and 11) must come from a single run -- collapsing runs per
household would shrink the household-to-household variation that the analysis is testing -- and
this table demonstrates that the single-run choice is not a selection: the medians are identical
in every run and the human-to-LLM SD ratio moves only in the second decimal.

    PYTHONPATH=. python -m paper.build_runrange_table

Writes one PiDS-formatted table (+ CSV) to paper/SM/tables/. Its SI number, caption label and
filename are not written here: they come from paper/si_numbering.py under the key "run_range", so
reordering the supplement is an edit to that file alone. Where this table stood under the earlier
numbering schemes -- including the one the previous submission's supplement used -- is recorded in
SI_CROSSWALK there.
"""
import csv
import warnings

import numpy as np

from floodllm.analysis.stats_providers import CONS, compute_levels_spread_runs
from paper.build_si_tables import _render_two_level
from paper.si_numbering import csv as si_csv, docx as si_docx, label

warnings.filterwarnings("ignore")

KEY = "run_range"
# The arm these report MUST be the arm the single-run tables report. It was "nothink" -- the
# 24-item arm -- while the measurement, fit, distribution and structural tables moved to
# gemma_full37, so the column labelled "Gemma 4:12B" here described a different elicitation from
# the one labelled "gemma" there. The failure was visible in the supplement: Table S9 puts gemma's
# social-capital alpha at 0.874 while the bracket here claimed [0.784, 0.834]. A stability range
# that does not contain the value it is the stability of is worse than no range.
# LEGACY REPORTING SWITCH: sonnet46_nothink is the earlier 24-item arm.
# Move this to sonnet_full37 only after the new arm passes the run-completeness gate.
ARMS_SHOWN = [("gemma_full37", "Gemma 4:12B"), ("sonnet46_nothink", "Sonnet 4.6")]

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


def _fmt(med, lo, hi, nd=2):
    """median [min, max]; collapse to a bare value when the run range is empty at this precision."""
    m, a, b = round(med, nd), round(lo, nd), round(hi, nd)
    return f"{m:.{nd}f}" if a == b == m else f"{m:.{nd}f} [{a:.{nd}f}, {b:.{nd}f}]"



def _refuse():
    raise RuntimeError(
        "Refusing to run paper/build_runrange_table.py: DECOMMISSIONED 2026-08-16. Its content was folded into "
        "the response-distribution table. Running it would write a table that duplicates numbers already reported, "
        "under a number paper/si_numbering.py no longer assigns.")



def build():
    _refuse()
    data = {}
    for arm, _ in ARMS_SHOWN:
        df = compute_levels_spread_runs(arm, ai_items=_arm_items(arm))
        data[arm] = {r.construct: r for r in df.itertuples(index=False)}
        n_runs = int(df["n_runs"].iloc[0])
        assert n_runs == 10, f"{arm}: expected 10 runs, got {n_runs}"

    rows = []
    for c in CONS:
        row = [NAMES[c]]
        for arm, _ in ARMS_SHOWN:
            r = data[arm][c]
            row += [_fmt(r.ai_median, r.ai_median_min, r.ai_median_max),
                    _fmt(r.ai_sd, r.ai_sd_min, r.ai_sd_max),
                    _fmt(r.sd_ratio, r.sd_ratio_min, r.sd_ratio_max)]
        rows.append(row)

    si_docx(KEY).parent.mkdir(parents=True, exist_ok=True)
    si_csv(KEY).parent.mkdir(parents=True, exist_ok=True)
    with open(si_csv(KEY), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["variable"] + [f"{lab} {k}" for _, lab in ARMS_SHOWN
                                   for k in ("median", "SD", "SD ratio")])
        w.writerows(rows)

    caption = ("Run-to-run stability of the response distributions across the ten independent "
               "generation runs. Each cell reports the median across runs and, in brackets, the "
               "smallest and largest value obtained in any single run.")
    footnote = ("Ten independent runs per model generated all 937 fielded household profiles; "
                "the common analysis exclusion was then applied, leaving 936 households per run. "
                "The SD ratio is the LLM-generated standard deviation divided by the standard "
                "deviation of the human survey responses for the same variable; values below 1 "
                "indicate narrower household-to-household variation than the survey. A bracket is "
                "shown only where the smallest and largest run differ at the reported precision. "
                "Distributional results elsewhere in this study are taken from a single run because "
                "combining runs household by household would reduce the household-to-household "
                "variation under examination; this table shows that the choice of run does not "
                "affect the values.")
    top = [(lab, ["median", "SD", "SD ratio"]) for _, lab in ARMS_SHOWN]
    _render_two_level(rows, si_docx(KEY), label(KEY), caption, footnote, ["Variable"], top)

    print(f"WROTE {si_docx(KEY)}  ({label(KEY)})")
    print(f"WROTE {si_csv(KEY)}\n")
    hdr = f"{'variable':<26}" + "".join(f"{lab+' median':>22}{lab+' SD':>24}{lab+' SDratio':>26}"
                                        for _, lab in ARMS_SHOWN)
    print(hdr[:150])
    for r in rows:
        print(f"{r[0]:<26}" + "".join(f"{x:>22}" for x in r[1:]))


if __name__ == "__main__":
    build()
