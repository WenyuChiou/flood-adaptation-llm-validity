"""Supplementary table: per-path verdict agreement across all ten generation runs.

The reviewer asked whether a result shown from one generation survives the other nine. For the
distributions that is answered by the run-range table; for the decision-making pathways it is
answered here. Every run is fitted on its own and each path is classified against the fixed human
baseline with the same sign-and-existence rule used by the result tables
(floodllm.tables.equity._wg_verdict), so a path that behaves the same way in all ten runs can be
told apart from one that does not.

    PYTHONPATH=. python -m paper.build_verdict_stability_table

Writes one PiDS-formatted table (+ CSV) to paper/SM/tables/. Its SI number, caption label and
filename are not written here: they come from paper/si_numbering.py under the key
"verdict_stability", so reordering the supplement is an edit to that file alone.
"""
import csv
import warnings

from floodllm.analysis.run_stability import compute_verdict_stability_runs
from paper.build_si_tables import _render_two_level
from paper.si_numbering import csv as si_csv, docx as si_docx, label
from paper.si_numbering import label as _label

warnings.filterwarnings("ignore")

KEY = "verdict_stability"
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

# plain-language rendering of the internal verdict vocabulary
WORD = {"match": "same direction", "reversal": "opposite direction",
        "manufacture": "present only in LLM", "erasure": "absent in LLM",
        "direction-ok": "same direction (weak)", "—": "absent in both", "n/a": "not estimable"}


def _minority_note():
    """Name any path where the REPORTED run is not in the majority of the ten.

    The structural tables report one generated dataset; this one reports how many runs agreed on a
    verdict. Where those disagree, the supplement says two different things about the same path in
    two places -- one table showing a coefficient that is not significant, the other showing that
    most runs found it. Both are correct and the reader has no way to connect them, so the pairing
    is stated here rather than left to be noticed."""
    import csv as _csv
    import io as _io

    from paper.si_numbering import csv as si_csv, label as _label

    try:
        struct = {r["Path"]: r for r in _csv.DictReader(
            _io.open(si_csv("structure"), encoding="utf-8"))}
        verd = {r["Path"]: r for r in _csv.DictReader(
            _io.open(si_csv("verdict_stability"), encoding="utf-8"))}
    except OSError:
        return ""                                   # built out of order; nothing to cross-check yet

    out = []
    for path, v in verd.items():
        agree = v.get("Gemma 4:12B runs agreeing", "")
        if "/" not in agree:
            continue
        k, n = (int(x) for x in agree.split("/"))
        if k == n:
            continue
        cell = struct.get(path, {}).get("gemma", "")
        reported_sig = "*" in cell
        majority_present = "present" in v.get("Gemma 4:12B comparison", "")
        if reported_sig != majority_present:
            out.append(f"{path} ({v.get('Relationship', '').strip()}): the reported run gives "
                       f"{cell.strip()}, while {agree} runs return "
                       f"\"{v.get('Gemma 4:12B comparison', '').strip()}\"")
    if not out:
        return ""
    return (f" The reported dataset is in the MINORITY on {'; '.join(out)} -- so "
            f"{_label('structure')} and this table describe the same path differently, and neither "
            f"is wrong. That is what a single run can do, and why the range is reported beside it.")


def build():
    res = {}
    for arm, lab in ARMS_SHOWN:
        print(f"  computing {lab} ...", flush=True)
        res[arm] = compute_verdict_stability_runs(arm, items_by_con=_arm_items(arm))

    rows, unstable = [], []
    base = res[ARMS_SHOWN[0][0]]
    for i in range(len(base)):
        r0 = base.iloc[i]
        row = [f"P{int(r0.path_num)}", r0.path, f"{r0.human_beta:+.3f}"]
        for arm, lab in ARMS_SHOWN:
            r = res[arm].iloc[i]
            row += [WORD.get(r.verdict, r.verdict), f"{int(r.k_dominant)}/{int(r.n_runs)}"]
            if not r.unanimous:
                unstable.append(f"P{int(r.path_num)} ({r.path}) for {lab}: {r.tally}")
        rows.append(row)

    si_csv(KEY).parent.mkdir(parents=True, exist_ok=True)
    with open(si_csv(KEY), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Path", "Relationship", "Human beta"] +
                   [f"{lab} {k}" for _, lab in ARMS_SHOWN for k in ("comparison", "runs agreeing")])
        w.writerows(rows)

    n_runs = int(base["n_runs"].iloc[0])
    caption = (f"Agreement of the pathway comparisons across all {n_runs} independent generation "
               f"runs. For each of the twelve paths the table reports how the LLM-generated result "
               f"compared with the human survey result, and in how many of the {n_runs} runs that "
               f"same comparison was obtained.")
    note = ("Each run was fitted separately on the same 936 analysis households after the common "
            "exclusion and compared with the human "
            "estimate, which is fixed. Comparisons use direction and statistical significance only, "
            "not magnitude: same direction = both significant with the same sign; opposite "
            "direction = both significant with opposite signs; present only in LLM = the human "
            "estimate is near zero and not significant while the LLM estimate is significant; "
            "absent in LLM = the human estimate is significant while the LLM estimate is not; "
            "absent in both = neither is significant.")
    if unstable:
        note += (" Not unanimous: " + "; ".join(unstable) +
                 ". Paths that do not agree across all runs are not interpreted as established.")
    note += _minority_note()
    note += (
        f" This table is not the coefficient range restated. {_label('structure')} reports each "
        f"path with its [min, max] across the same ten runs, and a range cannot produce the counts "
        f"here: significance depends on the standard error as well as the estimate, so a path whose "
        f"range never crosses zero can still be nonsignificant in some runs. FE -> SP is exactly "
        f"that -- all ten estimates are negative, and three of the ten are nonsignificant "
        f"(p = 0.329, 0.091 and 0.053). A reader with only the range would read it as a stable "
        f"negative path.")
    _render_two_level(
        rows, si_docx(KEY), label(KEY), caption, note,
        ["Path", "Relationship", "Human β"],
        [(lab, ["comparison", f"runs agreeing"]) for _, lab in ARMS_SHOWN])

    print(f"\nWROTE {si_docx(KEY)}  ({label(KEY)})")
    print(f"WROTE {si_csv(KEY)}")
    tot = sum(int(res[a].unanimous.sum()) for a, _ in ARMS_SHOWN)
    print(f"\nunanimous across all {n_runs} runs: {tot} of {len(base)*len(ARMS_SHOWN)} path-model cells")
    if unstable:
        print("NOT unanimous:")
        for u in unstable:
            print("   " + u)


if __name__ == "__main__":
    build()
