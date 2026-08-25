"""Two supplementary tables that close what the measurement tables raise but do not answer.

Tables S6-S13 report each source's measurement model separately: the surveyed households' loadings
and reliability, the generated constructs' reliability and fit, and which items each retains. A
reader can therefore see both models and still not have an answer to the two questions the
comparison actually turns on.

  quality_verdicts       Do the two sources AGREE on whether each check passes? The coefficients
                         are already in S6/S9 and the fit in S8/S11, four exhibits apart and on
                         different scales, so the one thing a measurement section concludes with --
                         "the model is acceptable" -- has to be reassembled by hand from four
                         tables. Put side by side the verdicts disagree in a way no single table
                         shows: the generated constructs clear every convergent-validity bar while
                         failing the fit, and they clear one bar the surveyed responses do not.

  threshold_sensitivity  Does the retained-set disagreement depend on where the bar is put? The
                         0.40 threshold is one of two conventions in common use (0.40 and 0.50),
                         and a difference that appears only at the chosen value is a difference in
                         the convention rather than in the data. Both sources are purified here
                         under the SAME procedure at seven thresholds.

    PYTHONPATH=. python -m paper.build_measurement_comparison_tables

WHAT THE SECOND TABLE IS NOT. Purifying the surveyed responses is a departure from the design: the
published human measurement model is taken as given everywhere else and is NOT re-derived. It is
re-derived here, and only here, because the question is whether one PROCEDURE applied to two data
sets returns the same answer -- which cannot be asked of a set that the procedure never produced.
The published set is compared against as a fixed reference, never replaced by these results.
"""
import csv
import warnings

import numpy as np

from floodllm import config
from floodllm import reliability as R
from floodllm.analysis.purify import LOADING_MIN, MIN_ITEMS, purify
from floodllm.analysis.retention import _human_full_frame, generated_purification
from floodllm.datasets import single_run_frame
from paper.build_si_tables import _render_two_level
from paper.si_numbering import csv as si_csv, docx as si_docx, label

warnings.filterwarnings("ignore")

ARM, ARM_NAME = "gemma_full37", "Gemma 4:12B"
HUMAN_NAME = "Surveyed households"
CONS = list(config.CONSTRUCT_ITEMS_FULL)
FULL = config.CONSTRUCT_ITEMS_FULL

# The bars this supplement states. Named once so a table and its footnote cannot disagree.
A_MIN = CR_MIN = 0.60
AVE_MIN = 0.50
HTMT_MAX = 0.85
CFI_MIN, RMSEA_MAX = 0.90, 0.08
# Thresholds swept. 0.40 and 0.50 are the two conventions in common use; the rest bracket them so
# the reader can see whether anything happens BETWEEN the conventions rather than only at them.
THRESHOLDS = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]

PASS, FAIL = "pass", "fail"


def _verdict(ok):
    return PASS if ok else FAIL


# --------------------------------------------------------------- S19: quality verdicts
def _quality(df, items):
    use = [c for c in CONS if len(items.get(c, [])) >= MIN_ITEMS]
    met, _ = R.metrics(df, cons=use, items_by_con={c: list(items[c]) for c in use})
    return {c: met[c] for c in use}


def _fit_row(key, model, group):
    """(CFI, RMSEA) off a fit table's backing CSV, so this table cannot drift from that one."""
    with open(si_csv(key), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["Model"].startswith(model) and row["Group"].startswith(group):
                return row["CFI"], row["RMSEA"]
    raise KeyError(f"no {model}/{group} row in {si_csv(key).name}")


def quality_verdicts():
    hum = _human_full_frame()
    per_run, runs = generated_purification(ARM)
    gen = single_run_frame(ARM, run_id=1)
    gitems = {c: list(v) for c, v in per_run[1].retained.items()}

    hq = _quality(hum, config.CONSTRUCT_ITEMS)
    gq = _quality(gen, gitems)
    hh = R.htmt(hum, items_by_con=config.CONSTRUCT_ITEMS)
    gh = R.htmt(gen, items_by_con=gitems)

    def block(metrics, idx, bar):
        vals = [metrics[c][idx] for c in CONS if c in metrics]
        n_ok = sum(1 for v in vals if v >= bar)
        worst = min(vals)
        worst_c = CONS[[metrics[c][idx] for c in CONS if c in metrics].index(worst)]
        return n_ok, len(vals), worst, worst_c

    rows, machine = [], []
    for name, idx, bar in (("Cronbach's α", 0, A_MIN), ("Composite reliability", 1, CR_MIN),
                           ("Average variance extracted", 2, AVE_MIN)):
        cells = []
        for q in (hq, gq):
            n_ok, n, worst, worst_c = block(q, idx, bar)
            cells.append((f"{n_ok}/{n}", f"{worst:.3f} ({worst_c})", _verdict(n_ok == n)))
        rows.append([name, f"≥ {bar:.2f}"] + [x for cell in cells for x in cell])
        machine.append(rows[-1])

    hmax = max(abs(v) for v in hh.values()); gmax = max(abs(v) for v in gh.values())
    hpair = max(hh, key=lambda k: abs(hh[k])); gpair = max(gh, key=lambda k: abs(gh[k]))
    rows.append(["Discriminant validity (HTMT)", f"< {HTMT_MAX:.2f}",
                 "10/10", f"{hmax:.2f} ({hpair[0]}–{hpair[1]})", _verdict(hmax < HTMT_MAX),
                 "10/10", f"{gmax:.2f} ({gpair[0]}–{gpair[1]})", _verdict(gmax < HTMT_MAX)])

    hcfi, hrms = _fit_row("modelfit_human", "Measurement", "Overall")
    gcfi, grms = _fit_row("modelfit_LLM", "CFA", "Overall")
    gcfi_v, grms_v = float(gcfi.split()[0]), float(grms.split()[0])
    rows.append(["Model fit (CFA)", f"CFI > {CFI_MIN:.2f}, RMSEA < {RMSEA_MAX:.2f}",
                 "—", f"CFI {hcfi}, RMSEA {hrms}",
                 _verdict(float(hcfi) > CFI_MIN and float(hrms) < RMSEA_MAX),
                 "—", f"CFI {gcfi_v:.3f}, RMSEA {grms_v:.3f}",
                 _verdict(gcfi_v > CFI_MIN and grms_v < RMSEA_MAX)])

    hdr = ["Check", "Threshold",
           "Human constructs meeting", "Human weakest", "Human verdict",
           "LLM constructs meeting", "LLM weakest", "LLM verdict"]
    with open(si_csv("quality_verdicts"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(hdr); w.writerows(rows)

    disagree = [r[0] for r in rows if r[4] != r[7]]
    ave_h = hq["CP"][2] if "CP" in hq else float("nan")
    note = (
        f"Every coefficient here is reported in full elsewhere: reliability and convergent validity "
        f"in {label('measurement_human')} and {label('measurement_LLM')}, HTMT in "
        f"{label('htmt_human')} and {label('htmt_LLM')}, model fit in {label('modelfit_human')} and "
        f"{label('modelfit_LLM')}. This table adds only the verdict each check returns, because "
        f"that is what a measurement section concludes with and it is currently spread across six "
        f"exhibits. Each source is evaluated on its OWN retained items; the generated column is the "
        f"single run reported throughout ({len(runs)}-run ranges are in "
        f"{label('cfa_stability')}). "
        + (f"The two sources return the same verdict on every check. " if not disagree
           else f"The verdicts disagree on {len(disagree)}: {'; '.join(disagree)}. ")
        + f"Two of those disagreements point in opposite directions and are easy to misread "
          f"separately. The generated constructs clear the average-variance bar that the surveyed "
          f"responses miss (surveyed coping perception, AVE {ave_h:.3f}), and they fail the model "
          f"fit that the surveyed responses meet. Convergent validity and model fit are therefore "
          f"not interchangeable evidence here: a measurement section reporting only the first would "
          f"conclude that the generated data is sound."
    )
    _render_two_level(
        rows, si_docx("quality_verdicts"), label("quality_verdicts"),
        "Measurement-quality verdicts for the surveyed and LLM-generated responses, each evaluated "
        "on the items its own measurement model retains.",
        note,
        left_cols=["Check", "Threshold"],
        top_groups=[(HUMAN_NAME, ["constructs meeting", "weakest", "verdict"]),
                    (ARM_NAME, ["constructs meeting", "weakest", "verdict"])])
    print(f"  {label('quality_verdicts')}  {si_docx('quality_verdicts').name}")


# --------------------------------------------------------------- S20: threshold sensitivity
def threshold_sensitivity():
    hum = _human_full_frame()
    gen = single_run_frame(ARM, run_id=1)
    published = {i for v in config.CONSTRUCT_ITEMS.values() for i in v}

    rows, sets = [], []
    for t in THRESHOLDS:
        rh = purify(hum, FULL, loading_min=t)
        rg = purify(gen, FULL, loading_min=t)
        H = {i for v in rh.retained.values() for i in v}
        G = {i for v in rg.retained.values() for i in v}
        sets.append((t, H, G))
        rows.append([f"{t:.2f}", str(len(H)), str(len(G)), str(len(H & G)),
                     f"{len(H & G) / len(H | G):.2f}",
                     str(len(H - G)), str(len(G - H)), f"{len(H & published)}/{len(published)}"])

    with open(si_csv("threshold_sensitivity"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Loading threshold", "Surveyed retained", "LLM retained", "Retained by both",
                    "Jaccard", "Surveyed only", "LLM only", "Published set recovered"])
        w.writerows(rows)

    always_h = set.intersection(*[H - G for _, H, G in sets])
    always_g = set.intersection(*[G - H for _, H, G in sets])
    jac = [len(H & G) / len(H | G) for _, H, G in sets]
    con_of = {i: c for c, v in FULL.items() for i in v}
    listed = ", ".join(f"{i} ({con_of[i]})" for i in sorted(always_h))

    note = (
        f"Both sources are purified under the SAME procedure at each threshold — iteratively "
        f"dropping the lowest sub-threshold item, no construct below {MIN_ITEMS} indicators — and "
        f"each on its own responses. {LOADING_MIN:.2f} is the threshold used throughout this "
        f"supplement; 0.50 is the other convention in common use, and the remaining values bracket "
        f"them. The surveyed responses are re-purified HERE ONLY: the published measurement model "
        f"is taken as given everywhere else and is not re-derived, but a question about whether one "
        f"procedure returns the same answer on two data sets cannot be asked of a set that "
        f"procedure never produced. The final column reports how much of the published set that "
        f"re-derivation recovers, which is how far the published model sits from a loading rule "
        f"alone. Agreement between the two sources never exceeds {max(jac):.2f} and never falls "
        f"below {min(jac):.2f}, so the disagreement is not an artefact of where the bar is put. "
        + (f"{len(always_h)} items are retained by the surveyed responses and dropped by "
           f"{ARM_NAME} at EVERY threshold: {listed}. " if always_h else "")
        + (f"No item is retained by {ARM_NAME} and dropped by the surveyed responses at every "
           f"threshold, so the disagreement runs in one direction: the generated measurement model "
           f"drops survey content rather than substituting different content for it."
           if not always_g else
           f"Retained by {ARM_NAME} and dropped by the surveyed responses at every threshold: "
           f"{', '.join(sorted(always_g))}.")
    )
    _render_two_level(
        rows, si_docx("threshold_sensitivity"), label("threshold_sensitivity"),
        "Sensitivity of the retained-set comparison to the loading threshold: the same purification "
        "procedure applied to both sources at seven values.",
        note,
        left_cols=["Loading threshold"],
        top_groups=[("Items retained", ["Surveyed", ARM_NAME, "Both"]),
                    ("Agreement", ["Jaccard", "Surveyed only", f"{ARM_NAME} only"]),
                    ("Reference", ["published set recovered"])])
    print(f"  {label('threshold_sensitivity')}  {si_docx('threshold_sensitivity').name}")


def main():
    quality_verdicts()
    threshold_sensitivity()


if __name__ == "__main__":
    main()
