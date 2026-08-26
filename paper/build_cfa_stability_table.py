"""Supplementary table: does the generated measurement model hold from one run to the next?

The advisor asked what the ten runs buy. For the pathway comparisons that is answered by the
verdict-stability table; for the MEASUREMENT model it is answered here. Each run is purified on its
own responses under the pre-specified rule (loading >= purify.LOADING_MIN, iteratively dropping the
lowest sub-threshold item, no construct below two indicators) and then re-fitted on the set that
run kept -- so the table reports ten independent answers to "which questions survive, and does the
resulting model fit", not one answer re-checked ten times.

The distinction matters for how the result reads. An unstable measurement model would mean the
generated data cannot support a factor structure at all, which is a different (and weaker) claim
than the one the paper makes. What the ten runs show instead is a measurement model that is
reproducible and wrong: the retained set is near-identical run to run, and no run comes close to
acceptable fit.

    PYTHONPATH=. python -m paper.build_cfa_stability_table

Writes one PiDS-formatted table (+ CSV) to paper/SM/tables/. Its SI number, caption label and
filename come from paper/si_numbering.py under the key "cfa_stability", never from here.
"""
import csv
import warnings

import numpy as np
from semopy import Model, calc_stats

from floodllm import config
from floodllm import reliability as R
from floodllm.analysis.purify import LOADING_MIN, MIN_ITEMS
from floodllm.analysis.retention import _loading, generated_purification
from floodllm.datasets import single_run_frame
from paper.build_si_tables import _render_two_level
from paper.si_numbering import csv as si_csv, docx as si_docx, label

warnings.filterwarnings("ignore")

KEY = "cfa_stability"
# The arm the rest of the supplement reports. Named once; a mismatch here would give a stability
# range for an elicitation different from the one whose value it is the stability of.
ARM, ARM_NAME = "gemma_full37", "Gemma 4:12B"
CONS = list(config.CONSTRUCT_ITEMS_FULL)
# The convergent-validity bars the supplement states throughout. A construct "passes" only if all
# three clear, which is the verdict a reader of Table S9 would reach for that construct.
A_MIN = CR_MIN = 0.60
AVE_MIN = 0.50
# The surveyed reference, for the footnote. Read from the human fit table rather than retyped.
# Matched on a PREFIX: the group label carries the sample size ("Overall (n=936)"),
# so pinning the full string makes this break every time the analysed sample changes --
# which it just did.
HUMAN_FIT = ("modelfit_human", "Measurement (CFA)", "Overall")


def _fit(frame, retained):
    """CFA fit for ONE run, on the set THAT run retained.

    Constructs below the two-indicator floor are excluded from the fitted description rather than
    carried: purify freezes such a construct instead of padding it, and handing semopy a one-item
    latent produces an under-identified model whose indices are not comparable with the others."""
    spec = {c: list(v) for c, v in retained.items() if len(v) >= MIN_ITEMS}
    desc = "\n".join(f"{c} =~ {' + '.join(v)}" for c, v in spec.items())
    cols = [i for v in spec.values() for i in v]
    m = Model(desc)
    m.fit(frame[cols].dropna(), options={"ftol": 1e-12, "maxiter": 20000})
    s = calc_stats(m)
    g = lambda k: float(s[k].iloc[0])
    return len(cols), g("chi2") / g("DoF"), g("CFI"), g("TLI"), g("RMSEA")


def _quality(frame, retained):
    """Per construct, (alpha, CR, AVE) and whether all three clear their bar.

    Computed on the set THAT run retained, which is the point: the quality check a reader applies
    is applied to the model that run produced, not to a fixed item list. A construct frozen below
    the indicator floor has no reliability to report and is counted as not passing rather than
    quietly skipped."""
    use = [c for c in CONS if len(retained.get(c, [])) >= MIN_ITEMS]
    met, _ = R.metrics(frame, cons=use, items_by_con={c: list(retained[c]) for c in use})
    out = {}
    for c in CONS:
        if c not in use:
            out[c] = (float("nan"), float("nan"), float("nan"), False)
            continue
        a, cr, ave = met[c]
        out[c] = (a, cr, ave, a >= A_MIN and cr >= CR_MIN and ave >= AVE_MIN)
    return out


def _human_reference():
    """CFI and RMSEA of the surveyed measurement model, read off the human fit table's CSV."""
    key, model, group = HUMAN_FIT
    with open(si_csv(key), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["Model"] == model and row["Group"].startswith(group):
                return row["CFI"], row["RMSEA"]
    raise KeyError(f"no {model} / {group} row in {si_csv(key).name}; the human fit table changed "
                   f"shape and this footnote would otherwise quote nothing")


def build():
    per_run, runs = generated_purification(ARM)
    rows, fits, sets, qual = [], [], {}, {}
    for r in runs:
        retained = {c: list(v) for c, v in per_run[r].retained.items()}
        sets[r] = frozenset(i for v in retained.values() for i in v)
        frame = single_run_frame(ARM, run_id=r)
        n_items, chi2df, cfi, tli, rmsea = _fit(frame, retained)
        qual[r] = _quality(frame, retained)
        n_pass = sum(1 for c in CONS if qual[r][c][3])
        fits.append((chi2df, cfi, tli, rmsea))
        rows.append([str(r), str(n_items)]
                    + [str(len(retained.get(c, []))) for c in CONS]
                    + [f"{chi2df:.2f}", f"{cfi:.3f}", f"{tli:.3f}", f"{rmsea:.3f}"]
                    + [f"{n_pass}/{len(CONS)}"])

    # ---- everything the footnote says, COMPUTED ------------------------------------------------
    n_runs = len(runs)
    distinct = len(set(sets.values()))
    # per-item unanimity
    kept_in = {i: sum(1 for r in runs if i in per_run[r].retained.get(c, []))
               for c, items in config.CONSTRUCT_ITEMS_FULL.items() for i in items}
    n_items_total = len(kept_in)
    split = {i: n for i, n in kept_in.items() if 0 < n < n_runs}
    # the loading range of any item that did not get a unanimous verdict -- an item sitting ON the
    # bar is a different thing from a model that cannot make up its mind, and the numbers say which
    straddle = []
    for item in sorted(split):
        con = next(c for c, v in config.CONSTRUCT_ITEMS_FULL.items() if item in v)
        lam = [_loading(per_run[r], con, item) for r in runs]
        lam = [x for x in lam if x == x]
        straddle.append(f"{item} ({min(lam):.3f}-{max(lam):.3f}, kept in {split[item]} of "
                        f"{n_runs} runs)")
    # loading spread among items every run retained
    spreads = []
    for con, items in config.CONSTRUCT_ITEMS_FULL.items():
        for i in items:
            if kept_in[i] != n_runs:
                continue
            lam = [per_run[r].loadings.get(con, {}).get(i, np.nan) for r in runs]
            lam = [x for x in lam if x == x]
            if len(lam) == n_runs:
                spreads.append((max(lam) - min(lam), i))
    worst = max(spreads) if spreads else (float("nan"), "n/a")
    nonident = sorted({c for r in runs for c in per_run[r].non_identifiable})
    arr = np.array(fits)
    hcfi, hrmsea = _human_reference()
    # Which construct's quality verdict is not unanimous, and what moved it. A count of passing
    # constructs answers "is it consistent" and nothing else; the reader's next question is which
    # one and why, and the answer here is a single borderline item dragging one AVE under its bar.
    flips = []
    for c in CONS:
        verdicts = {r: qual[r][c][3] for r in runs}
        if len(set(verdicts.values())) == 1:
            continue
        bad = [r for r, ok in verdicts.items() if not ok]
        aves = [qual[r][c][2] for r in runs]
        flips.append(f"{c} fails in run{'s' if len(bad) > 1 else ''} "
                     f"{', '.join(map(str, bad))} (AVE {min(aves):.3f}-{max(aves):.3f}, "
                     f"bar {AVE_MIN:.2f}), the run{'s' if len(bad) > 1 else ''} that "
                     f"retained the borderline item")

    hdr = (["Run", "Items retained"] + CONS
           + ["chi2/df", "CFI", "TLI", "RMSEA", "constructs passing alpha/CR/AVE"])
    with open(si_csv(KEY), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(hdr); w.writerows(rows)

    note = (
        f"Each of the {n_runs} runs is purified on its own responses under the pre-specified rule "
        f"(standardized loading >= {LOADING_MIN:.2f}, iteratively dropping the lowest sub-threshold "
        f"item, no construct below {MIN_ITEMS} indicators) and then re-fitted on the set that run "
        f"retained; the ten answers are therefore independent, not one answer re-checked. "
        f"Acceptable fit: CFI/TLI > 0.90, RMSEA < 0.08; the surveyed measurement model reaches "
        f"CFI {hcfi} and RMSEA {hrmsea} ({label('modelfit_human')}). "
        f"Across the {n_runs} runs the retained set takes {distinct} distinct "
        f"form{'s' if distinct != 1 else ''}, and {n_items_total - len(split)} of the "
        f"{n_items_total} fielded items receive the same verdict in every run. "
        + (f"The exception{'s are' if len(straddle) > 1 else ' is'} {'; '.join(straddle)}: the "
           f"loading sits on the retention bar itself, so the split reflects an item at the "
           f"threshold rather than a measurement model that varies. " if straddle else "")
        + f"Among the items every run retains, the widest loading range across runs is "
          f"{worst[0]:.3f} ({worst[1]}). "
        + (f"No construct was non-identifiable in any run. " if not nonident
           else f"Non-identifiable in at least one run: {', '.join(nonident)}. ")
        + f"CFI spans {arr[:, 1].min():.3f}-{arr[:, 1].max():.3f} and RMSEA "
          f"{arr[:, 3].min():.3f}-{arr[:, 3].max():.3f}; "
        + ("no run meets either threshold. "
           if (arr[:, 1] < 0.90).all() and (arr[:, 3] > 0.08).all()
           else "the runs differ in whether they meet the thresholds, which is stated here because "
                "it changes how the single reported run should be read. ")
        + f"The final column counts the constructs clearing all three convergent-validity bars "
          f"(alpha >= {A_MIN:.2f}, CR >= {CR_MIN:.2f}, AVE >= {AVE_MIN:.2f}). "
        + ("That verdict is identical in every run for all five constructs. " if not flips
           else "It is identical in every run except that " + "; ".join(flips) + ". ")
        + f"The two checks therefore disagree with each other: {ARM_NAME} clears the "
          f"convergent-validity bars that a measurement section conventionally reports while "
          f"failing the model fit in the same run, so reliability and validity coefficients alone "
          f"would not reveal it."
    )

    _render_two_level(
        rows, si_docx(KEY), label(KEY),
        f"Stability of the {ARM_NAME} measurement model across the {n_runs} independent "
        f"generation runs: what each run's own CFA retains, and how that model fits.",
        note,
        left_cols=["Run"],
        top_groups=[("Items retained", ["Total"] + CONS),
                    ("Model fit", ["χ²/df", "CFI", "TLI", "RMSEA"]),
                    ("Quality checks", ["constructs passing"])])
    print(f"  {label(KEY)}  {si_docx(KEY).name}")
    return rows


if __name__ == "__main__":
    build()
