"""Reliability and model fit across ALL complete generation runs.

The reviewer asked directly: "did you check CFA/SEM for all ten [runs]?" Until now the honest
answer was no -- alpha/CR/AVE (SI reliability table) and the CFA/SEM fit indices (SI fit table)
were computed from run 1 only, while the path coefficients were already median-of-runs. This
module closes that gap.

For every complete run the module refits the measurement model and the structural model on that
run alone, then reports the MEDIAN across runs with the [min, max] range. Runs are never pooled
before fitting: each run is a complete, independently estimated set of households, so the
median summarises N complete estimates rather than one estimate of merged data.

    from floodllm.analysis.run_stability import compute_measurement_fit_runs
    meas, fit = compute_measurement_fit_runs("nothink")

Both frames carry <stat>, <stat>_min, <stat>_max and n_runs. A run in which a model does not
converge is dropped from that statistic's median and counted in n_failed, so a silent convergence
failure cannot masquerade as a stable estimate.
"""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
# semopy is imported inside the functions that fit, not here. A module-level semopy import
# makes this module unimportable while pytest capture is active -- it breaks capture for the
# whole session and every later test dies on "ValueError: I/O operation on closed file".
# purify.py, sem.py, stats_providers.py and reliability.py already defer it for this reason.

from floodllm import config
from floodllm import reliability as R
from floodllm.datasets import extract_single_run, load_llm_dataset
from floodllm.paths import ARMS, ROOT
from floodllm.analysis.stats_providers import (
    CONS, RUNS_CHECKPOINT, STRUCTURE_MODELS, _complete_runs, _fit_columns,
    fit_structure_betas, model_spec,
)
from floodllm.datasets import build_survey_dataset

warnings.filterwarnings("ignore")

ITEMS = R.ITEMS


def _fit_indices(desc, cols, df):
    """(chi2/df, CFI, TLI, RMSEA) for one model on one run; None if it does not converge.

    Mirrors paper.build_si_tables._fit but returns floats (or None) instead of formatted strings,
    so the values can be aggregated across runs."""
    from semopy import Model, calc_stats
    try:
        sub = df[cols].apply(pd.to_numeric, errors="coerce").dropna()
        m = Model(desc)
        m.fit(sub)
        s = calc_stats(m)
        g = lambda k: float(s[k].iloc[0]) if k in s.columns else float("nan")
        c2, do = g("chi2"), g("DoF")
        return {"chi2df": (c2 / do) if do else float("nan"),
                "CFI": g("CFI"), "TLI": g("TLI"), "RMSEA": g("RMSEA")}
    except Exception:
        return None


def _agg(vals):
    """median / min / max over the runs where the statistic was estimable."""
    v = [x for x in vals if x is not None and x == x]
    if not v:
        return float("nan"), float("nan"), float("nan"), 0
    return float(np.median(v)), float(np.min(v)), float(np.max(v)), len(v)


def compute_measurement_fit_runs(arm, model="fe", min_n=config.ANALYSIS_N, items_by_con=None):
    """Return (measurement_df, fit_df) aggregated across the arm's complete runs.

    measurement_df: one row per construct -- alpha / cr / ave, each with _min/_max.
    fit_df:         one row per (model, group) -- chi2df / CFI / TLI / RMSEA, each with _min/_max.

    `items_by_con` names the measurement model. None keeps the human-purified set, which is what
    every committed arm is reported under. A full-instrument arm MUST pass its own retained set:
    without it this scores a 37-column frame on the HUMAN items, so the across-run table reports
    the arm's stability under a measurement model that arm does not use. That failure is visible
    from the supplement itself -- the brackets here stop containing the values in the single-run
    table beside them.

    Falls back to the single stored run for arms with no multi-run checkpoint (e.g. the think SI
    arm and the ablation arms), with n_runs = 1, so callers get the same schema either way."""
    cfg = ARMS[arm]
    items = ITEMS if items_by_con is None else items_by_con

    def _one(df):
        met = R.metrics(df, items_by_con=items)[0]     # {construct: (alpha, CR, AVE)}
        mdesc = "\n".join(f"{c} =~ {' + '.join([i for i in items[c] if i in df.columns])}"
                          for c in CONS)
        icols = [i for c in CONS for i in items[c] if i in df.columns]
        fcols = _fit_columns(model, df, items_by_con=items_by_con)
        sdesc = model_spec(model, items_by_con=items_by_con)["desc"]
        fits = {}
        for mlab, desc, cols in [("CFA", mdesc, icols),
                                 ("SEM", sdesc, fcols)]:
            for glab, sub in [("Overall", df), ("MG", df[df.group == "MG"]),
                              ("NMG", df[df.group == "NMG"])]:
                fits[(mlab, glab)] = _fit_indices(desc, cols, sub)
        return met, fits

    per_met, per_fit, runs = [], [], []
    if arm not in RUNS_CHECKPOINT:
        met, fits = _one(load_llm_dataset(ROOT / cfg["singlerun_csv"]))
        per_met.append(met); per_fit.append(fits); runs = [1]
    else:
        ckpt = RUNS_CHECKPOINT[arm]
        runs = _complete_runs(ckpt, min_n)
        csv = ROOT / cfg["singlerun_csv"]
        bak = str(csv) + ".statbak"
        orig = cfg["checkpoint"]
        shutil.copy(csv, bak)
        try:
            cfg["checkpoint"] = ckpt
            for r in runs:
                extract_single_run(arm, run_id=r)
                met, fits = _one(load_llm_dataset(csv))
                per_met.append(met); per_fit.append(fits)
        finally:                                   # always restore the design-locked run-1 CSV
            cfg["checkpoint"] = orig
            shutil.copy(bak, csv)
            Path(bak).unlink()

    n_runs = len(runs)
    mrows = []
    for c in CONS:
        row = {"construct": c, "n_runs": n_runs}
        for j, stat in enumerate(("alpha", "cr", "ave")):
            med, lo, hi, k = _agg([m[c][j] for m in per_met])
            row[stat], row[f"{stat}_min"], row[f"{stat}_max"] = med, lo, hi
            row[f"{stat}_n"] = k
        mrows.append(row)

    frows = []
    for mlab in ("CFA", "SEM"):
        for glab in ("Overall", "MG", "NMG"):
            row = {"model": mlab, "group": glab, "n_runs": n_runs}
            got = [f[(mlab, glab)] for f in per_fit]
            for stat in ("chi2df", "CFI", "TLI", "RMSEA"):
                med, lo, hi, k = _agg([(g or {}).get(stat) for g in got])
                row[stat], row[f"{stat}_min"], row[f"{stat}_max"] = med, lo, hi
                row[f"{stat}_n"] = k
            row["n_failed"] = sum(1 for g in got if g is None)
            frows.append(row)

    return pd.DataFrame(mrows), pd.DataFrame(frows)


def compute_verdict_stability_runs(arm, model="fe", min_n=config.ANALYSIS_N, items_by_con=None):
    """Per-path verdict agreement across the complete runs (the "K of N" table).

    Each run is fitted on its own and every path is classified against the FIXED human baseline
    with the same sign+existence rule the result tables use (tables.equity._wg_verdict imported
    directly, so this table cannot drift from them). Returns one row per path with the dominant
    verdict, how many runs agree (k_dominant / n_runs), and the full per-verdict tally.

    This is what distinguishes a relationship that holds in every generation from one that happens
    to hold in the generation that was plotted. A path whose verdict is not unanimous must not be
    reported as though it were established.

    `items_by_con` is the ARM's measurement model; the human side always keeps its own. Passing it
    matters for a full-instrument arm: without it the arm's betas are estimated through the human
    items, so the verdicts here would describe a model the arm does not use and would disagree with
    the structural tables beside them."""
    from floodllm.tables.equity import _wg_verdict     # local import: avoids a circular import

    spec = STRUCTURE_MODELS[model]
    human = build_survey_dataset(grouping="mgnmg")
    hb, hp, _ = fit_structure_betas(human, model)

    cfg = ARMS[arm]
    per_run = []          # list of {path: verdict}
    if arm not in RUNS_CHECKPOINT:
        ab, ap, _ = fit_structure_betas(load_llm_dataset(ROOT / cfg["singlerun_csv"]), model,
                                        items_by_con=items_by_con)
        per_run.append({p: _wg_verdict(hb[p], hp[p], ab.get(p), ap.get(p)) for p in spec["paths"]})
        runs = [1]
    else:
        ckpt = RUNS_CHECKPOINT[arm]
        runs = _complete_runs(ckpt, min_n)
        csv = ROOT / cfg["singlerun_csv"]
        bak = str(csv) + ".vstabak"
        orig = cfg["checkpoint"]
        shutil.copy(csv, bak)
        try:
            cfg["checkpoint"] = ckpt
            for r in runs:
                extract_single_run(arm, run_id=r)
                ab, ap, _ = fit_structure_betas(load_llm_dataset(csv), model,
                                                items_by_con=items_by_con)
                per_run.append({p: _wg_verdict(hb[p], hp[p], ab.get(p), ap.get(p))
                                for p in spec["paths"]})
        finally:
            cfg["checkpoint"] = orig
            shutil.copy(bak, csv)
            Path(bak).unlink()

    from collections import Counter
    rows = []
    for i, p in enumerate(spec["paths"], start=1):
        tally = Counter(d[p] for d in per_run)
        verdict, k = tally.most_common(1)[0]
        rows.append({
            "path_num": i,
            "path": f"{p[0]} → {p[1]}",
            "human_beta": hb[p], "human_p": hp[p],
            "verdict": verdict,
            "k_dominant": k,
            "n_runs": len(per_run),
            "unanimous": k == len(per_run),
            "tally": ", ".join(f"{v} {n}" for v, n in tally.most_common()),
        })
    return pd.DataFrame(rows)
