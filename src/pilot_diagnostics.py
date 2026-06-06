# =============================================================
# pilot_diagnostics.py
# Pilot go/no-go diagnostics — Level-1 (distribution) analysis per
# analysis/DESIGN_METRICS_PLAN.md + analysis/PRE_REGISTRATION.md.
#
# For an LLM run vs the survey, on the CFA-purified constructs:
#   - between-household composite SD per construct (survey vs LLM, single run)
#   - SD ratio + the SC/PA-vs-appraisal split  (the backbone-deciding numbers)
#   - within-person vs between-person SD        (signal-vs-noise guard)
#   - FE -> TP direction in the LLM data        (corrected coding: FE=1 flooded)
#   - degeneracy guards                          (zero-variance / <=2 categories)
#
# Between-household SD is taken on a SINGLE representative run (run-averaging
# shrinks it); within-person SD uses all runs. Does NOT fit an SEM or run the
# measurement-invariance ladder (L2) — that is the post-pilot full-run step.
#
# Usage:  python pilot_diagnostics.py --label gemma4-e4b
# =============================================================
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root on sys.path (config / run_elicitation live there)
import os
import json
import argparse

import numpy as np
import pandas as pd

import config
from sem_analysis import build_survey_dataset

SOCIAL = ["SC", "PA"]
APPRAISAL = ["TP", "CP", "SP"]


def composite(df, construct):
    cols = [c for c in config.CONSTRUCT_ITEMS[construct] if c in df.columns]
    return df[cols].apply(pd.to_numeric, errors="coerce").mean(axis=1)


def survey_sds():
    df = build_survey_dataset()
    return {c: float(composite(df, c).std(ddof=0)) for c in SOCIAL + APPRAISAL}


def _run_composite(resp, construct):
    vals = list(resp["ratings"].get(construct, {}).values())
    return float(np.mean(vals)) if vals else np.nan


def llm_single_run_frame(raw, run_id):
    rows = []
    for r in raw:
        if r["run_id"] != run_id:
            continue
        row = {"group": r["group"], "FE": float(r.get("fe_value", 0))}
        for c in SOCIAL + APPRAISAL:
            row[c] = _run_composite(r, c)
        rows.append(row)
    return pd.DataFrame(rows)


def _load_responses(label):
    """Finished raw JSON if present, else fall back to the in-progress checkpoint
    JSONL (same per-response structure) so a run can be inspected mid-flight."""
    raw_path = os.path.join(config.OUTPUT_DIR, f"llm_raw_{label}.json")
    if os.path.exists(raw_path):
        with open(raw_path, encoding="utf-8") as f:
            return json.load(f), "raw json (run complete)"
    cp = os.path.join(config.OUTPUT_DIR, f"llm_checkpoint_{label}.jsonl")
    if os.path.exists(cp):
        rows = []
        with open(cp, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        return rows, "checkpoint (in-progress)"
    raise FileNotFoundError(f"no raw json or checkpoint found for label '{label}'")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True, help="output tag, e.g. gemma4-e4b")
    args = ap.parse_args()

    svy = survey_sds()
    raw, src = _load_responses(args.label)
    # Do NOT pre-filter on parse_success (it is a whole-run OR flag — one failed
    # construct fails the whole run). Use per-construct availability instead,
    # matching aggregate_responses' per-construct pooling.
    run_ids = sorted({r["run_id"] for r in raw})
    f1 = llm_single_run_frame(raw, run_ids[0])
    groups = sorted({r["group"] for r in raw})

    print(f"\n=== PILOT DIAGNOSTICS — {args.label}  [source: {src}] ===")
    if src.startswith("checkpoint"):
        print("    *** PARTIAL / IN-PROGRESS run — numbers are preliminary ***")
    print(f"    run1 profiles={len(f1)}, runs={run_ids}, groups present={groups}\n")
    print(f"{'construct':9} {'survey_SD':>9} {'LLM_SD':>7} {'ratio':>6}  "
          f"{'within':>7} {'between':>8}  signal?")

    # within/between (signal-vs-noise) across all runs, per construct
    backbone = {}
    for c in SOCIAL + APPRAISAL:
        by_profile = {}
        for r in raw:
            by_profile.setdefault((r["group"], r["profile_id"]), []).append(
                _run_composite(r, c))
        within_vals, prof_means = [], []
        for v in by_profile.values():
            a = np.array(v, dtype=float)
            if np.isfinite(a).sum() >= 1:
                prof_means.append(float(np.nanmean(a)))
            if np.isfinite(a).sum() > 1:
                within_vals.append(float(np.nanstd(a, ddof=0)))
        within = float(np.mean(within_vals)) if within_vals else float("nan")
        between = float(np.std(prof_means, ddof=0)) if len(prof_means) > 1 else float("nan")
        col = f1[c].dropna() if c in f1.columns else f1.get(c)
        llm_sd = float(col.std(ddof=0)) if (col is not None and len(col) > 1) else float("nan")
        n_c = len(col) if col is not None else 0
        s_sd = svy.get(c, float("nan"))
        ratio = llm_sd / s_sd if (s_sd and np.isfinite(llm_sd)) else float("nan")
        backbone[c] = (llm_sd, ratio)
        signal = ("YES" if (np.isfinite(between) and np.isfinite(within)
                  and between > within) else "no/insuff")
        print(f"{c:9} {s_sd:9.2f} {llm_sd:7.2f} {ratio:6.2f}  "
              f"{within:7.2f} {between:8.2f}  {signal}  (n={n_c})")

    # ── backbone decision: de-circularized SC/PA SD ──
    sc, pa = backbone["SC"][0], backbone["PA"][0]
    appr = float(np.mean([backbone[c][0] for c in APPRAISAL]))
    print("\n-- BACKBONE (de-circularized SC/PA between-household SD) --")
    if sc < 0.40 and pa < 0.40:
        print(f"   SC={sc:.2f} PA={pa:.2f} BOTH collapsed (appraisal~{appr:.2f}) "
              f"=> SCENARIO Y: all five constructs compress (stronger anti-circularity).")
    elif sc >= 0.55 or pa >= 0.55:
        print(f"   SC={sc:.2f} PA={pa:.2f} HOLD while appraisal~{appr:.2f} "
              f"=> SCENARIO X: appraisal-selective compression.")
    else:
        print(f"   SC={sc:.2f} PA={pa:.2f} intermediate (appraisal~{appr:.2f}) "
              f"=> inspect; lean by which side of 0.45.")

    # ── FE -> TP direction (corrected coding) ──
    print("\n-- FE -> TP direction (LLM; corrected coding FE=1=flooded) --")
    sub = f1.dropna(subset=["TP"]) if "TP" in f1.columns else f1.iloc[0:0]
    if len(sub) and sub["FE"].nunique() > 1:
        hi = sub.loc[sub["FE"] == 1, "TP"].mean()
        lo = sub.loc[sub["FE"] == 0, "TP"].mean()
        d = hi - lo
        verdict = ("flooded MORE threatened (intuitive; matches corrected survey +0.30)"
                   if d > 0 else "flooded LESS threatened (a levee effect)")
        print(f"   TP flooded={hi:.2f} never={lo:.2f}  diff={d:+.2f}  -> {verdict}")
    else:
        print("   not enough FE variation in this run yet (partial / stratified) — defer")

    # ── degeneracy guards ──
    print("\n-- degeneracy guards (single run; flag <=2 categories or SD<0.4) --")
    flags = []
    for c in SOCIAL + APPRAISAL:
        for col in config.CONSTRUCT_ITEMS[c]:
            s = pd.to_numeric(
                pd.Series([r["ratings"].get(c, {}).get(col)
                           for r in raw if r["run_id"] == run_ids[0]]),
                errors="coerce").dropna()
            if len(s) and (s.nunique() <= 2 or s.std(ddof=0) < 0.40):
                flags.append(f"{col}({c}): {s.nunique()} cats, SD={s.std(ddof=0):.2f}")
    print("   " + ("; ".join(flags) if flags
                   else "none — every item uses >2 categories with SD>=0.4"))


if __name__ == "__main__":
    main()
