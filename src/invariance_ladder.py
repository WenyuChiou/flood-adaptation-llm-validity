"""invariance_ladder.py — measurement-invariance evidence across a 2-group
split (tenure RENTER/OWNER by default; --grouping mgnmg for MG/NMG).

Method (pure-Python; lavaan / Mplus are NOT available in this env):
  * CONFIGURAL: the same CFA-purified measurement model is fit separately
    in each group; good fit in both => the same factor structure holds.
  * METRIC (loading equality): per-loading cross-group Wald on the
    UNSTANDARDIZED loadings. semopy fixes the first indicator of each
    factor to 1 (marker method) in BOTH groups, so the remaining
    unstandardized loadings are on a common scale and directly
    comparable across groups (this is exactly what a metric-invariance
    constraint equates). z = (lamA - lamB) / sqrt(seA^2 + seB^2); a
    loading with p < .05 is non-invariant. This is a per-parameter
    (partial-invariance) test (Cheung & Rensvold 2002) using the REAL
    standard errors from model.inspect() — NOT SEs recovered from the
    rounded CSV p-values (those round to 0 and would fabricate
    significance).
  * The omnibus nested deltaCFI ladder (configural vs metric vs scalar
    *models*) and the scalar/intercept rung require a true constrained
    multi-group estimator (lavaan/Mplus); flagged as a method limitation.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root on sys.path (config / run_elicitation live there)
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import norm
from semopy import Model, calc_stats

import config
from sem_analysis import build_survey_dataset, build_measurement_desc, LATENTS


def _fit_group(df):
    m = Model(build_measurement_desc())
    m.fit(df)
    return m


def _loadings_raw(model, dbg=False):
    """{item: {lat, est (unstandardized), se}} for measurement loadings."""
    ins = model.inspect()
    if dbg:
        print("   [inspect cols]", list(ins.columns))
    cols = {c.lower(): c for c in ins.columns}
    est_col = next((cols[k] for k in cols if k.startswith("estimate")), None)
    se_col = next((cols[k] for k in cols if "std. err" in k or k in ("se", "std_err")), None)
    out = {}
    for _, r in ins.iterrows():
        if r["op"] not in ("~", "=~"):
            continue
        lat = r["rval"] if r["rval"] in LATENTS else (r["lval"] if r["lval"] in LATENTS else None)
        if lat is None:
            continue
        item = r["lval"] if lat == r["rval"] else r["rval"]
        if item not in config.CONSTRUCT_ITEMS.get(lat, []):
            continue
        est = pd.to_numeric(r.get(est_col), errors="coerce") if est_col else np.nan
        se = pd.to_numeric(r.get(se_col), errors="coerce") if se_col else np.nan
        out[item] = {"lat": lat,
                     "est": float(est) if pd.notna(est) else np.nan,
                     "se": float(se) if pd.notna(se) else np.nan}
    return out


def _fit_stats(model):
    try:
        s = calc_stats(model)
        return {k: float(s[k].values[0]) for k in ("CFI", "RMSEA", "TLI") if k in s.columns}
    except Exception as e:                                   # noqa: BLE001
        print("   [warn] calc_stats failed:", e)
        return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grouping", choices=["mgnmg", "tenure"], default="tenure")
    ap.add_argument("--out-dir", default="outputs/tenure")
    args = ap.parse_args()
    groups = config.TENURE_GROUPS if args.grouping == "tenure" else config.GROUPS
    gA, gB = groups[0], groups[1]

    df = build_survey_dataset(grouping=args.grouping)
    nA = int((df["group"] == gA).sum())
    nB = int((df["group"] == gB).sum())

    lines = []
    def out(s=""):
        print(s)
        lines.append(s)

    out(f"=== MEASUREMENT-INVARIANCE LADDER — {gA} vs {gB} (survey) ===")
    out(f"data: n={len(df)}  ({gA}={nA}, {gB}={nB})")
    out("")

    fits, loads = {}, {}
    for i, g in enumerate(groups):
        sub = df[df["group"] == g]
        try:
            m = _fit_group(sub)
        except Exception as e:                               # noqa: BLE001
            out(f"[CONFIGURAL] {g}: fit FAILED ({e}) — cannot proceed.")
            return
        fits[g] = _fit_stats(m)
        loads[g] = _loadings_raw(m, dbg=(i == 0))
        out(f"[CONFIGURAL] {g} (n={len(sub)}): "
            f"CFI={fits[g].get('CFI', float('nan')):.3f}  "
            f"RMSEA={fits[g].get('RMSEA', float('nan')):.3f}")
    cfi_ok = all(fits[g].get("CFI", 0) >= 0.90 and fits[g].get("RMSEA", 1) <= 0.08
                 for g in groups)
    out(f"  -> Configural invariance {'SUPPORTED' if cfi_ok else 'QUESTIONABLE'}: "
        f"the same factor model fits {'well' if cfi_ok else 'unevenly'} in both groups.")
    out("")

    out("[METRIC] per-loading cross-group Wald (unstandardized λ; marker item fixed=1)")
    out(f"  {'item':9}{'fac':5}{'lam_'+gA:>11}{'lam_'+gB:>11}{'diff':>9}{'p':>9}  invariant?")
    n_test = n_noninv = 0
    noninv = []
    tested = []
    items_ordered = [(it, lat) for lat in LATENTS for it in config.CONSTRUCT_ITEMS[lat]]
    for it, lat in items_ordered:
        a, b = loads[gA].get(it), loads[gB].get(it)
        if not a or not b:
            continue
        eA, seA, eB, seB = a["est"], a["se"], b["est"], b["se"]
        testable = (np.isfinite(seA) and np.isfinite(seB)
                    and np.isfinite(eA) and np.isfinite(eB)
                    and seA > 1e-9 and seB > 1e-9)
        if not testable:
            out(f"  {it:9}{lat:5}{eA:>11.3f}{eB:>11.3f}{'':>9}{'marker':>9}  (fixed=1)")
            continue
        denom = (seA ** 2 + seB ** 2) ** 0.5
        z = (eA - eB) / denom
        p = 2 * (1 - norm.cdf(abs(z)))
        n_test += 1
        tested.append((it, p))
        inv = p >= 0.05
        if not inv:
            n_noninv += 1
            noninv.append(it)
        out(f"  {it:9}{lat:5}{eA:>11.3f}{eB:>11.3f}{eA - eB:>9.3f}{p:>9.3f}  "
            f"{'yes' if inv else 'NO *'}")
    out("")
    inv_n = n_test - n_noninv
    out(f"  -> {inv_n}/{n_test} testable loadings invariant; {n_noninv} non-invariant"
        + (f": {', '.join(noninv)}" if noninv else ""))
    out("  -> " + ("FULL metric invariance supported across all testable loadings."
                   if n_noninv == 0 else
                   "PARTIAL metric invariance at uncorrected α=.05 "
                   "(flagged loadings function differently)."))
    thr = 0.05 / n_test if n_test else float("nan")
    bonf_items = [it for it, p in tested if p < thr]
    out(f"  -> multiple-comparison guard (Bonferroni α=.05/{n_test}={thr:.4f}): "
        + (f"{len(bonf_items)} non-invariant: {', '.join(bonf_items)}" if bonf_items
           else "0 loadings survive -> metric invariance SUPPORTED after correction."))
    out("")
    out("[SCALAR] intercept-equality rung: requires a constrained multi-group fit")
    out("  (lavaan/Mplus) — not run here (see method note).")
    out("")
    out("METHOD NOTE: an omnibus nested ΔCFI ladder (configural vs metric vs scalar")
    out("models) and the scalar/intercept rung need a true constrained multi-group")
    out("estimator (lavaan/Mplus), unavailable in this Python env. The per-loading")
    out("Wald above is the implemented partial-invariance alternative; it pinpoints")
    out("WHICH indicators differ rather than giving a single omnibus pass/fail.")

    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, f"invariance_ladder_{args.grouping}.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    out(f"\nsaved -> {path}")


if __name__ == "__main__":
    main()
