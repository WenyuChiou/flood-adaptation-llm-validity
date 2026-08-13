"""Measurement-invariance checks for human/LLM and survey subgroup splits."""

import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import norm
# semopy is imported inside the functions that fit, not here. A module-level semopy import
# makes this module unimportable while pytest capture is active -- it breaks capture for the
# whole session and every later test dies on "ValueError: I/O operation on closed file".
# purify.py, sem.py, stats_providers.py and reliability.py already defer it for this reason.

from floodllm import config
from floodllm.datasets import build_survey_dataset, load_llm_dataset
from floodllm.paths import ARMS
from floodllm.sem import LATENTS, build_measurement_desc


def _fit(df):
    from semopy import Model, calc_stats
    m = Model(build_measurement_desc())
    m.fit(df)
    return m


def _loadings(model):
    ins = model.inspect()
    cols = {c.lower(): c for c in ins.columns}
    ec = next((cols[k] for k in cols if k.startswith("estimate")), None)
    sc = next((cols[k] for k in cols if "std. err" in k or k in ("se", "std_err")), None)
    out = {}
    for _, r in ins.iterrows():
        if r["op"] not in ("~", "=~"):
            continue
        lat = r["rval"] if r["rval"] in LATENTS else (r["lval"] if r["lval"] in LATENTS else None)
        if lat is None:
            continue
        it = r["lval"] if lat == r["rval"] else r["rval"]
        if it not in config.CONSTRUCT_ITEMS.get(lat, []):
            continue
        e = pd.to_numeric(r.get(ec), errors="coerce")
        s = pd.to_numeric(r.get(sc), errors="coerce") if sc else np.nan
        out[it] = {"lat": lat, "est": float(e) if pd.notna(e) else np.nan,
                   "se": float(s) if pd.notna(s) else np.nan}
    return out


def _fitstats(model):
    from semopy import Model, calc_stats
    try:
        s = calc_stats(model)
        return {k: float(s[k].values[0]) for k in ("CFI", "RMSEA", "TLI") if k in s.columns}
    except Exception:                                        # noqa: BLE001
        return {}


def main_source(arm="nothink", llm=None, label=None, out_dir="outputs/sem_results"):
    cfg = ARMS[arm]
    llm = llm or cfg["singlerun_csv"]
    lab = label or os.path.basename(llm).replace("llm_sem_data_", "").replace(".csv", "")

    H = build_survey_dataset(grouping="mgnmg")
    L = load_llm_dataset(llm)
    src = {"HUMAN": H, "LLM": L}
    fits, load, lines = {}, {}, []

    def out(s=""):
        try:
            print(s)
        except UnicodeEncodeError:
            print(s.encode("ascii", "replace").decode("ascii"))
        lines.append(s)

    out(f"=== MEASUREMENT INVARIANCE - HUMAN vs LLM ({lab}) ===")
    out(f"n: HUMAN={len(H)}  LLM={len(L)}" + ("   [small LLM n - interpret with care]" if len(L) < 150 else ""))
    for g, df in src.items():
        try:
            m = _fit(df)
        except Exception as e:                               # noqa: BLE001
            out(f"[CONFIGURAL] {g}: FIT FAILED ({e})")
            return
        fits[g], load[g] = _fitstats(m), _loadings(m)
        out(f"[CONFIGURAL] {g}: CFI={fits[g].get('CFI', float('nan')):.3f}  "
            f"RMSEA={fits[g].get('RMSEA', float('nan')):.3f}")
    ok = all(fits[g].get("CFI", 0) >= 0.90 for g in src)
    out(f"  -> configural {'SUPPORTED' if ok else 'QUESTIONABLE'} "
        f"(same factor model fits both sources)")

    out("[METRIC] per-loading cross-source Wald (unstandardized lambda; marker fixed=1):")
    out(f"  {'item':9}{'fac':5}{'lam_HUMAN':>11}{'lam_LLM':>10}{'p':>9}  inv?")
    tested, noninv = [], []
    for lat in LATENTS:
        for it in config.CONSTRUCT_ITEMS[lat]:
            A, B = load["HUMAN"].get(it), load["LLM"].get(it)
            if not A or not B:
                continue
            eA, sA, eB, sB = A["est"], A["se"], B["est"], B["se"]
            if not (np.isfinite(sA) and np.isfinite(sB) and np.isfinite(eA)
                    and np.isfinite(eB) and sA > 1e-9 and sB > 1e-9):
                out(f"  {it:9}{lat:5}{eA:>11.2f}{eB:>10.2f}{'marker':>9}")
                continue
            z = (eA - eB) / np.sqrt(sA ** 2 + sB ** 2)
            p = 2 * (1 - norm.cdf(abs(z)))
            tested.append((it, p))
            if p < 0.05:
                noninv.append(it)
            out(f"  {it:9}{lat:5}{eA:>11.2f}{eB:>10.2f}{p:>9.3f}  {'yes' if p >= 0.05 else 'NO *'}")
    thr = 0.05 / len(tested) if tested else float("nan")
    bonf = [it for it, p in tested if p < thr]
    out(f"  -> {len(tested) - len(noninv)}/{len(tested)} invariant (uncorrected); "
        f"Bonferroni alpha={thr:.4f}: "
        + (f"{len(bonf)} non-invariant ({', '.join(bonf)})" if bonf
           else "0 survive -> metric invariance across human-LLM SUPPORTED"))
    out("  (metric non-invariance across the human-LLM boundary means the LLM-generated "
        "households' constructs are not measured on the same scale as the human ones.)")

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"invariance_human_vs_{lab}.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    out(f"\nsaved -> {path}")


def main_ladder(grouping="tenure", out_dir="outputs/sem_results"):
    groups = config.TENURE_GROUPS if grouping == "tenure" else config.GROUPS
    gA, gB = groups[0], groups[1]

    df = build_survey_dataset(grouping=grouping)
    nA = int((df["group"] == gA).sum())
    nB = int((df["group"] == gB).sum())

    lines = []

    def out(s=""):
        print(s)
        lines.append(s)

    out(f"=== MEASUREMENT-INVARIANCE LADDER - {gA} vs {gB} (survey) ===")
    out(f"data: n={len(df)}  ({gA}={nA}, {gB}={nB})")
    out("")

    fits, loads = {}, {}
    for g in groups:
        sub = df[df["group"] == g]
        try:
            m = _fit(sub)
        except Exception as e:                               # noqa: BLE001
            out(f"[CONFIGURAL] {g}: fit FAILED ({e}) - cannot proceed.")
            return
        fits[g] = _fitstats(m)
        loads[g] = _loadings(m)
        out(f"[CONFIGURAL] {g} (n={len(sub)}): "
            f"CFI={fits[g].get('CFI', float('nan')):.3f}  "
            f"RMSEA={fits[g].get('RMSEA', float('nan')):.3f}")
    cfi_ok = all(fits[g].get("CFI", 0) >= 0.90 and fits[g].get("RMSEA", 1) <= 0.08
                 for g in groups)
    out(f"  -> Configural invariance {'SUPPORTED' if cfi_ok else 'QUESTIONABLE'}: "
        f"the same factor model fits {'well' if cfi_ok else 'unevenly'} in both groups.")
    out("")

    out("[METRIC] per-loading cross-group Wald (unstandardized lambda; marker item fixed=1)")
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
                   "PARTIAL metric invariance at uncorrected alpha=.05 "
                   "(flagged loadings function differently)."))
    thr = 0.05 / n_test if n_test else float("nan")
    bonf_items = [it for it, p in tested if p < thr]
    out(f"  -> multiple-comparison guard (Bonferroni alpha=.05/{n_test}={thr:.4f}): "
        + (f"{len(bonf_items)} non-invariant: {', '.join(bonf_items)}" if bonf_items
           else "0 loadings survive -> metric invariance SUPPORTED after correction."))
    out("")
    out("[SCALAR] intercept-equality rung: requires a constrained multi-group fit")
    out("  (lavaan/Mplus) - not run here (see method note).")
    out("")
    out("METHOD NOTE: an omnibus nested delta-CFI ladder (configural vs metric vs scalar")
    out("models) and the scalar/intercept rung need a true constrained multi-group")
    out("estimator (lavaan/Mplus), unavailable in this Python env. The per-loading")
    out("Wald above is the implemented partial-invariance alternative; it pinpoints")
    out("WHICH indicators differ rather than giving a single omnibus pass/fail.")

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"invariance_ladder_{grouping}.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    out(f"\nsaved -> {path}")


def main(arm="nothink", mode="source", **kwargs):
    if mode == "source":
        return main_source(arm=arm, **kwargs)
    if mode in {"mgnmg", "tenure"}:
        return main_ladder(grouping=mode, **kwargs)
    raise ValueError(f"unknown invariance mode: {mode}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["source", "mgnmg", "tenure"], default="source")
    ap.add_argument("--arm", choices=sorted(ARMS), default="nothink")
    ap.add_argument("--llm", default=None)
    ap.add_argument("--label", default=None)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    if args.mode == "source":
        main_source(
            arm=args.arm,
            llm=args.llm,
            label=args.label,
            out_dir=args.out_dir or "outputs/sem_results",
        )
    else:
        main_ladder(grouping=args.mode, out_dir=args.out_dir or "outputs/sem_results")
