"""P0-4 — measurement-invariance ladder: HUMAN vs LLM (the venue gate).

Stacks the human survey + one LLM run as two 'source' groups and tests whether
the PMT/PADM constructs are measured equivalently across the human↔AI-household
boundary:
  * CONFIGURAL — the same CFA-purified model fit per source; good fit both => same structure.
  * METRIC — per-loading cross-source Wald on UNSTANDARDIZED loadings (marker fixed=1
    excluded), using the REAL inspect() Std.Err (not SE recovered from rounded p),
    with a Bonferroni guard.

Pilot LLM n is small (≈60) → run on the FULL-SAMPLE LLM data for the real result.
Usage: python invariance_human_vs_llm.py --llm outputs/.../llm_sem_data_full-gemma4-e4b.csv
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
from sem_analysis import build_survey_dataset, build_measurement_desc, load_llm_dataset, LATENTS


def _fit(df):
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


def _fitstats(m):
    try:
        s = calc_stats(m)
        return {k: float(s[k].values[0]) for k in ("CFI", "RMSEA") if k in s.columns}
    except Exception:                                        # noqa: BLE001
        return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", required=True, help="LLM sem-data CSV")
    ap.add_argument("--label", default=None)
    ap.add_argument("--out-dir", default="outputs/llm_runs/t1_roster")
    a = ap.parse_args()
    lab = a.label or os.path.basename(a.llm).replace("llm_sem_data_", "").replace(".csv", "")

    H = build_survey_dataset(grouping="mgnmg")
    L = load_llm_dataset(a.llm)
    src = {"HUMAN": H, "LLM": L}
    fits, load, lines = {}, {}, []

    def out(s=""):
        try:
            print(s)
        except UnicodeEncodeError:                           # Windows cp950 console
            print(s.encode("ascii", "replace").decode("ascii"))
        lines.append(s)                                      # file is utf-8, keeps originals

    out(f"=== MEASUREMENT INVARIANCE — HUMAN vs LLM ({lab}) ===")
    out(f"n: HUMAN={len(H)}  LLM={len(L)}" + ("   ⚠️ small LLM n — interpret with care" if len(L) < 150 else ""))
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

    out("[METRIC] per-loading cross-source Wald (unstandardized λ; marker fixed=1):")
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
        f"Bonferroni α={thr:.4f}: "
        + (f"{len(bonf)} non-invariant ({', '.join(bonf)})" if bonf
           else "0 survive -> metric invariance across human↔LLM SUPPORTED"))
    out("  (metric NON-invariance across the human↔LLM boundary = a clean RQ result: "
        "the AI-generated households' constructs are not measured on the same scale as the human ones.)")

    os.makedirs(a.out_dir, exist_ok=True)
    path = os.path.join(a.out_dir, f"invariance_human_vs_{lab}.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    out(f"\nsaved -> {path}")


if __name__ == "__main__":
    main()
