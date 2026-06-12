# =============================================================
# cfa_fit.py
# Measurement-model fit + reliability/validity for the CFA-purified
# constructs (CFI / TLI / RMSEA + Cronbach's alpha + AVE), reported
# POOLED and per group (MG / NMG). Required by the reviewer checklist
# (SCOPE_VALIDATION.md §2). Survey by default; --data <csv> for an LLM run.
#
# Usage:  python cfa_fit.py
#         python cfa_fit.py --data outputs/llm_sem_data_gemma3-4b.csv --label gemma3-4b
# =============================================================
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root on sys.path (config / run_elicitation live there)
import argparse

import numpy as np
import pandas as pd
from semopy import Model, calc_stats

import config
from sem_analysis import (build_survey_dataset, build_measurement_desc,
                          LATENTS, load_llm_dataset)

KEY_STATS = ["DoF", "chi2", "chi2 p-value", "CFI", "TLI", "RMSEA", "GFI", "AGFI", "NFI"]


def cronbach_alpha(df, items):
    cols = [c for c in items if c in df.columns]
    x = df[cols].apply(pd.to_numeric, errors="coerce").dropna()
    k = x.shape[1]
    if k < 2 or len(x) < 3:
        return np.nan
    item_var = x.var(axis=0, ddof=1).sum()
    total_var = x.sum(axis=1).var(ddof=1)
    return float((k / (k - 1)) * (1 - item_var / total_var)) if total_var > 0 else np.nan


def _construct_loadings(model):
    """{latent: [std loading, ...]} — robust to semopy reporting loadings with
    op '~' or '=~' and the latent on either side."""
    ins = model.inspect(std_est=True)
    std_col = next((c for c in ins.columns
                    if c.lower().startswith("est. std") or c.lower() == "est_std"), None)
    out = {lat: [] for lat in LATENTS}
    for _, r in ins.iterrows():
        if r["op"] not in ("~", "=~"):
            continue
        lat = r["rval"] if r["rval"] in LATENTS else (r["lval"] if r["lval"] in LATENTS else None)
        item = r["lval"] if lat == r["rval"] else r["rval"]
        if lat is None or item not in config.CONSTRUCT_ITEMS.get(lat, []):
            continue
        v = pd.to_numeric(r[std_col], errors="coerce") if std_col else np.nan
        if pd.notna(v):
            out[lat].append(float(v))
    return out


def fit_one(df, label):
    print(f"\n=== Measurement model (CFA-purified) — {label}  (n={len(df)}) ===")
    desc = build_measurement_desc()
    m = Model(desc)
    try:
        m.fit(df)
    except Exception as e:                                  # noqa: BLE001
        print(f"  [error] CFA fit failed: {e}")
        return
    try:
        stats = calc_stats(m)
        for s in KEY_STATS:
            if s in stats.columns:
                print(f"  {s:14}: {float(stats[s].values[0]):.4f}")
    except Exception as e:                                  # noqa: BLE001
        print(f"  [warn] calc_stats failed: {e}")
    loads = _construct_loadings(m)
    print(f"  {'construct':10}{'n_items':>8}{'alpha':>8}{'AVE':>8}   (AVE>=.50, alpha>=.7 good)")
    for lat in LATENTS:
        items = config.CONSTRUCT_ITEMS[lat]
        a = cronbach_alpha(df, items)
        ll = loads.get(lat, [])
        ave = float(np.mean([v ** 2 for v in ll])) if ll else float("nan")
        print(f"  {lat:10}{len(items):>8}{a:>8.3f}{ave:>8.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, help="LLM sem-data CSV (default: survey)")
    ap.add_argument("--label", default="survey")
    ap.add_argument("--grouping", choices=["mgnmg", "tenure"], default="mgnmg",
                    help="survey grouping: mgnmg (default, MG/NMG) or tenure "
                         "(RENTER/OWNER from Q5). Ignored for --data (LLM runs "
                         "carry their own group column).")
    args = ap.parse_args()
    # tenure parallel uses RENTER/OWNER; default keeps config.GROUPS (MG/NMG).
    groups = config.TENURE_GROUPS if args.grouping == "tenure" else config.GROUPS
    if args.data:
        df = load_llm_dataset(args.data)
    else:
        df = build_survey_dataset(grouping=args.grouping)
    fit_one(df, f"{args.label} / POOLED")
    if "group" in df.columns:
        for g in groups:
            sub = df[df["group"] == g]
            if len(sub) >= 30:
                fit_one(sub, f"{args.label} / {g}")


if __name__ == "__main__":
    main()
