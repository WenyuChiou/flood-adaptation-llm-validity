"""Fidelity decision-rule scan.

The legacy script lived in analysis/fidelity_scan.py and defaulted to stale e4b
artifacts. This package version keeps the same computations but routes the LLM
SEM data through floodllm.paths.ARMS.
"""

import argparse

import numpy as np
import pandas as pd
from scipy.stats import norm

from floodllm import config
from floodllm.datasets import build_survey_dataset, load_llm_dataset
from floodllm.paths import ARMS

CONS = ["SC", "PA", "TP", "CP", "SP"]
NB = 2000
SESOI_D, SPREAD_BAND, SESOI_DB, SESOI_EQ = 0.20, (0.90, 1.11), 0.10, 0.15


def comp(df):
    return pd.DataFrame({
        c: df[[i for i in config.CONSTRUCT_ITEMS[c] if i in df.columns]].mean(axis=1)
        for c in CONS
    })


def cls_band(lo, hi, lob, hib):
    if lo > hib or hi < lob:
        return "DIFFERENT"
    if lo >= lob and hi <= hib:
        return "EQUIVALENT"
    return "INCONCLUSIVE"


def cls_sym(lo, hi, d):
    return cls_band(lo, hi, -d, d)


def cohend(a, b):
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return (b.mean() - a.mean()) / sp if sp > 0 else 0.0


def se_from(est, p):
    p = max(min(float(p), 1 - 1e-12), 1e-12)
    z = abs(norm.ppf(p / 2))
    return abs(est) / z if z > 0 else 0.0


def dg(hN, hM, lN, lM):
    return (lM.mean() - hM.mean()) - (lN.mean() - hN.mean())


def main(arm="nothink", llm=None):
    cfg = ARMS[arm]
    llm = llm or cfg["singlerun_csv"]
    label = cfg["singlerun_tag"]
    rng = np.random.RandomState(7)

    h = build_survey_dataset(grouping="mgnmg")
    hc = comp(h)
    hg = h["group"].values
    l = load_llm_dataset(llm)
    lc = comp(l)
    lg = l["group"].values
    print("### MODEL: %s   (llm=%s)" % (label, llm))

    print("=" * 80)
    print("A. LEVEL (L1a) - Cohen's d (AI-human, pooled SD), SESOI +/-%.2f" % SESOI_D)
    print("=" * 80)
    print(f"{'con':4}{'mean_h':>8}{'mean_l':>8}{'d':>7}{'d_lo':>7}{'d_hi':>7}  verdict")
    for c in CONS:
        a = hc[c].dropna().values
        b = lc[c].dropna().values
        d = cohend(a, b)
        bs = [
            cohend(a[rng.randint(0, len(a), len(a))], b[rng.randint(0, len(b), len(b))])
            for _ in range(NB)
        ]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        print(f"{c:4}{a.mean():8.2f}{b.mean():8.2f}{d:7.2f}{lo:7.2f}{hi:7.2f}  {cls_sym(lo, hi, SESOI_D)}")

    print()
    print("=" * 80)
    print("B. SPREAD (L1b) - SD ratio (AI/human), equivalence band [%.2f,%.2f]" % SPREAD_BAND)
    print("=" * 80)
    print(f"{'con':4}{'sd_h':>8}{'sd_l':>8}{'ratio':>7}{'r_lo':>7}{'r_hi':>7}  verdict")
    for c in CONS:
        a = hc[c].dropna().values
        b = lc[c].dropna().values
        ratio = b.std(ddof=1) / a.std(ddof=1)
        bs = []
        for _ in range(NB):
            ra = a[rng.randint(0, len(a), len(a))]
            rb = b[rng.randint(0, len(b), len(b))]
            sa = ra.std(ddof=1)
            bs.append(rb.std(ddof=1) / sa if sa > 0 else np.nan)
        lo, hi = np.nanpercentile(bs, [2.5, 97.5])
        v = cls_band(lo, hi, *SPREAD_BAND)
        if v == "DIFFERENT":
            v = "DIFFERENT(compressed)" if hi < SPREAD_BAND[0] else "DIFFERENT(expanded)"
        print(f"{c:4}{a.std(ddof=1):8.2f}{b.std(ddof=1):8.2f}{ratio:7.2f}{lo:7.2f}{hi:7.2f}  {v}")

    print()
    print("=" * 80)
    print("C. STRUCTURE (L4) - delta-beta = AI-human (analytic CI), SESOI +/-%.2f" % SESOI_DB)
    print("=" * 80)
    # Figure3 model (single source of truth): the 9-path SC/PA->TP/CP/SP->FI standardized
    # betas + p come from the SAME provider the structure figure/T4.3 use -- no more FE/
    # MG_dummy sem_paths CSVs, so the verdicts cannot drift from the figure again.
    # Lazy import: keeps fidelity's module import light (compute_structure pulls semopy)
    # and avoids import-order coupling with stats_providers.
    from floodllm.analysis.stats_providers import compute_structure_runs
    st = compute_structure_runs(arm)   # median across 10 runs (matches T4.3 + the §4.3 figures)
    rows = []
    for r in st.itertuples(index=False):
        if np.isnan(r.human_beta) or np.isnan(r.ai_beta):
            # a path the pooled model failed to estimate: surface it loudly, never as a
            # silent nan delta-beta. (Not reachable with the current 9-path model.)
            rows.append((r.path, r.human_beta, r.ai_beta, float("nan"),
                         float("nan"), float("nan"), "MISSING(not estimated)"))
            continue
        sed = np.sqrt(se_from(r.human_beta, r.human_p) ** 2 + se_from(r.ai_beta, r.ai_p) ** 2)
        db = r.ai_beta - r.human_beta
        lo, hi = db - 1.96 * sed, db + 1.96 * sed
        v = cls_sym(lo, hi, SESOI_DB)
        if v == "DIFFERENT" and r.human_beta * r.ai_beta < 0:
            v = "DIFFERENT(reversed)"
        rows.append((r.path, r.human_beta, r.ai_beta, db, lo, hi, v))
    rows.sort(key=lambda x: -abs(x[3]))
    print(f"{'path':12}{'b_h':>7}{'b_e':>7}{'db':>7}{'lo':>7}{'hi':>7}  verdict")
    for p, bh, be, db, lo, hi, v in rows:
        print(f"{p:12}{bh:7.2f}{be:7.2f}{db:7.2f}{lo:7.2f}{hi:7.2f}  {v}")

    print()
    print("=" * 80)
    print("D. EQUITY (delta-gap) - (AI-human)_MG - (AI-human)_NMG, SESOI +/-%.2f" % SESOI_EQ)
    print("=" * 80)
    print(f"{'con':4}{'dgap':>8}{'lo':>7}{'hi':>7}  verdict")
    for c in CONS:
        hN = hc[c][hg == "NMG"].dropna().values
        hM = hc[c][hg == "MG"].dropna().values
        lN = lc[c][lg == "NMG"].dropna().values
        lM = lc[c][lg == "MG"].dropna().values
        val = dg(hN, hM, lN, lM)
        bs = [
            dg(
                hN[rng.randint(0, len(hN), len(hN))],
                hM[rng.randint(0, len(hM), len(hM))],
                lN[rng.randint(0, len(lN), len(lN))],
                lM[rng.randint(0, len(lM), len(lM))],
            )
            for _ in range(NB)
        ]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        print(f"{c:4}{val:8.2f}{lo:7.2f}{hi:7.2f}  {cls_sym(lo, hi, SESOI_EQ)}")

    print()
    print("NB: PROPOSED SESOIs (pending sign-off). model=%s. NB=%d, seed=7." % (label, NB))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=sorted(ARMS), default="nothink")
    ap.add_argument("--llm", default=None)
    args = ap.parse_args()
    main(arm=args.arm, llm=args.llm)
