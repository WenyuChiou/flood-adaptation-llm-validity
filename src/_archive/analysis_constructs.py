"""Construct-level analysis (LOCKED set, DESIGN_LOCKED.md sec 4-5, 2026-06-09).
TAG-parametrized: run on any model's itemwise CSV; when the demographic re-run lands
(fiwg12bD3) just change TAG. Read-only.

BODY metrics (per construct): Cronbach's alpha (human vs AI; coherence),
mean(SD) human vs AI + Cohen's d (level), between-household SD ratio + bootstrap 95% CI
(spread). SI: HTMT (discriminant), median(IQR) (skew robustness). AVE/CR + measurement
invariance come from the existing cfa/validity/invariance scripts (not duplicated here).
DROPPED entirely: ICC, CV-R^2, targeting recall (individual axis removed).

Usage:  python src/analysis_constructs.py [TAG]      (default fiwg12bD3; falls back if absent)
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, "src")
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import numpy as np, pandas as pd
import config
import figstyle as F
from sem_analysis import build_survey_dataset

CONS = ["SC", "PA", "TP", "CP", "SP"]
NAME = {"fiwg12bD3": "gemma4:12b+demo", "fiwg12b": "gemma4:12b(old)", "fiwllama": "llama3.1:8b",
        "fiwe4b": "gemma4:e4b", "fiwolmo": "olmo2:7b", "fiwq38": "qwen3:8b", "fiwq35": "qwen3.5:4b"}
INCOH = 0.60


def _csv_for(tag):
    for p in (f"outputs/llm_sem_data_{tag}_itemwise.csv",
              f"outputs/itemwise_full/llm_sem_data_{tag}_itemwise.csv"):
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"no CSV for tag {tag}")


def items(df, c):
    return [i for i in config.CONSTRUCT_ITEMS[c] if i in df.columns]


def comp(df, c):
    return df[items(df, c)].apply(pd.to_numeric, errors="coerce").mean(axis=1).dropna().values


def cron(df, c):
    X = df[items(df, c)].apply(pd.to_numeric, errors="coerce").dropna()
    k = X.shape[1]
    if k < 2 or X.shape[0] < 3:
        return float("nan")
    iv = X.var(0, ddof=1).sum(); tv = X.sum(1).var(ddof=1)
    return (k / (k - 1)) * (1 - iv / tv) if tv else float("nan")


def cohens_d(a, h):
    sp = np.sqrt((np.std(a, ddof=1) ** 2 + np.std(h, ddof=1) ** 2) / 2)
    return (np.mean(a) - np.mean(h)) / sp if sp else float("nan")


def boot_d(a, h, B=2000, seed=0):
    rng = np.random.RandomState(seed); na, nb = len(a), len(h)
    out = [cohens_d(a[rng.randint(0, na, na)], h[rng.randint(0, nb, nb)]) for _ in range(B)]
    return np.percentile(out, [2.5, 97.5])


def level_verdict(lo, hi, m=0.20):       # SESOI 3-way on Cohen's d
    if lo > m or hi < -m: return "diff"
    if -m < lo and hi < m: return "equiv"
    return "incon"


def spread_verdict(lo, hi, b=(0.90, 1.11)):   # SESOI 3-way on SD ratio
    if hi < b[0]: return "compress"
    if lo > b[1]: return "inflate"
    if b[0] < lo and hi < b[1]: return "equiv"
    return "incon"


def tier(a):   # conventional Cronbach alpha tiers (Nunnally; George & Mallery)
    if np.isnan(a): return "na"
    return "acc" if a >= .70 else "quest" if a >= .60 else "poor" if a >= .50 else "unacc"


def iqr(x):
    q1, q3 = np.percentile(x, [25, 75]); return q3 - q1


def htmt(df):
    cols = {c: items(df, c) for c in CONS}
    corr = df[[x for c in CONS for x in cols[c]]].apply(pd.to_numeric, errors="coerce").corr().abs()
    def mono(c):
        its = cols[c]; v = [corr.loc[a, b] for k, a in enumerate(its) for b in its[k + 1:]]
        return np.mean(v) if v else np.nan
    out = {}
    for i, ci in enumerate(CONS):
        for cj in CONS[i + 1:]:
            het = np.mean([corr.loc[a, b] for a in cols[ci] for b in cols[cj]])
            out[(ci, cj)] = het / np.sqrt(mono(ci) * mono(cj))
    return out


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "fiwg12bD3"
    try:
        csv = _csv_for(tag)
    except FileNotFoundError:
        tag = "fiwg12b"; csv = _csv_for(tag)
        print(f"[fallback] requested tag absent -> using {tag}")
    H = build_survey_dataset(grouping="mgnmg")
    A = pd.read_csv(csv)
    print(f"\n=== Construct-level analysis: {NAME.get(tag, tag)}  (n_human={len(H)}, n_AI={len(A)}) ===")

    # ---- TABLE 1 (descriptive, paper-ready): construct x {Human, AI} -> median, SD, alpha ----
    print("\nTABLE 1 (descriptive; goes in the paper):")
    print("%-22s %-6s %7s %6s %6s" % ("Construct", "Source", "Median", "SD", "alpha"))
    for c in CONS:
        h, a = comp(H, c), comp(A, c)
        print("%-22s %-6s %7.2f %6.2f %6.2f" % (F.CONSTRUCT_FULL[c].title(), "Human",
              np.median(h), np.std(h, ddof=1), cron(H, c)))
        print("%-22s %-6s %7.2f %6.2f %6.2f   (AI reliability: %s)" % ("", "AI",
              np.median(a), np.std(a, ddof=1), cron(A, c), tier(cron(A, c))))

    # ---- COMPARISON (inference; kept SEPARATE from the descriptive table) ----
    print("\nCOMPARISON (SESOI 3-way, bootstrap 95% CI, NO p-values):")
    print("%-22s %-22s %-7s %-20s %-8s" % ("Construct", "Cohen's d [95% CI]", "level",
          "SD ratio [95% CI]", "spread"))
    for c in CONS:
        h, a = comp(H, c), comp(A, c)
        d = cohens_d(a, h); dlo, dhi = boot_d(a, h)
        sr = np.std(a, ddof=1) / np.std(h, ddof=1)
        slo, shi = F.boot_ratio(a, h, lambda x: np.std(x, ddof=1))
        print("%-22s %+.2f [%+.2f, %+.2f]   %-7s %.2f [%.2f, %.2f]   %-8s"
              % (F.CONSTRUCT_FULL[c].title(), d, dlo, dhi, level_verdict(dlo, dhi),
                 sr, slo, shi, spread_verdict(slo, shi)))

    # ---- SI: mean (Cohen's d basis) + IQR (robust spread) ----
    print("\nSI mean + IQR (d basis + robust spread):")
    print("con  mean_h(IQR)    mean_AI(IQR)")
    for c in CONS:
        h, a = comp(H, c), comp(A, c)
        print("%-4s %.2f (%.2f)    %.2f (%.2f)" % (c, np.mean(h), iqr(h), np.mean(a), iqr(a)))

    # ---- SI: HTMT discriminant ----
    hh, ah = htmt(H), htmt(A)
    print("\nSI HTMT (discriminant; max + pairs>0.85):")
    print("  human: max=%.2f  pairs>0.85=%d/10" % (max(hh.values()), sum(v > 0.85 for v in hh.values())))
    print("  AI   : max=%.2f  pairs>0.85=%d/10" % (max(ah.values()), sum(v > 0.85 for v in ah.values())))
    print("\n(ICC / CV-R^2 / targeting recall intentionally NOT computed — individual axis dropped.)")


if __name__ == "__main__":
    main()
