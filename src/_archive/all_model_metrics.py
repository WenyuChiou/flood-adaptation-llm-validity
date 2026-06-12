"""Consolidated cross-model metric table: the LOCKED body cheap set computed
identically for every model from its itemwise-full CSV.
Per construct, per model: alpha(AI) | Cohen's d (vs human) | SD ratio | ICC(A,1).
Plus human baseline alpha/mean and the structural PLAC per model.
Read-only (no model calls).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, "src")
import numpy as np, pandas as pd
import config
from sem_analysis import build_survey_dataset

CONS = ["SC", "PA", "TP", "CP", "SP"]
MODELS = [  # (tag, display, vendor, main/SI)
    ("fiwllama", "llama3.1:8b",  "Meta",     "MAIN (anchor)"),
    ("fiwe4b",   "gemma4:e4b",   "Google",   "MAIN"),
    ("fiwolmo",  "olmo2:7b",     "AllenAI",  "MAIN"),
    ("fiwg12b",  "gemma4:12b",   "Google",   "MAIN"),
    ("fiwq38",   "qwen3:8b",     "Alibaba",  "SI"),
    ("fiwq35",   "qwen3.5:4b",   "Alibaba",  "SI"),
]
PLAC = {"fiwllama": 0.43, "fiwe4b": 0.41, "fiwolmo": 0.36,
        "fiwg12b": 0.43, "fiwq38": 0.37, "fiwq35": 0.32}
CSV = "outputs/itemwise_full/llm_sem_data_{tag}_itemwise.csv"


def comp(df, c):
    its = [i for i in config.CONSTRUCT_ITEMS[c] if i in df.columns]
    return df[its].mean(axis=1)


def cron(df, c):
    its = [i for i in config.CONSTRUCT_ITEMS[c] if i in df.columns]
    X = df[its].dropna(); k = X.shape[1]
    if k < 2 or X.shape[0] < 3:
        return float("nan")
    iv = X.var(0, ddof=1).sum(); tv = X.sum(1).var(ddof=1)
    return (k / (k - 1)) * (1 - iv / tv) if tv else float("nan")


def cohens_d(a, h):
    sp = np.sqrt((a.std(ddof=1) ** 2 + h.std(ddof=1) ** 2) / 2)
    return (a.mean() - h.mean()) / sp if sp else float("nan")


def icc_a1(x, y):
    M = np.column_stack([x, y]); n, k = M.shape
    g = M.mean(); row = M.mean(1); col = M.mean(0)
    SSR = k * ((row - g) ** 2).sum(); SSC = n * ((col - g) ** 2).sum()
    SSE = ((M - g) ** 2).sum() - SSR - SSC
    MSR = SSR / (n - 1); MSC = SSC / (k - 1); MSE = SSE / ((n - 1) * (k - 1))
    return (MSR - MSE) / (MSR + (k - 1) * MSE + k * (MSC - MSE) / n)


def human_keyed():
    H = build_survey_dataset(grouping="mgnmg")
    parts = []
    for g in H["group"].unique():
        Hg = H[H["group"] == g].reset_index(drop=True).copy()
        Hg["profile_id"] = np.arange(len(Hg)); Hg["group"] = g
        parts.append(Hg)
    return H, pd.concat(parts, ignore_index=True)


def main():
    H, Hk = human_keyed()
    print("HUMAN baseline:")
    print("  con   alpha  mean   sd")
    Hcomp = {}
    for c in CONS:
        cc = comp(H, c); Hcomp[c] = cc
        print("  %-4s  %.2f   %.2f   %.2f" % (c, cron(H, c), cc.mean(), cc.std(ddof=1)))
    hsd = {c: Hcomp[c].std(ddof=1) for c in CONS}

    # per-model blocks
    for tag, name, vend, role in MODELS:
        f = CSV.format(tag=tag)
        if not os.path.exists(f):
            print("\n### %s : MISSING CSV" % name); continue
        A = pd.read_csv(f)
        # matched (group, profile_id) for ICC
        Acomp_cols = {c + "_a": comp(A, c).values for c in CONS}
        Ac = pd.DataFrame({"group": A["group"], "profile_id": A["profile_id"], **Acomp_cols})
        Hc = pd.DataFrame({"group": Hk["group"], "profile_id": Hk["profile_id"],
                           **{c + "_h": comp(Hk, c).values for c in CONS}})
        M = Hc.merge(Ac, on=["group", "profile_id"], how="inner")
        print("\n### %-12s %-8s [%s]  (n=%d, PLAC=%.2f)" % (name, vend, role, len(A), PLAC[tag]))
        print("  con   alpha_AI  mean_AI  Cohen_d  SDratio  ICC    flag")
        for c in CONS:
            a = comp(A, c).dropna()
            aa = cron(A, c); d = cohens_d(a, Hcomp[c]); sr = a.std(ddof=1) / hsd[c]
            dd = M.dropna(subset=[c + "_h", c + "_a"])
            icc = icc_a1(dd[c + "_h"].values, dd[c + "_a"].values)
            flag = "INCOHERENT" if aa < 0.5 else ("low-coh" if aa < 0.6 else "")
            print("  %-4s  %+.2f     %.2f     %+.2f    %.2f     %+.2f  %s"
                  % (c, aa, a.mean(), d, sr, icc, flag))


if __name__ == "__main__":
    main()
