"""Human survey reliability REFERENCE (cross-check against AMOS later).
Per construct: Cronbach alpha + composite reliability (CR) + average variance
extracted (AVE), for Full / MG / NMG. CR & AVE from a joint 5-factor CFA
(semopy, standardized loadings); alpha from the standard formula. Items =
config.CONSTRUCT_ITEMS (no reverse-coding applied -- matches the pipeline; flag
if AMOS reverse-scores any item).

  CR  = (sum lambda)^2 / [ (sum lambda)^2 + sum(1 - lambda^2) ]
  AVE = mean(lambda^2)          (lambda = standardized loading)

Run:  python src/human_reliability.py
"""
import os, sys
sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import numpy as np
import pandas as pd
from semopy import Model
import config
from sem_analysis import build_survey_dataset

CONS = ["SC", "PA", "TP", "CP", "SP"]
FULL = {"SC": "social capital", "PA": "place attachment", "TP": "threat perception",
        "CP": "coping perception", "SP": "stakeholder perception"}
ITEMS = {c: config.CONSTRUCT_ITEMS[c] for c in CONS}
ALL_ITEMS = [i for c in CONS for i in ITEMS[c]]


def cronbach(M):
    M = np.asarray(M, float)
    if M.ndim != 2 or M.shape[0] < 5 or M.shape[1] < 2:
        return np.nan
    k = M.shape[1]
    iv = M.var(axis=0, ddof=1).sum()
    tv = M.sum(axis=1).var(ddof=1)
    return np.nan if tv == 0 else (k / (k - 1)) * (1 - iv / tv)


def cfa_cr_ave(df):
    cols = [c for c in ALL_ITEMS if c in df.columns]
    sub = df[cols].apply(pd.to_numeric, errors="coerce").dropna()
    desc = "\n".join(f"{c} =~ {' + '.join([i for i in ITEMS[c] if i in cols])}" for c in CONS)
    m = Model(desc)
    m.fit(sub)
    ins = m.inspect(std_est=True)
    scol = next((c for c in ["Est. Std", "Estimate Std", "est_std"] if c in ins.columns), None)
    # semopy stores measurement loadings as  item ~ factor  (op "~", factor in rval)
    load = ins[ins["op"] == "~"]
    out = {}
    for c in CONS:
        sel = load[(load["rval"] == c) | (load["lval"] == c)]
        lam = pd.to_numeric(sel[scol], errors="coerce").dropna().values
        if len(lam) == 0:
            out[c] = (np.nan, np.nan)
            continue
        sl, s2, err = lam.sum(), (lam ** 2).sum(), (1 - lam ** 2).sum()
        cr = sl ** 2 / (sl ** 2 + err)
        ave = s2 / len(lam)
        out[c] = (cr, ave)
    return out, len(sub)


def alpha_by(df):
    out = {}
    for c in CONS:
        cols = [i for i in ITEMS[c] if i in df.columns]
        M = df[cols].apply(pd.to_numeric, errors="coerce").dropna().values
        out[c] = cronbach(M)
    return out


def main():
    H = build_survey_dataset(grouping="mgnmg")
    groups = {"Full": H, "MG": H[H["group"] == "MG"], "NMG": H[H["group"] == "NMG"]}

    print("HUMAN survey reliability reference (cross-check vs AMOS)\n")
    for gname, gdf in groups.items():
        a = alpha_by(gdf)
        cra, n = cfa_cr_ave(gdf)
        print(f"=== {gname} (n={n}) ===")
        print("%-24s %4s %7s %7s %7s" % ("construct", "k", "alpha", "CR", "AVE"))
        for c in CONS:
            cr, ave = cra[c]
            k = len([i for i in ITEMS[c] if i in gdf.columns])
            print("%-24s %4d %7.3f %7.3f %7.3f"
                  % (FULL[c], k, a[c], cr, ave))
        print()
    print("thresholds: alpha & CR >= .70 (acceptable; .60 marginal),  AVE >= .50")
    print("note: items taken raw from config.CONSTRUCT_ITEMS; if AMOS reverse-scores")
    print("any item, re-run with that item flipped before comparing.")


if __name__ == "__main__":
    main()
