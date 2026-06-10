"""AI-side CFA measurement-model battery for the SM (sec 4.1).

QUESTION: can the measurement from the AI-generated households REFLECT each PMT/PADM
construct? Reports, per construct, the SAME battery the survey study used (its Text S2):
  - factor loadings        (>= .40)              item belongs to its construct
  - reliability            (Cronbach alpha + composite reliability CR; >= .60)
  - AVE (convergent val.)  (>= .50)              construct explains >half its items' variance
  - HTMT (discriminant)    (<  .85)              constructs stay distinct from each other

HUMAN column for the SM table is REUSED from the survey study's own Tables S2/S3 (not
recomputed here). This script outputs the AI side only.

RELIABILITY HONESTY: run-averaging inflates reliability / AVE / loadings, so feed a
SINGLE-RUN itemwise CSV. fiwg12b is single-run (n_runs_used == 1). For the runs=3 D3
anchor, fit the SEM + run this PER-RUN (one run at a time), never on the run-averaged CSV.

Usage:  python src/cfa_ai.py [TAG]      (default fiwg12b)
needs:  outputs/sem_paths_<TAG>.csv (loadings) + the itemwise CSV (alpha, HTMT)
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, "src")
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import numpy as np, pandas as pd
import config

CONS = ["SC", "PA", "TP", "CP", "SP"]
NM = {"SC": "social capital", "PA": "place attachment", "TP": "threat appraisal",
      "CP": "coping appraisal", "SP": "institutional trust"}
NAME = {"fiwg12b": "gemma4:12b", "fiwg12bD3": "gemma4:12b+demo", "fiwllama": "llama3.1:8b",
        "fiwe4b": "gemma4:e4b", "fiwolmo": "olmo2:7b", "fiwq38": "qwen3:8b", "fiwq35": "qwen3.5:4b"}
TAG = sys.argv[1] if len(sys.argv) > 1 else "fiwg12b"
TH = dict(load=0.40, rel=0.60, ave=0.50, htmt=0.85)   # survey-study Text S2 thresholds


def _csv_for(tag):
    for p in (f"outputs/llm_sem_data_{tag}_itemwise.csv",
              f"outputs/itemwise_full/llm_sem_data_{tag}_itemwise.csv"):
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"no itemwise CSV for {tag}")


def loadings(tag):
    """Standardized factor loadings per construct from the POOLED CFA/SEM fit."""
    d = pd.read_csv(f"outputs/sem_paths_{tag}.csv")
    d = d[(d["kind"] == "loading") & (d["group"] == "POOLED")]
    out = {c: [] for c in CONS}
    for _, r in d.iterrows():
        if r["rval"] in out:                         # lval = item, rval = construct
            out[r["rval"]].append(float(r["est_std"]))
    return out


def ave_cr(lam):
    lam = np.array([x for x in lam if not np.isnan(x)])
    s = lam.sum()
    ave = float(np.mean(lam ** 2))
    cr = float(s ** 2 / (s ** 2 + np.sum(1 - lam ** 2)))
    return ave, cr


def alpha(df, c):
    its = [i for i in config.CONSTRUCT_ITEMS[c] if i in df.columns]
    X = df[its].apply(pd.to_numeric, errors="coerce").dropna()
    k = X.shape[1]
    if k < 2 or X.shape[0] < 3:
        return float("nan")
    iv = X.var(0, ddof=1).sum(); tv = X.sum(1).var(ddof=1)
    return (k / (k - 1)) * (1 - iv / tv) if tv else float("nan")


def htmt(df):
    cols = {c: [i for i in config.CONSTRUCT_ITEMS[c] if i in df.columns] for c in CONS}
    cor = df[[x for c in CONS for x in cols[c]]].apply(pd.to_numeric, errors="coerce").corr().abs()

    def mono(c):
        v = [cor.loc[a, b] for k, a in enumerate(cols[c]) for b in cols[c][k + 1:]]
        return np.mean(v) if v else np.nan
    mx, bad = 0.0, []
    for i, ci in enumerate(CONS):
        for cj in CONS[i + 1:]:
            het = np.mean([cor.loc[a, b] for a in cols[ci] for b in cols[cj]])
            h = het / np.sqrt(mono(ci) * mono(cj))
            mx = max(mx, h)
            if h > TH["htmt"]:
                bad.append(f"{ci}-{cj}={h:.2f}")
    return mx, bad


def main():
    A = pd.read_csv(_csv_for(TAG))
    L = loadings(TAG)
    if "n_runs_used" in A.columns and not (A["n_runs_used"] == 1).all():
        print("[WARN] this CSV is RUN-AVERAGED -> reliability / AVE / loadings inflated. "
              "Feed a single-run CSV for an honest measurement model.")
    print(f"\nAI CFA measurement battery -- {NAME.get(TAG, TAG)}  (n={len(A)})")
    print("Q: can the AI-generated household's measurement REFLECT each construct?")
    print("thresholds (survey study Text S2): loading>=.40 | reliability>=.60 | AVE>=.50 | HTMT<.85")
    print("%-20s %9s %7s %6s %6s   %s" % ("construct", "load_min", "alpha", "CR", "AVE", "verdict"))
    for c in CONS:
        if not L[c]:                                  # SEM fit produced no loadings for this construct
            print("%-20s %9s %7s %6s %6s   %s" % (NM[c], "n/a", "n/a", "n/a", "n/a", "FAILS: no loadings"))
            continue
        ave, cr = ave_cr(L[c]); a = alpha(A, c); lmin = min(L[c])
        fails = []
        if lmin < TH["load"]: fails.append("loading")
        if a < TH["rel"] or cr < TH["rel"]: fails.append("reliability")   # report uses BOTH alpha + CR
        if ave < TH["ave"]: fails.append("AVE")
        v = "reflects construct" if not fails else "FAILS: " + ",".join(fails)
        print("%-20s %9.2f %7.2f %6.2f %6.2f   %s" % (NM[c], lmin, a, cr, ave, v))
    mx, bad = htmt(A)
    print("\nHTMT (discriminant <.85): max=%.2f  %s"
          % (mx, "all distinct" if not bad else "NOT distinct -> " + ", ".join(bad)))
    print("\n(SM table HUMAN column: reuse the survey study Tables S2/S3 -- not recomputed.)")


if __name__ == "__main__":
    main()
