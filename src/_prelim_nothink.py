"""SCRATCH preliminary: think vs no-think (score-only) level bias + variance compression.
Reads the partial nothink checkpoint (run while ~77% complete). Means pooled over all
records (unbiased); SD reported pooled (same treatment both arms -> fair think-vs-nothink
comparison; the locked single-run SD goes in the final). Delete after the run finishes.
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import numpy as np, pandas as pd
import config
from sem_analysis import build_survey_dataset

CONS = ["SC", "PA", "TP", "CP", "SP"]


def composites(cp_path):
    recs = {c: [] for c in CONS}
    n = 0
    with open(cp_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            ratings = r.get("ratings", {})
            g = r.get("group")
            n += 1
            for c in CONS:
                got = ratings.get(c, {})
                vals = [got[col] for col in config.CONSTRUCT_ITEMS[c] if col in got]
                if len(vals) == len(config.CONSTRUCT_ITEMS[c]):
                    recs[c].append((g, float(np.mean(vals))))
    return recs, n


def summarize(recs, label):
    print(f"\n--- {label} ---")
    print("%-5s %14s %8s %8s %7s" % ("con", "overall m(SD)", "MG m", "NMG m", "n"))
    out = {}
    for c in CONS:
        arr = recs[c]
        if not arr:
            print("%-5s   (none)" % c)
            continue
        vals = np.array([v for _, v in arr])
        mg = np.array([v for g, v in arr if g == "MG"])
        nmg = np.array([v for g, v in arr if g == "NMG"])
        m, sd = vals.mean(), vals.std(ddof=1)
        out[c] = (m, sd, mg.mean() if len(mg) else np.nan, nmg.mean() if len(nmg) else np.nan)
        print("%-5s   %5.2f (%4.2f) %8.2f %8.2f %7d" % (c, m, sd, out[c][2], out[c][3], len(vals)))
    return out


H = build_survey_dataset(grouping="mgnmg")
g_all = H["group"]
hsum = {}
print("=== HUMAN (n=937) ===")
print("%-5s %14s %8s %8s" % ("con", "overall m(SD)", "MG m", "NMG m"))
for c in CONS:
    v = H[[i for i in config.CONSTRUCT_ITEMS[c] if i in H.columns]].apply(pd.to_numeric, errors="coerce").mean(1)
    v = v.dropna()
    g = g_all.loc[v.index]
    hsum[c] = (v.mean(), v.std(ddof=1), v[g == "MG"].mean(), v[g == "NMG"].mean())
    print("%-5s   %5.2f (%4.2f) %8.2f %8.2f" % (c, hsum[c][0], hsum[c][1], hsum[c][2], hsum[c][3]))

tr, tn = composites("outputs/llm_checkpoint_fiwg12bD3_itemwise.jsonl")
nr, nn = composites("outputs/llm_checkpoint_fiwg12bD3_itemwise_nothink.jsonl")
print(f"\nthink records={tn} (full)   nothink records={nn} (~{100*nn/2811:.0f}% of 2811)")
tsum = summarize(tr, "THINK  (gemma 12b, think-then-score)  pooled all runs")
nsum = summarize(nr, "NOTHINK (gemma 12b, score-only)  pooled all runs  [PARTIAL]")

print("\n=== LEVEL BIAS vs HUMAN  (AI mean - human mean ; SDratio = AI_SD/human_SD) ===")
print("%-5s %18s %18s %9s" % ("con", "THINK  Δ (SDratio)", "NOTHINK Δ (SDratio)", "human m"))
for c in CONS:
    hm, hsd = hsum[c][0], hsum[c][1]
    print("%-5s   %+6.2f (%.2f)        %+6.2f (%.2f)      %6.2f"
          % (c, tsum[c][0] - hm, tsum[c][1] / hsd, nsum[c][0] - hm, nsum[c][1] / hsd, hm))

print("\n=== MG/NMG WITHIN-GROUP for CP (the equity-critical construct) ===")
print("%-9s %8s %8s %8s" % ("arm", "MG m", "NMG m", "MG-NMG"))
for lab, s in [("human", hsum), ("think", tsum), ("nothink", nsum)]:
    cp = s["CP"]
    print("%-9s %8.2f %8.2f %+8.2f" % (lab, cp[2], cp[3], cp[2] - cp[3]))
