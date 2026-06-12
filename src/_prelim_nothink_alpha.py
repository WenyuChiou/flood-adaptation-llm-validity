"""SCRATCH: Cronbach alpha think vs no-think (score-only), SINGLE run (design lock:
alpha on ONE representative run; run-averaging inflates alpha). Tests whether the
sec-4.1 measurement finding (SC/SP do not cohere; PA/TP/CP do) survives removing the
think channel. nothink is partial (MG full, NMG ~73%). Delete after run finishes.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import numpy as np, pandas as pd
import config
from floodllm.reliability import CONS, cronbach, items_run1
from sem_analysis import build_survey_dataset


def alpha_table(data, label):
    print(f"\n--- {label} ---")
    print("%-5s %8s %8s %8s %10s" % ("con", "ALL", "MG", "NMG", "k / nAll"))
    out = {}
    for c in CONS:
        a_all = cronbach(data[c]["ALL"])
        a_mg = cronbach(data[c]["MG"])
        a_nmg = cronbach(data[c]["NMG"])
        out[c] = a_all
        k = len(config.CONSTRUCT_ITEMS[c])
        n = len(data[c]["ALL"])
        f = lambda a: "  n/a" if np.isnan(a) else f"{a:5.2f}"
        print("%-5s %8s %8s %8s %10s" % (c, f(a_all), f(a_mg), f(a_nmg), f"{k} / {n}"))
    return out


H = build_survey_dataset(grouping="mgnmg")
hd = {c: {"ALL": [], "MG": [], "NMG": []} for c in CONS}
for _, row in H.iterrows():
    g = row["group"]
    for c in CONS:
        cols = [i for i in config.CONSTRUCT_ITEMS[c] if i in H.columns]
        vals = pd.to_numeric(pd.Series([row[i] for i in cols]), errors="coerce").values
        if len(vals) == len(config.CONSTRUCT_ITEMS[c]) and not np.isnan(vals).any():
            hd[c]["ALL"].append(vals)
            if g in ("MG", "NMG"):
                hd[c][g].append(vals)
ha = alpha_table(hd, "HUMAN (n=937)")

td = items_run1("outputs/llm_checkpoint_fiwg12bD3_itemwise.jsonl")
nd = items_run1("outputs/llm_checkpoint_fiwg12bD3_itemwise_nothink.jsonl")
ta = alpha_table(td, "THINK  run1  (think-then-score)")
na = alpha_table(nd, "NOTHINK run1 (score-only)  [MG full, NMG ~73%]")

print("\n=== sec-4.1 verdict: does the construct cohere (alpha >= .60)? ===")
print("%-5s %10s %10s %10s" % ("con", "human", "think", "nothink"))
for c in CONS:
    mk = lambda a: ("  n/a" if np.isnan(a) else f"{a:.2f}{'' if a >= .60 else '  FAIL'}")
    print("%-5s %10s %10s %10s" % (c, mk(ha[c]), mk(ta[c]), mk(na[c])))
print("(FAIL = below .60 -> construct does not cohere -> excluded from structural comparison)")
