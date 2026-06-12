"""T3 — level-gap erasure figure + current per-construct distribution status.

Human survey shows MG<NMG level gaps on SC/PA (the equity signal); the
AI-generated households flatten them. Also prints the per-construct SD-ratio (LLM
pooled SD / survey pooled SD) across all available current runs to answer
"are the TP/CP/... distributions more ideal now?".
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root on sys.path (config / run_elicitation live there)
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
from sem_analysis import build_survey_dataset

CONS = ["SC", "PA", "TP", "CP", "SP"]
OUT = "outputs/tenure/figs"
os.makedirs(OUT, exist_ok=True)


def cscore(df, c):
    items = [i for i in config.CONSTRUCT_ITEMS[c] if i in df.columns]
    return df[items].apply(pd.to_numeric, errors="coerce").mean(axis=1)


def summarize(df):
    out = {}
    for c in CONS:
        s = cscore(df, c)
        g = df["group"]
        out[c] = {"MG": float(s[g == "MG"].mean()),
                  "NMG": float(s[g == "NMG"].mean()),
                  "gap": float(s[g == "NMG"].mean() - s[g == "MG"].mean()),
                  "sd": float(s.std(ddof=1))}
    return out


H = summarize(build_survey_dataset(grouping="mgnmg"))
print("=== HUMAN survey: construct mean by group, NMG-MG gap, pooled SD ===")
for c in CONS:
    print(f"  {c}: MG={H[c]['MG']:.2f}  NMG={H[c]['NMG']:.2f}  "
          f"gap(NMG-MG)={H[c]['gap']:+.2f}  SD={H[c]['sd']:.2f}")

# All available LLM runs (canonical 30/grp first, then ser- pilots 10/grp)
files = {
    "qwen2.5-7b":  "outputs/llm_sem_data_qwen2.5-7b.csv",
    "gemma3-4b":   "outputs/llm_sem_data_gemma3-4b.csv",
    "llama3":      "outputs/llm_sem_data_llama3-latest.csv",
    "gemma3-12b*": "outputs/llm_sem_data_ser-gemma3-12b.csv",
    "gemma4-e4b*": "outputs/llm_sem_data_ser-gemma4-e4b.csv",
}
L = {m: summarize(pd.read_csv(f)) for m, f in files.items() if os.path.exists(f)}

print("\n=== SD-RATIO (LLM pooled SD / survey pooled SD) — 1.0=human, target 0.6-0.8 ===")
print("  (* = 10/group English SD pilot; others = 30/group de-circularized MG/NMG run)")
print("  construct" + "".join(f"{m:>13}" for m in L))
for c in CONS:
    print(f"  {c:9}" + "".join(f"{L[m][c]['sd'] / H[c]['sd']:>13.2f}" for m in L))

# T3 figure: NMG-MG gap, human vs the 3 canonical 30/group LLM runs
canon = [m for m in ["qwen2.5-7b", "gemma3-4b", "llama3"] if m in L]
series = {"Human survey": [H[c]["gap"] for c in CONS]}
for m in canon:
    series[m] = [L[m][c]["gap"] for c in CONS]

fig, ax = plt.subplots(figsize=(10, 5.4))
x = np.arange(len(CONS))
w = 0.8 / len(series)
colors = ["#111111", "#2c7fb8", "#41b6c4", "#d95f0e"]
for j, (name, vals) in enumerate(series.items()):
    ax.bar(x + (j - (len(series) - 1) / 2) * w, vals, w, label=name,
           color=colors[j % len(colors)])
ax.axhline(0, color="black", lw=0.8)
ax.set_xticks(x)
ax.set_xticklabels(CONS)
ax.set_ylabel("NMG − MG construct-mean gap (Likert points)")
ax.set_title("Level-gap erasure: the human survey shows real MG<NMG gaps on SC & PA "
             "(the equity signal);\nde-circularized AI-generated households flatten them toward zero")
ax.legend(ncol=4, fontsize=8, loc="upper right")
plt.tight_layout()
fig.savefig(os.path.join(OUT, "fig4_level_erasure.png"), dpi=150)
print("\nsaved", os.path.join(OUT, "fig4_level_erasure.png"))
