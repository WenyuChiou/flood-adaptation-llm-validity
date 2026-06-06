"""Visual summary of the CURRENT e4b full-sample PREVIEW (mid-run, n~518, NMG partial).

Four panels = the four headline layers, all PRELIMINARY pending full 937 + phi4:
  A. L1 variance compression (LLM SD / human SD per construct)
  B. L4 structural paths: human vs e4b standardized beta (reversals flagged red)
  C. L3 person-level agreement (ICC; % of reliability-adjusted ceiling)
  D. Run1-vs-run2 path stability (systematic, not stochastic noise)

Run from repo root:  python src/make_e4b_preview_figs.py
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
from sem_analysis import build_survey_dataset, load_llm_dataset

PREV = "outputs/e4b_fullsample_preview"
OUT = os.path.join(PREV, "figs")
os.makedirs(OUT, exist_ok=True)
CONS = ["SC", "PA", "TP", "CP", "SP"]


def composites(df):
    d = {}
    for c in CONS:
        it = [i for i in config.CONSTRUCT_ITEMS[c] if i in df.columns]
        if it:
            d[c] = df[it].mean(axis=1)
    return pd.DataFrame(d)


def structural(df):
    df = df[(df["kind"] == "structural") & (df["group"] == "POOLED")].copy()
    return df[~df["path"].str.contains("MG_dummy")]


# ---- data ----
hum = build_survey_dataset(grouping="mgnmg")
llm = load_llm_dataset(os.path.join(PREV, "llm_sem_data_e4b-2run-preview.csv"))
hc, lc = composites(hum), composites(llm)
sd_ratio = {c: lc[c].std(ddof=1) / hc[c].std(ddof=1) for c in CONS if c in lc and c in hc}

hs = structural(pd.read_csv("outputs/sem_paths_survey.csv"))
es = structural(pd.read_csv(os.path.join(PREV, "sem_paths_e4b-2run.csv")))
paths = (hs[["path", "est_std"]].merge(es[["path", "est_std"]], on="path", suffixes=("_h", "_e")).dropna())

l3 = {}
for ln in open(os.path.join(PREV, "l3_ceiling_e4b-run1.txt"), encoding="utf-8"):
    p = ln.split()
    if len(p) >= 9 and p[0] in CONS:
        l3[p[0]] = {"ICC": float(p[2]), "pct": float(p[-1].rstrip("%"))}

r1 = structural(pd.read_csv(os.path.join(PREV, "sem_paths_e4b-run1.csv")))
r2 = structural(pd.read_csv(os.path.join(PREV, "sem_paths_e4b-run2.csv")))
rr = (r1[["path", "est_std"]].merge(r2[["path", "est_std"]], on="path", suffixes=("_1", "_2")).dropna())

# ---- plot ----
fig, ax = plt.subplots(2, 2, figsize=(13.5, 10.5))

# A. SD-ratio compression
cs = list(sd_ratio)
vals = [sd_ratio[c] for c in cs]
colA = ["#2ca02c" if 0.6 <= v <= 0.8 else ("#d62728" if v < 0.6 else "#ff7f0e") for v in vals]
ax[0, 0].bar(cs, vals, color=colA)
ax[0, 0].axhspan(0.6, 0.8, color="green", alpha=0.10, label="0.6-0.8 heuristic band")
ax[0, 0].axhline(1.0, ls="--", color="gray")
ax[0, 0].text(len(cs) - 0.4, 1.01, "human = 1.0", ha="right", color="gray", fontsize=9)
for i, v in enumerate(vals):
    ax[0, 0].text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
ax[0, 0].set_ylim(0, 1.15)
ax[0, 0].set_ylabel("SD ratio (LLM / human)")
ax[0, 0].set_title("A. Variance compression  (green=in band, red=over-compressed)")
ax[0, 0].legend(fontsize=8, loc="lower left")

# B. structural paths human vs e4b
x = np.arange(len(paths))
w = 0.4
ax[0, 1].bar(x - w / 2, paths["est_std_h"], w, label="human", color="#1f77b4")
ecol = ["#d62728" if (h * e) < 0 else "#ff7f0e" for h, e in zip(paths["est_std_h"], paths["est_std_e"])]
ax[0, 1].bar(x + w / 2, paths["est_std_e"], w, label="e4b (red = sign reversed)", color=ecol)
ax[0, 1].axhline(0, color="k", lw=0.8)
ax[0, 1].set_xticks(x)
ax[0, 1].set_xticklabels(paths["path"], rotation=45, ha="right", fontsize=8)
ax[0, 1].set_ylabel("standardized beta")
ax[0, 1].set_title("B. Structural paths: human vs e4b")
ax[0, 1].legend(fontsize=8)

# C. L3 person-level
cs3 = list(l3)
icc = [l3[c]["ICC"] for c in cs3]
pct = [l3[c]["pct"] for c in cs3]
ax[1, 0].bar(cs3, icc, color="#9467bd")
for i, c in enumerate(cs3):
    ax[1, 0].text(i, icc[i] + 0.02, f"ICC {icc[i]:.2f}\n{pct[i]:.0f}% ceil", ha="center", fontsize=8)
ax[1, 0].set_ylim(0, 1.0)
ax[1, 0].set_ylabel("ICC(A,1)  absolute agreement")
ax[1, 0].set_title("C. Person-level agreement (low = right on average, wrong on individuals)")

# D. run1 vs run2 stability
r = np.corrcoef(rr["est_std_1"], rr["est_std_2"])[0, 1]
ax[1, 1].scatter(rr["est_std_1"], rr["est_std_2"], color="#17becf", s=45, edgecolor="k", linewidth=0.4)
lims = [min(rr["est_std_1"].min(), rr["est_std_2"].min()) - 0.1,
        max(rr["est_std_1"].max(), rr["est_std_2"].max()) + 0.1]
ax[1, 1].plot(lims, lims, ls="--", color="gray")
ax[1, 1].set_xlim(lims)
ax[1, 1].set_ylim(lims)
ax[1, 1].set_xlabel("run 1  standardized beta")
ax[1, 1].set_ylabel("run 2  standardized beta")
ax[1, 1].set_title(f"D. Path stability run1 vs run2  (r = {r:.2f})\nnear-diagonal -> systematic, not noise")

fig.suptitle("e4b full-sample PREVIEW (mid-run, n~518, NMG partial) - PRELIMINARY (pending full 937 + phi4)",
             fontsize=13, fontweight="bold")
fig.tight_layout(rect=[0, 0, 1, 0.96])
dst = os.path.join(OUT, "e4b_preview_summary.png")
fig.savefig(dst, dpi=140)
print("WROTE", dst)

# ascii-safe console summary
print("\n[A] SD-ratio:", {c: round(v, 2) for c, v in sd_ratio.items()})
print("[B] reversals (sign flip vs human):",
      [p for p, h, e in zip(paths["path"], paths["est_std_h"], paths["est_std_e"]) if h * e < 0])
print("[C] ICC:", {c: l3[c]["ICC"] for c in cs3}, "| %ceil:", {c: l3[c]["pct"] for c in cs3})
print(f"[D] run1-vs-run2 path correlation r = {r:.3f}")
