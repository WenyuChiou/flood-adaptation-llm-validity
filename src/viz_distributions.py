# =============================================================
# viz_distributions.py
# Construct composite-score distributions, survey vs LLM(s) — the visual of
# the L1 variance-compression finding (analogous to the llm-aimh distribution
# plots). One violin per construct per source; SD printed in each panel title
# so compression is read off directly.
#
# Survey distributions can be plotted alone (Arm-1 reference) before any LLM
# data exists; pass --llm <tag> ... to overlay LLM runs once they are ready.
#
# Usage:
#   python viz_distributions.py                              # survey only
#   python viz_distributions.py --llm gemma4-e4b qwen2.5-7b  # overlay LLMs
# =============================================================
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root on sys.path (config / run_elicitation live there)
import os
import json
import argparse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
from sem_analysis import build_survey_dataset

CONSTRUCTS = ["SC", "PA", "TP", "CP", "SP"]


def _composite(df, c):
    cols = [x for x in config.CONSTRUCT_ITEMS[c] if x in df.columns]
    return df[cols].apply(pd.to_numeric, errors="coerce").mean(axis=1).dropna().to_numpy()


def _llm_composites(label):
    """Single representative run (run-averaging would shrink the spread)."""
    with open(os.path.join(config.OUTPUT_DIR, f"llm_raw_{label}.json"),
              encoding="utf-8") as f:
        raw = json.load(f)
    run = min(r["run_id"] for r in raw)
    out = {c: [] for c in CONSTRUCTS}
    for r in raw:
        if r["run_id"] != run or not r.get("parse_success", True):
            continue
        for c in CONSTRUCTS:
            vals = list(r["ratings"].get(c, {}).values())
            if vals:
                out[c].append(float(np.mean(vals)))
    return {c: np.array(v) for c, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", nargs="*", default=[], help="LLM tags to overlay")
    ap.add_argument("--out", default="outputs/fig_distributions.png")
    args = ap.parse_args()

    svy = build_survey_dataset()
    sources = [("survey", {c: _composite(svy, c) for c in CONSTRUCTS})]
    for lab in args.llm:
        sources.append((lab, _llm_composites(lab)))

    fig, axes = plt.subplots(1, len(CONSTRUCTS),
                             figsize=(3.0 * len(CONSTRUCTS), 4.2), sharey=True)
    for ax, c in zip(axes, CONSTRUCTS):
        data = [s[1][c] for s in sources if len(s[1][c])]
        labels = [s[0] for s in sources if len(s[1][c])]
        if data:
            ax.violinplot(data, showmeans=True, showextrema=True)
            ax.set_xticks(range(1, len(labels) + 1))
            ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=7)
        sd_txt = " / ".join(f"{d.std(ddof=0):.2f}" for d in data)
        ax.set_title(f"{c}\nSD {sd_txt}", fontsize=9)
        ax.set_ylim(0.5, 5.5)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("composite score (1-5)")
    fig.suptitle("Construct composite distributions — survey vs LLM "
                 "(narrower violin = compressed between-household variance)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(args.out, dpi=140)
    print(f"saved -> {args.out}  (sources: {[s[0] for s in sources]})")


if __name__ == "__main__":
    main()
