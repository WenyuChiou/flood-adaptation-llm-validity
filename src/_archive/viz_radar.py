# =============================================================
# viz_radar.py
# Radar / "rose" chart of the construct profile, survey vs LLM (analogous to
# the llm-aimh subscale radar). Two panels:
#   A — composite MEAN per construct (the response profile / levels)
#   B — between-household SD per construct (the variance-compression story;
#       the LLM polygon dents inward on the compressed appraisal constructs)
#
# Usage:  python viz_radar.py --llm gemma3-4b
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


def survey_stats():
    df = build_survey_dataset()
    means, sds = {}, {}
    for c in CONSTRUCTS:
        cols = [x for x in config.CONSTRUCT_ITEMS[c] if x in df.columns]
        comp = df[cols].apply(pd.to_numeric, errors="coerce").mean(axis=1).dropna()
        means[c], sds[c] = float(comp.mean()), float(comp.std(ddof=0))
    return means, sds


def llm_stats(label):
    with open(os.path.join(config.OUTPUT_DIR, f"llm_raw_{label}.json"),
              encoding="utf-8") as f:
        raw = json.load(f)
    run = min(r["run_id"] for r in raw)
    comp = {c: [] for c in CONSTRUCTS}
    for r in raw:
        if r["run_id"] != run:
            continue
        for c in CONSTRUCTS:
            v = list(r["ratings"].get(c, {}).values())
            if v:
                comp[c].append(float(np.mean(v)))
    means = {c: (float(np.mean(comp[c])) if comp[c] else np.nan) for c in CONSTRUCTS}
    sds = {c: (float(np.std(comp[c], ddof=0)) if comp[c] else np.nan) for c in CONSTRUCTS}
    return means, sds


def _radar(ax, series, title, rmax):
    N = len(CONSTRUCTS)
    ang = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    ang += ang[:1]
    for name, vals, color in series:
        v = [vals[c] for c in CONSTRUCTS]
        v += v[:1]
        ax.plot(ang, v, color=color, linewidth=2, label=name)
        ax.fill(ang, v, color=color, alpha=0.15)
    ax.set_xticks(ang[:-1])
    ax.set_xticklabels(CONSTRUCTS, fontsize=11)
    ax.set_ylim(0, rmax)
    ax.set_title(title, fontsize=11, pad=18)
    ax.legend(loc="upper right", bbox_to_anchor=(1.30, 1.12), fontsize=8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", required=True, help="LLM tag, e.g. gemma3-4b")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    sm, ss = survey_stats()
    lm, ls = llm_stats(args.llm)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), subplot_kw=dict(polar=True))
    _radar(axes[0], [("survey", sm, "#2c7fb8"), (args.llm, lm, "#d95f0e")],
           "Construct mean (response profile)", 5.0)
    rmax = max([v for v in ss.values()] + [0.95]) * 1.1
    _radar(axes[1], [("survey", ss, "#2c7fb8"), (args.llm, ls, "#d95f0e")],
           "Between-household SD (variance compression)", rmax)
    fig.suptitle(f"Construct profile & variance — survey vs {args.llm} "
                 "(inner dents on TP/SP = compressed risk appraisal)", fontsize=12)
    out = args.out or os.path.join(config.OUTPUT_DIR, f"fig_radar_{args.llm}.png")
    fig.tight_layout()
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
