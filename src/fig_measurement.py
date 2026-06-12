"""Sec 4.1 figure: measurement reliability by construct, human vs AI-generated
household (MAIN TEXT = score-only elicitation, the principled protocol for a model
with no hidden reasoning channel). Cronbach alpha on ONE representative run (design
lock: run-averaging inflates alpha). Message: the AI reproduces 4 of 5 constructs
(alpha >= .60); only stakeholder perception (SP) fails to cohere.

Run from repo root:  python src/fig_measurement.py
"""
import os, sys, json
sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
import figstyle
from figstyle import plt
import config
from sem_analysis import build_survey_dataset

CONS = ["SC", "PA", "TP", "CP", "SP"]
AI_CHECKPOINT = "outputs/llm_checkpoint_fiwg12bD3_itemwise_nothink.jsonl"   # score-only
THRESH = 0.60


def cronbach(M):
    M = np.asarray(M, float)
    if M.ndim != 2 or M.shape[0] < 5 or M.shape[1] < 2:
        return np.nan
    k = M.shape[1]
    iv = M.var(axis=0, ddof=1).sum()
    tv = M.sum(axis=1).var(ddof=1)
    return np.nan if tv == 0 else (k / (k - 1)) * (1 - iv / tv)


def human_alpha():
    H = build_survey_dataset(grouping="mgnmg")
    out = {}
    for c in CONS:
        cols = [i for i in config.CONSTRUCT_ITEMS[c] if i in H.columns]
        M = H[cols].apply(pd.to_numeric, errors="coerce").dropna().values
        out[c] = cronbach(M)
    return out


def ai_alpha(run_id=1):
    rows = {c: [] for c in CONS}
    with open(AI_CHECKPOINT, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("run_id") != run_id:
                continue
            ratings = r.get("ratings", {})
            for c in CONS:
                got = ratings.get(c, {})
                cols = config.CONSTRUCT_ITEMS[c]
                if all(col in got for col in cols):
                    rows[c].append([float(got[col]) for col in cols])
    return {c: cronbach(rows[c]) for c in CONS}


def main():
    figstyle.apply_style()
    ha, na = human_alpha(), ai_alpha()

    fig, ax = plt.subplots(figsize=(figstyle.W15, 64 * figstyle.MM))
    ys = list(range(len(CONS)))[::-1]          # SC at top, SP at bottom
    for c, y in zip(CONS, ys):
        h, a = ha[c], na[c]
        ax.plot([min(h, a), max(h, a)], [y, y], color="#cccccc", lw=2.0,
                solid_capstyle="round", zorder=1)
        ax.plot(h, y, marker="o", ms=7, color=figstyle.HUMAN["color"],
                mec=figstyle.HUMAN["color"], zorder=3)
        ax.plot(a, y, marker="o", ms=7, mfc="white", mec=figstyle.LLM["color"],
                mew=1.6, zorder=3)
        below = a < THRESH
        ax.annotate(f"{a:.2f}", (a, y), textcoords="offset points",
                    xytext=(0, 8 if not below else 8), ha="center", fontsize=6.4,
                    color=figstyle.LLM["color"], fontweight="bold" if below else "normal")
        ax.annotate(f"{h:.2f}", (h, y), textcoords="offset points",
                    xytext=(0, -12), ha="center", fontsize=6.4, color="#444")

    ax.axvline(THRESH, ls="--", color="#999", lw=0.8, zorder=0)
    ax.text(THRESH, len(CONS) - 0.35, "  alpha = .60", fontsize=6.3, color="#777",
            va="center", ha="left", style="italic")

    ax.set_yticks(ys)
    labels = [figstyle.CONSTRUCT_FULL[c] for c in CONS]
    ax.set_yticklabels(labels, fontsize=7.6)
    # bold the one construct the AI fails (SP)
    for tl, c in zip(ax.get_yticklabels(), CONS):
        if na[c] < THRESH:
            tl.set_fontweight("bold")
    ax.set_xlim(0.30, 1.0)
    ax.set_xlabel("Cronbach's alpha (single-run)", fontsize=8)
    ax.set_ylim(-0.6, len(CONS) - 0.2)
    ax.tick_params(axis="y", length=0)

    handles = [
        plt.Line2D([], [], marker="o", ls="none", ms=7, color=figstyle.HUMAN["color"],
                   label="human survey (n=937)"),
        plt.Line2D([], [], marker="o", ls="none", ms=7, mfc="white",
                   mec=figstyle.LLM["color"], mew=1.6, label="AI-generated household (score-only)"),
    ]
    figstyle.legend_above(ax, handles=handles, ncol=2, y=1.02)

    figstyle.save(fig, "fig_measurement")


if __name__ == "__main__":
    main()
