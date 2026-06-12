"""MAIN levels+spread figure - human vs AI, single-panel split violin (paper-ready
via figstyle, one fixed style for the whole suite).

The figure shows ONLY the distribution of per-household construct means (each
household's composite, e.g. 3.8, 4.2, ...) as half-violins: human = dark anchor
(left), AI = open accent (right), with a mean tick and a +/-1 SD whisker on each.
Constructs that do NOT cohere for the AI (Cronbach alpha < 0.60) are hatched and
their mean/whisker is muted (grey dashed) so they are not read as a level/spread
result; the reason is stated in the caption.

CLEAN: no numbers on the figure. Every numeric value (human & AI mean + SD,
Cohen's d, SD ratio + 95% CI) lives in the companion TABLE printed below.

Usage:  python src/fig_levels_spread.py [TAG]      (default fiwg12b = anchor)
Switch the model by changing TAG; nothing else changes.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, "src")
import numpy as np, pandas as pd
import figstyle as F
F.apply_style()
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import config
from sem_analysis import build_survey_dataset

CONS = F.CONS_ORDER
TAG = sys.argv[1] if len(sys.argv) > 1 else "fiwg12b"
NAME = {"fiwg12b": "gemma4:12b", "fiwg12bD3": "gemma4:12b", "fiwllama": "llama3.1:8b",
        "fiwe4b": "gemma4:e4b", "fiwolmo": "olmo2:7b", "fiwq38": "qwen3:8b",
        "fiwq35": "qwen3.5:4b", "fiwg12bD3nt": "gemma4:12b, score-only"}.get(TAG, TAG)
INCOH_THRESH = 0.60


def comp(df, c):
    its = [i for i in config.CONSTRUCT_ITEMS[c] if i in df.columns]
    return df[its].mean(axis=1).dropna().values


def cron(df, c):
    its = [i for i in config.CONSTRUCT_ITEMS[c] if i in df.columns]
    X = df[its].apply(pd.to_numeric, errors="coerce").dropna()
    k = X.shape[1]
    if k < 2 or X.shape[0] < 3:
        return float("nan")
    iv = X.var(0, ddof=1).sum(); tv = X.sum(1).var(ddof=1)
    return (k / (k - 1)) * (1 - iv / tv) if tv else float("nan")


def cohens_d(a, h):
    sp = np.sqrt((np.std(a, ddof=1) ** 2 + np.std(h, ddof=1) ** 2) / 2)
    return (np.mean(a) - np.mean(h)) / sp if sp else float("nan")


def half(ax, data, pos, side, face, edge, hatch=None, dashed=False, muted=False):
    vp = ax.violinplot([data], positions=[pos], showextrema=False, widths=0.85)  # narrow -> no overlap
    for b in vp["bodies"]:
        v = b.get_paths()[0].vertices
        v[:, 0] = np.clip(v[:, 0], -np.inf, pos) if side == "left" else np.clip(v[:, 0], pos, np.inf)
        b.set_facecolor(face); b.set_edgecolor(edge); b.set_alpha(0.9); b.set_linewidth(1.0)
        if dashed:
            b.set_linestyle((0, (4, 2)))
        if hatch:
            b.set_hatch(hatch)
    # ONLY two marks: median = solid horizontal line, +/-1 SD = whisker (around median)
    sd = np.std(data, ddof=1); med = np.median(data)
    s = -1 if side == "left" else 1
    ax.hlines(med, pos, pos + s * 0.40, color=edge, lw=2.0, zorder=6)               # median
    xw = pos + s * 0.18                                                             # +-1 SD whisker
    ax.vlines(xw, med - sd, med + sd, color=edge, lw=1.2, zorder=6)
    ax.hlines([med - sd, med + sd], xw - 0.05, xw + 0.05, color=edge, lw=1.0, zorder=6)


def main():
    H = build_survey_dataset(grouping="mgnmg")
    A = pd.read_csv(f"outputs/itemwise_full/llm_sem_data_{TAG}_itemwise.csv")
    Hc = {c: comp(H, c) for c in CONS}; Ac = {c: comp(A, c) for c in CONS}
    incoh = {c for c in CONS if cron(A, c) < INCOH_THRESH}

    fig, ax = plt.subplots(figsize=(118 * F.MM, 74 * F.MM))
    # uniform styling for all constructs (no hatch/grey on incoherent ones);
    # CP/SP incoherence is stated in the caption + the companion table, not on the plot
    for i, c in enumerate(CONS):
        half(ax, Hc[c], i, "left", "#CFCFCF", F.HUMAN["color"])
        half(ax, Ac[c], i, "right", "white", F.LLM["color"], dashed=True)
    ax.set_xticks(range(len(CONS)))
    # abbreviation convention (matches sec 4.3/4.4): SC/PA spelled out, perception -> TP/CP/SP
    ax.set_xticklabels(["Social\ncapital", "Place\nattachment", "TP", "CP", "SP"])
    ax.set_ylim(1, 5); ax.set_ylabel("Construct score per household (1–5)")
    ax.set_xlim(-0.7, len(CONS) - 0.3)
    F.legend_above(ax, handles=[
        Patch(fc="#CFCFCF", ec=F.HUMAN["color"], label="Human"),
        Patch(fc="white", ec=F.LLM["color"], ls="--", label=f"AI-generated household ({NAME})")], ncol=2)
    fig.tight_layout()
    F.save(fig, f"fig_levels_spread_{TAG}")

    # ---- companion TABLE (every number lives HERE, never on the figure) ----
    print(f"\nTable: levels + spread, human vs AI ({NAME}); n={len(H)} / {len(A)}")
    print("construct               human mean(SD)   AI mean(SD)     Cohen_d   SD ratio [95% CI]   coheres")
    for c in CONS:
        r = np.std(Ac[c], ddof=1) / np.std(Hc[c], ddof=1)
        lo, hi = F.boot_ratio(Ac[c], Hc[c], lambda x: np.std(x, ddof=1))
        print("%-22s  %.2f (%.2f)      %.2f (%.2f)     %+.2f     %.2f [%.2f, %.2f]    %s"
              % (F.CONSTRUCT_FULL[c].title(),
                 np.mean(Hc[c]), np.std(Hc[c], ddof=1),
                 np.mean(Ac[c]), np.std(Ac[c], ddof=1),
                 cohens_d(Ac[c], Hc[c]), r, lo, hi,
                 "no" if c in incoh else "yes"))


if __name__ == "__main__":
    main()
