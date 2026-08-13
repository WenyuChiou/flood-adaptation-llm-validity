"""MAIN levels+spread figure - human vs LLM, single-panel split violin (paper-ready
via figstyle, one fixed style for the whole suite).

The figure shows ONLY the distribution of per-household construct means (each
household's composite, e.g. 3.8, 4.2, ...) as half-violins: human = dark anchor
(left), LLM = open accent (right), with a mean tick and a +/-1 SD whisker on each.
Constructs that do NOT cohere for the LLM (Cronbach alpha < 0.60) are hatched and
their mean/whisker is muted (grey dashed) so they are not read as a level/spread
result; the reason is stated in the caption.

CLEAN: no numbers on the figure. Every numeric value (human & LLM mean + SD,
Cohen's d, SD ratio + 95% CI) lives in the companion TABLE printed below.

Usage:  python src/fig_levels_spread.py [TAG]      (default fiwg12b = anchor)
Switch the model by changing TAG; nothing else changes.
"""
import numpy as np
from floodllm.analysis.stats_providers import (
    CONS,
    INCOH_THRESH,
    LEVEL_NAME_MAP,
    compute_levels_spread,
    per_source_note,
)
from floodllm import registry
from floodllm.figures import style as F
F.apply_style()
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

NAME_MAP = LEVEL_NAME_MAP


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


def main(arm="nothink", model="figure3"):
    stats = compute_levels_spread(arm)
    tag = stats["tag"].iloc[0]
    name = stats["model_name"].iloc[0]
    Hc = {row.construct: row.human_values for row in stats.itertuples(index=False)}
    Ac = {row.construct: row.ai_values for row in stats.itertuples(index=False)}

    fig, ax = plt.subplots(figsize=(118 * F.MM, 74 * F.MM))
    # uniform styling for all constructs (no hatch/grey on incoherent ones);
    # CP/SP incoherence is stated in the caption + the companion table, not on the plot
    for i, c in enumerate(CONS):
        half(ax, Hc[c], i, "left", "#CFCFCF", F.HUMAN["color"])
        half(ax, Ac[c], i, "right", "white", F.LLM["color"], dashed=True)
    ax.set_xticks(range(len(CONS)))
    # abbreviation convention (matches sec 4.3/4.4): SC/PA spelled out, perception -> TP/CP/SP
    ax.set_xticklabels(["SC", "PA", "TP", "CP", "SP"])
    ax.set_ylim(1, 5); ax.set_ylabel("Construct score per household (1–5)")
    ax.set_xlim(-0.7, len(CONS) - 0.3)
    # Figure STYLE is fixed across the suite -- the per-source item-set asymmetry is disclosed in
    # the companion table below and in the caption, never by altering the plot.
    F.legend_above(ax, handles=[
        Patch(fc="#CFCFCF", ec=F.HUMAN["color"], label="Human"),
        Patch(fc="white", ec=F.LLM["color"], ls="--", label="LLM-generated household")], ncol=2)
    fig.tight_layout()
    F.save(fig, f"fig_levels_spread_{tag}", model, **registry.save_kw(arm))

    # ---- companion TABLE (console aide only) ----
    # NOTE: this print is the SINGLE-RUN (run 1) view with a within-run bootstrap CI, kept for
    # quick checks alongside the figure. The PAPER Table 2 is built by `compute_levels_spread_runs`
    # (median across 10 runs, bracket = [min,max] run range) in floodllm/tables/levels.py + to_docx.
    print(f"\nTable: levels + spread, human vs LLM ({name}); n={int(stats['human_n'].iloc[0])} / {int(stats['ai_n'].iloc[0])}")
    print(per_source_note(stats), end="")
    print("construct               human median(SD)   LLM median(SD)   Cohen_d   SD ratio [95% CI]   coheres")
    for row in stats.itertuples(index=False):
        print("%-10s  %.2f (%.2f)        %.2f (%.2f)      %+.2f     %.2f [%.2f, %.2f]    %s"
              % (row.construct,
                 row.human_median, row.human_sd,
                 row.ai_median, row.ai_sd,
                 row.cohen_d, row.sd_ratio, row.sd_ratio_ci_low, row.sd_ratio_ci_high,
                 "yes" if row.coheres else "no"))


if __name__ == "__main__":
    main()
