"""MAIN Fig 4 (sec 4.4 = SQ2 DISTRIBUTIONAL equity): within-group SPREAD + between-group LEVEL
(score-only, fe 12-path model; figure3 -> SI). Tier-1 equity evidence -- the defensible, directly
equity-misleading findings.

Row 1 (a,b)  SPREAD: sec-4.2 split violin (human dark / LLM orange dashed, median + 1 SD) drawn
             within each group (MG | NMG). A narrower LLM violin = the LLM flattens household-to-
             household variation inside that stratum (it cannot tell apart who, within the group,
             is most in need).
Row 2 (c)    LEVEL: the between-group gap (MG - NMG) per construct, human vs LLM, with 0 = no group
             difference. HEADLINE: where the HUMAN gap sits on 0 (n.s., open marker) but the LLM gap
             is far off (solid) the LLM MANUFACTURES a between-group disparity humans do not show
             (non-circular: threat / coping / stakeholder perception). SC / PA gaps are reproduced
             but partly circular (MG is defined from the demographic attributes fed to the model).

The path-coefficient (structural) equity is the companion figure (figures.equity_structure); the
between-group beta comparison is deliberately NOT shown -- measurement non-invariance (sec 4.1) +
MG n=148 underpower make a cross-group beta uninterpretable.

Run:  python -c "from floodllm.figures import equity; equity.main('nothink','fe')"
"""
import sys
import numpy as np
from floodllm.analysis.stats_providers import CONS, compute_equity
from floodllm.tables.equity import between_group_levels
from floodllm import registry
from floodllm.figures import style as F
F.apply_style()
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


def _ensure_utf8_stdout():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def star(p):
    return "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ""


def half(ax, data, pos, side, face, edge, dashed=False):
    vp = ax.violinplot([data], positions=[pos], showextrema=False, widths=0.85)
    for b in vp["bodies"]:
        v = b.get_paths()[0].vertices
        v[:, 0] = np.clip(v[:, 0], -np.inf, pos) if side == "left" else np.clip(v[:, 0], pos, np.inf)
        b.set_facecolor(face); b.set_edgecolor(edge); b.set_alpha(0.9); b.set_linewidth(1.0)
        if dashed:
            b.set_linestyle((0, (4, 2)))
    sd = np.std(data, ddof=1); med = np.median(data)
    s = -1 if side == "left" else 1
    ax.hlines(med, pos, pos + s * 0.40, color=edge, lw=2.0, zorder=6)
    xw = pos + s * 0.18
    ax.vlines(xw, med - sd, med + sd, color=edge, lw=1.2, zorder=6)
    ax.hlines([med - sd, med + sd], xw - 0.05, xw + 0.05, color=edge, lw=1.0, zorder=6)


def violins(ax, spread_rows):
    for i, row in enumerate(spread_rows.itertuples(index=False)):
        half(ax, row.human_values, i, "left", "#CFCFCF", F.HUMAN["color"])
        half(ax, row.ai_values, i, "right", "white", F.LLM["color"], dashed=True)
    ax.set_xticks(range(len(CONS)))
    ax.set_xticklabels(["SC", "PA", "TP", "CP", "SP"], fontsize=6.8)
    ax.set_ylim(1, 5); ax.set_xlim(-0.7, len(CONS) - 0.3)


def gap_dumbbell(ax, level_rows):
    """Between-group LEVEL gap per construct: human gap (dark) and LLM gap (orange) at their
    MG - NMG value, connected; the 0 line = no group difference. Marker solid = p<.05 (Welch's t),
    open = n.s. A human marker ON the line (open) with the LLM marker far off (solid) = the LLM
    MANUFACTURES a between-group gap humans do not show."""
    cons = [r[0] for r in level_rows]
    n = len(cons)
    ax.axhline(0, color="#bbbbbb", lw=1.0, zorder=1)
    for i, (con, _clabel, gh, ph, ga, pa, _v) in enumerate(level_rows):
        ax.plot([i, i], [gh, ga], color="#cccccc", lw=1.6, zorder=2)
        ax.plot(i, gh, "o", ms=8.5, mfc=(F.HUMAN["color"] if ph < .05 else "white"),
                mec=F.HUMAN["color"], mew=1.5, zorder=4)
        ax.plot(i, ga, "o", ms=8.5, mfc=(F.LLM["color"] if pa < .05 else "white"),
                mec=F.LLM["color"], mew=1.5, zorder=4)
    ax.set_xticks(range(n)); ax.set_xticklabels(cons, fontsize=7.5)
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylabel("Between-group gap\n(MG − NMG)")


def main(arm="nothink", model="fe"):             # fe = main model; pass model="figure3" for the SI robustness figure
    _ensure_utf8_stdout()
    stats = compute_equity(arm, model)               # run 1 -> violin distributions + level gaps
    tag = stats["tag"].iloc[0]
    name = stats["model_name"].iloc[0]
    spread = stats[stats["section"] == "spread"]
    NMAP = {g: int(spread[spread["group"] == g]["human_n"].iloc[0]) for g in ["MG", "NMG"]}
    level = between_group_levels(arm, model)         # shared provider: per-construct human/LLM gap + p

    fig = plt.figure(figsize=(190 * F.MM, 150 * F.MM))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.82], hspace=0.46, wspace=0.08)
    axV = {"MG": fig.add_subplot(gs[0, 0])}
    axV["NMG"] = fig.add_subplot(gs[0, 1], sharey=axV["MG"])
    axD = fig.add_subplot(gs[1, :])                  # level dumbbell spans the full width

    for g in ["MG", "NMG"]:
        violins(axV[g], spread[spread["group"] == g])
        axV[g].text(0.5, 1.06, f"{g}  (n={NMAP[g]})", transform=axV[g].transAxes,
                    ha="center", fontsize=9, fontweight="bold")
    axV["MG"].set_ylabel("Construct score per household (1-5)")
    plt.setp(axV["NMG"].get_yticklabels(), visible=False)

    gap_dumbbell(axD, level)

    F.panel(axV["MG"], "a"); F.panel(axV["NMG"], "b"); F.panel(axD, "c")

    fig.legend(handles=[
        Patch(fc="#CFCFCF", ec=F.HUMAN["color"], label="Human (reference)"),
        Patch(fc="white", ec=F.LLM["color"], ls="--", label="LLM-generated household")],
        loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=10)
    axD.legend(handles=[
        Line2D([], [], marker="o", ls="none", ms=8, mfc=F.HUMAN["color"], mec=F.HUMAN["color"], label="Human gap"),
        Line2D([], [], marker="o", ls="none", ms=8, mfc=F.LLM["color"], mec=F.LLM["color"], label="LLM gap"),
        Line2D([], [], marker="o", ls="none", ms=8, mfc="white", mec="#555555", label="open = n.s. (either colour)")],
        loc="lower right", fontsize=7.5, ncol=3, frameon=False, handletextpad=0.3, columnspacing=1.0)

    stem = "fig_equity" if arm == "nothink" else f"fig_equity_{tag}"
    F.save(fig, stem, model, **registry.save_kw(arm))

    print(f"\nFig 4 LEVEL gaps (sec 4.4 between-group, {name}); gap = mean(MG) - mean(NMG), Welch's t:")
    print("%-26s %-16s %-16s %s" % ("construct", "HUMAN gap (p)", "LLM gap (p)", "verdict"))
    for con, clabel, gh, ph, ga, pa, verdict in level:
        print("%-26s %-16s %-16s %s"
              % (f"{clabel} ({con})", f"{gh:+.2f} ({star(ph) or 'n.s.'})",
                 f"{ga:+.2f} ({star(pa) or 'n.s.'})", verdict))


if __name__ == "__main__":
    main()
