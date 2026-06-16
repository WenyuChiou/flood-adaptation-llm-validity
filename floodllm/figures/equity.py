"""MAIN Fig (sec 4.4 = SQ2 group fidelity), 2x2 (score-only, fe 12-path model; figure3 -> SI).

The equity question = "are the LLM-generated households usable FOR the marginalized group, and
does the LLM reproduce the human MG-vs-NMG pattern?" -- read WITHIN each stratum and BETWEEN them.

Row 1 (a,b)  SPREAD: sec-4.2 split violin (human dark / LLM orange dashed, median + 1 SD) drawn
             within each group (MG | NMG). Narrower LLM violin = the LLM flattens household-to-
             household variation inside that stratum.
Row 2 (c,d)  STRUCTURE sign+existence grid, split by SIDE so the BETWEEN-group pattern is the
             visual unit: (c) Human, (d) LLM, each a path x {MG, NMG} grid. Cell colour = sign
             (blue +, red -); SOLID fill = p<.05, OPEN = n.s.; grey middle-dot = ~0 / n.s. Reading
             (c) against (d) gives the disparity-reproduction read at the scale-invariant SIGN
             level -- e.g. a blue->red flip in the same cell = the LLM reverses that path. Magnitude
             is deliberately NOT shown: a between-group beta magnitude is uninterpretable under
             measurement non-invariance (sec 4.1) and MG (n=148) is power-limited. The continuous
             within-group human-vs-LLM concordance scatter lives in the SI (equity_concordance_si).

Run:  python -c "from floodllm.figures import equity; equity.main('nothink','fe')"
"""
import sys
import numpy as np, pandas as pd
from floodllm.analysis.stats_providers import (
    CONS,
    compute_equity,
    compute_equity_runs,
)
from floodllm import registry
from floodllm.figures import style as F
F.apply_style()
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle

NULL_BETA = 0.10                       # |beta| below this and n.s. = drawn as ~0 (grey dot)
POS, NEG = F.OI["blue"], F.OI["vermillion"]   # + = blue, - = red (sign encoding)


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


def sign_grid(ax, betas_by_group, pathnums, nmap, show_ylabels, groups=("MG", "NMG")):
    """One side's (human OR LLM) sign+existence grid: rows = paths (P1 at top), cols = groups.
    Cell colour = sign (blue +, red -); SOLID fill = p<.05, OPEN (white) = n.s.; grey middle-dot =
    ~0 and n.s. Magnitude is NOT encoded -- sign + significance only (the de-circularized, scale-
    invariant quantity). Returns nothing; the caller adds panel titles + the shared legend."""
    n = len(pathnums)
    for col, g in enumerate(groups):
        bg = betas_by_group[g]
        for row, (key, _pnum, _lab) in enumerate(pathnums):
            y = n - 1 - row                                  # draw P1 at the top
            beta, p = bg.get(key, (np.nan, 1))
            if pd.isna(beta) or (abs(beta) < NULL_BETA and p >= .05):
                face, edge = "white", "#cccccc"
                sym, tcol = ("n/a" if pd.isna(beta) else "·"), "#999999"
            else:
                base = POS if beta > 0 else NEG
                sym = "+" if beta > 0 else "−"          # true minus sign
                face, edge, tcol = (base, base, "white") if p < .05 else ("white", base, base)
            ax.add_patch(Rectangle((col - 0.5, y - 0.5), 1, 1, facecolor=face, edgecolor=edge,
                                   lw=1.1, zorder=2))
            ax.text(col, y, sym, ha="center", va="center", fontsize=8.5, color=tcol,
                    fontweight="bold", zorder=3)
    ax.set_xlim(-0.5, len(groups) - 0.5)
    ax.set_ylim(-0.5, n - 0.5)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([f"{g}\n(n={nmap[g]})" for g in groups], fontsize=7.5)
    ax.set_yticks(range(n))
    if show_ylabels:
        labels = [f"P{pn}  {lab}" for (_k, pn, lab) in pathnums]   # P1..Pn, top to bottom
        ax.set_yticklabels(labels[::-1], fontsize=7.2, color="#222222")   # reversed: y=0 is the last path
    else:
        ax.set_yticklabels([])
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)


def main(arm="nothink", model="fe"):             # fe = main model (2026-06-15, "都用FE"); pass model="figure3" for the SI robustness figure
    _ensure_utf8_stdout()
    stats = compute_equity(arm, model)              # run 1 -> violin distributions (Row 1)
    stats_runs = compute_equity_runs(arm, model)    # median across runs -> grid betas (Row 2)
    tag = stats["tag"].iloc[0]
    name = stats["model_name"].iloc[0]
    spread = stats[stats["section"] == "spread"]              # run 1: the violin distributions
    spread_runs = stats_runs[stats_runs["section"] == "spread"]   # median + run range: the console echo
    structure = stats_runs[stats_runs["section"] == "structure"]
    # model-agnostic ordered paths: 9 for figure3, 12 for fe
    ordered = (structure[["path_key", "path_label", "path_num"]].drop_duplicates()
               .sort_values("path_num"))
    pathnums = [(r.path_key, int(r.path_num), r.path_label) for r in ordered.itertuples(index=False)]
    NMAP = {g: int(spread[spread["group"] == g]["human_n"].iloc[0]) for g in ["MG", "NMG"]}

    # per side (human / LLM), per group -> {path_key: (beta, p)} for the sign grids
    side = {"human": {}, "ai": {}}
    for g in ["MG", "NMG"]:
        gb = structure[structure["group"] == g]
        side["human"][g] = {r.path_key: (r.human_beta, r.human_p) for r in gb.itertuples(index=False)}
        side["ai"][g] = {r.path_key: (r.ai_beta, r.ai_p) for r in gb.itertuples(index=False)}

    fig = plt.figure(figsize=(190 * F.MM, 200 * F.MM))
    # row 1 = violins (wide, short); row 2 = the two sign grids (taller, hold 9-12 path rows + labels)
    gs = fig.add_gridspec(2, 2, height_ratios=[0.72, 1.28], hspace=0.30, wspace=0.10)
    axV = {"MG": fig.add_subplot(gs[0, 0])}
    axV["NMG"] = fig.add_subplot(gs[0, 1], sharey=axV["MG"])
    axG = {"human": fig.add_subplot(gs[1, 0])}
    # NOT sharey: each grid sets its own y tick labels (human shows path names, LLM hides them);
    # a shared y-axis would let the LLM panel's empty labels clear the human panel's via the
    # shared formatter. Identical ylim in sign_grid keeps the two grids' rows aligned.
    axG["ai"] = fig.add_subplot(gs[1, 1])

    for g in ["MG", "NMG"]:
        violins(axV[g], spread[spread["group"] == g])
        axV[g].text(0.5, 1.06, f"{g}  (n={NMAP[g]})", transform=axV[g].transAxes,
                    ha="center", fontsize=9, fontweight="bold")
    axV["MG"].set_ylabel("Construct score per household (1-5)")
    plt.setp(axV["NMG"].get_yticklabels(), visible=False)

    sign_grid(axG["human"], side["human"], pathnums, NMAP, show_ylabels=True)
    sign_grid(axG["ai"], side["ai"], pathnums, NMAP, show_ylabels=False)
    axG["human"].text(0.5, 1.03, "Human survey", transform=axG["human"].transAxes,
                      ha="center", fontsize=9, fontweight="bold")
    axG["ai"].text(0.5, 1.03, "LLM-generated household", transform=axG["ai"].transAxes,
                   ha="center", fontsize=9, fontweight="bold")

    F.panel(axV["MG"], "a"); F.panel(axV["NMG"], "b")
    F.panel(axG["human"], "c"); F.panel(axG["ai"], "d")

    fig.legend(handles=[
        Patch(fc="#CFCFCF", ec=F.HUMAN["color"], label="Human (reference)"),
        Patch(fc="white", ec=F.LLM["color"], ls="--", label="LLM-generated household")],
        loc="upper center", bbox_to_anchor=(0.5, 1.005), ncol=2, frameon=False, fontsize=10.5)
    # grid legend: fill encodes significance (solid = p<.05, open = n.s.), colour encodes sign
    grid_handles = [
        Patch(fc=POS, ec=POS, label="+  (p<.05)"),
        Patch(fc="white", ec=POS, label="+  (n.s.)"),
        Patch(fc=NEG, ec=NEG, label="−  (p<.05)"),
        Patch(fc="white", ec=NEG, label="−  (n.s.)"),
        Patch(fc="white", ec="#cccccc", label="≈0 / n.a."),
    ]
    fig.legend(handles=grid_handles, loc="lower center", bbox_to_anchor=(0.5, -0.005),
               ncol=5, frameon=False, fontsize=8, handletextpad=0.4, columnspacing=1.1)
    stem = "fig_equity" if arm == "nothink" else f"fig_equity_{tag}"
    F.save(fig, stem, model, **registry.save_kw(arm))

    print(f"\nTABLE A (sec 4.4 within-group SPREAD): SD ratio LLM/human per construct ({name}); "
          "LLM = median of runs, [.,.] = min-max across runs.")
    print("ratio < ~0.9 = LLM compresses within-group household-to-household variation.")
    print("%-4s %-10s %s" % ("grp", "construct", "SD ratio [run range]"))
    for row in spread_runs.itertuples(index=False):
        print("%-4s %-10s %.2f [%.2f, %.2f]"
              % (row.group, row.construct, row.sd_ratio,
                 row.sd_ratio_min, row.sd_ratio_max))

    print(f"\nTABLE C (sec 4.4 within-group STRUCTURE): per-group standardized beta, human / LLM ({name}).")
    print("sign + significance only (magnitude not read); panels (c)/(d) show this as cell colour "
          "(blue +, red −) and fill (solid = p<.05, open = n.s.).")
    print(" #  %-26s %-22s %-22s" % ("path", "MG  H / LLM", "NMG  H / LLM"))
    for prow in ordered.itertuples(index=False):
        k, lab, pn = prow.path_key, prow.path_label, int(prow.path_num)

        def f(g, _k=k):
            b, p = side[g[0]][g[1]].get(_k, (np.nan, 1))
            return "n/a" if pd.isna(b) else f"{b:+.2f}{star(p)}"
        print(" %2d %-26s %-22s %-22s"
              % (pn, lab, f"{f(('human', 'MG'))} / {f(('ai', 'MG'))}",
                 f"{f(('human', 'NMG'))} / {f(('ai', 'NMG'))}"))


if __name__ == "__main__":
    main()
