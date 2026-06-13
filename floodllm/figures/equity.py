"""MAIN Fig (sec 4.4 equity): WITHIN-GROUP fidelity, 2x2 (score-only, full 9-path model).

The equity question = "are the AI-generated households usable FOR the marginalized group
itself?" -> tested WITHIN each stratum. This is the de-circularized quantity: within-group
spread/structure does NOT depend on the MG/NMG label (no fragile, circular between-group gap).

Columns = MG (marginalized n=148) | NMG (non-marginalized n=789).
Row 1 (a,b)  SPREAD: sec-4.2 split violin (human dark / AI orange dashed, median + 1 SD) drawn
             within each group. Narrower AI violin = AI flattens household-to-household variation
             inside that stratum (-> it cannot tell apart who, within the group, is most in need).
Row 2 (c,d)  STRUCTURE: sec-4.3 path-concordance scatter (x human beta, y AI beta, y=x; lower-right
             / upper-left shaded = SIGN REVERSED) drawn within each group, full model fit inline.

Run:  python src/fig_equity.py
"""
import sys
import numpy as np, pandas as pd
from floodllm.analysis.stats_providers import (
    CONS,
    EQUITY_NAME_MAP,
    FI,
    STRUCTURE_ITEMS,
    compute_equity,
    fit_equity_betas,
)
from floodllm.figures import style as F
from floodllm.figures._labels import annotate_scatter, marker_halo
from floodllm.paths import ARMS
F.apply_style()
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

NAME_MAP = EQUITY_NAME_MAP
SPREAD_CSV = ARMS["nothink"]["singlerun_csv"]  # single run (design lock)
SEM_CSV = ARMS["nothink"]["singlerun_csv"]     # single run (design lock); no averaging (averaging shrinks SD)
M = STRUCTURE_ITEMS
DVLAB = {"TP": "to TP", "CP": "to CP", "SP": "to SP", FI: "to FI"}
fit_betas = fit_equity_betas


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
    ax.set_xticklabels(["Social\ncapital", "Place\nattach.", "TP", "CP", "SP"], fontsize=6.8)
    ax.set_ylim(1, 5); ax.set_xlim(-0.7, len(CONS) - 0.3)


def concord(ax, HB, AB, lim, pathnums):
    ax.axhspan(0, lim, xmin=0.5, xmax=1, color="#000", alpha=0.05, zorder=0)        # upper-left reversed
    ax.axhspan(-lim, 0, xmin=0, xmax=0.5, color="#000", alpha=0.05, zorder=0)       # lower-right reversed
    ax.plot([-lim, lim], [-lim, lim], ls="--", color="#888", lw=1.0, zorder=1)
    ax.axhline(0, color="#ddd", lw=0.6, zorder=0); ax.axvline(0, color="#ddd", lw=0.6, zorder=0)
    seen = set(); items = []
    for k, pnum in pathnums:
        h_t = HB.get(k, (np.nan, 1)); a_t = AB.get(k, (np.nan, 1))
        h, a = h_t[0], a_t[0]
        if pd.isna(h) or pd.isna(a):
            continue
        dv = k.split("~")[0]; col = F.ccolor(dv)
        mshape = "D" if k.split("~")[1] == "FE" else "o"  # diamond = FE-augmented path (P10-P12)
        both_ns = (h_t[1] >= 0.05) and (a_t[1] >= 0.05)   # no signal either side -> hollow marker
        if both_ns:
            mk, = ax.plot(h, a, mshape, ms=7, mfc="white", mec=col, mew=1.4, zorder=4)
        else:
            mk, = ax.plot(h, a, mshape, ms=7, color=col, mfc=col, mec="#333", mew=0.7, zorder=4)
        mk.set_path_effects(marker_halo(1.4))             # white underlay: overlapping discs stay distinct
        items.append({"x": h, "y": a, "text": f"P{int(pnum)}", "artist": mk})
        seen.add(dv)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    rev = ax.text(-0.95 * lim, 0.84 * lim, "reversed", color="#999", style="italic", fontsize=6)
    return seen, items, rev


def main(arm="nothink", model="figure3"):
    _ensure_utf8_stdout()
    cfg = ARMS[arm]
    stats = compute_equity(arm, model)
    tag = stats["tag"].iloc[0]
    name = stats["model_name"].iloc[0]
    spread = stats[stats["section"] == "spread"]
    structure = stats[stats["section"] == "structure"]
    # model-agnostic ordered paths: 9 for figure3, 12 for fe (drives BOTH the scatter and
    # the console Table B, so neither hardwires the figure3 9-path EQUITY_PATHS alias)
    ordered = (structure[["path_key", "path_label", "path_num"]].drop_duplicates()
               .sort_values("path_num"))
    pathnums = [(r.path_key, int(r.path_num)) for r in ordered.itertuples(index=False)]
    NMAP = {g: int(spread[spread["group"] == g]["human_n"].iloc[0]) for g in ["MG", "NMG"]}

    HB = {
        g: {row.path_key: (row.human_beta, row.human_p)
            for row in structure[structure["group"] == g].itertuples(index=False)}
        for g in ["MG", "NMG"]
    }
    AB = {
        g: {row.path_key: (row.ai_beta, row.ai_p)
            for row in structure[structure["group"] == g].itertuples(index=False)}
        for g in ["MG", "NMG"]
    }
    allb = [
        abs(v)
        for col in ("human_beta", "ai_beta")
        for v in structure[col].dropna().tolist()
    ]
    lim = float(max(0.75, np.ceil(max(allb, default=0.7) * 10) / 10 + 0.10))

    fig = plt.figure(figsize=(185 * F.MM, 165 * F.MM))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05], hspace=0.40, wspace=0.12)
    axV = {"MG": fig.add_subplot(gs[0, 0])}
    axV["NMG"] = fig.add_subplot(gs[0, 1], sharey=axV["MG"])
    axS = {"MG": fig.add_subplot(gs[1, 0])}
    axS["NMG"] = fig.add_subplot(gs[1, 1], sharey=axS["MG"])

    for g in ["MG", "NMG"]:
        violins(axV[g], spread[spread["group"] == g])
        axV[g].text(0.5, 1.06, f"{g}  (n={NMAP[g]})", transform=axV[g].transAxes,
                    ha="center", fontsize=9, fontweight="bold")
    axV["MG"].set_ylabel("Construct score per household (1-5)")
    plt.setp(axV["NMG"].get_yticklabels(), visible=False)

    seen = set(); panel_items = {}; rev_txt = {}
    for g in ["MG", "NMG"]:
        s, items_g, rev = concord(axS[g], HB[g], AB[g], lim, pathnums)
        seen |= s; panel_items[g] = items_g; rev_txt[g] = rev
        axS[g].set_xlabel(r"Human path coefficient ($\beta$)")
        axS[g].text(0.5, 1.04, f"{g}  (n={NMAP[g]})", transform=axS[g].transAxes,
                    ha="center", fontsize=9, fontweight="bold")
    axS["MG"].set_ylabel(r"AI path coefficient ($\beta$)")
    plt.setp(axS["NMG"].get_yticklabels(), visible=False)

    F.panel(axV["MG"], "a"); F.panel(axV["NMG"], "b")
    F.panel(axS["MG"], "c"); F.panel(axS["NMG"], "d")

    fig.legend(handles=[
        Patch(fc="#CFCFCF", ec=F.HUMAN["color"], label="Human (reference)"),
        Patch(fc="white", ec=F.LLM["color"], ls="--", label=f"AI-generated household ({name})")],
        loc="upper center", bbox_to_anchor=(0.5, 1.005), ncol=2, frameon=False, fontsize=8)
    sc = [Line2D([], [], marker="o", ls="none", color=F.ccolor(d), mec="#333", mew=0.4,
                 label=DVLAB[d], ms=6) for d in ["TP", "CP", "SP", FI] if d in seen]
    sc.append(Line2D([], [], marker="o", ls="none", mfc="white", mec="#333", mew=1.2,
                     label="n.s. both", ms=6))   # hollow = no signal either side
    if any(k.split("~")[1] == "FE" for k, _ in pathnums):     # diamond = FE-augmented path (FE model only)
        sc.append(Line2D([], [], marker="D", ls="none", mfc="#c9c9c9", mec="#333", mew=0.5,
                         label="flood experience (FE)", ms=5.5))
    # legend in the conventional lower-right, unless a plotted NMG point sits there (then lower-left).
    # nothink: P2/P4 occupy lower-right -> lower-left; think: those paths are non-identified -> lower-right.
    leg_lr_blocked = any(it["x"] > 0.10 * lim and it["y"] < -0.15 * lim for it in panel_items["NMG"])
    leg = axS["NMG"].legend(handles=sc, loc="lower left" if leg_lr_blocked else "lower right",
                            fontsize=5.8, frameon=True, handletextpad=0.25, labelspacing=0.2,
                            borderaxespad=0.15, borderpad=0.3)
    leg.get_frame().set_facecolor("white"); leg.get_frame().set_edgecolor("none")
    leg.get_frame().set_alpha(0.9)
    for g in ["MG", "NMG"]:                                   # dodge + collision-free P# + leaders per panel
        obstacles = [rev_txt[g]] + ([leg] if g == "NMG" else [])
        annotate_scatter(axS[g], panel_items[g], marker_ms=7, fontsize=6.6, obstacles=obstacles)
    stem = "fig_equity" if arm == "nothink" else f"fig_equity_{tag}"
    F.save(fig, stem, model)

    print(f"\nTABLE A (sec 4.4 within-group SPREAD): SD ratio AI/human per construct ({name}).")
    print("ratio < ~0.9 = AI flattens within-group household-to-household variation.")
    print("%-4s %-22s %s" % ("grp", "construct", "SD ratio [95% CI]"))
    for row in spread.itertuples(index=False):
        print("%-4s %-22s %.2f [%.2f, %.2f]"
              % (row.group, row.construct_label.title(), row.sd_ratio,
                 row.sd_ratio_ci_low, row.sd_ratio_ci_high))

    print(f"\nTABLE B (sec 4.4 within-group STRUCTURE): per-group standardized beta, human / AI ({name}).")
    print("significance: *** p<.001  ** p<.01  * p<.05  (blank = n.s.) -- the 4 sig states are read here, NOT on the plot.")
    print(" #  %-26s %-22s %-22s" % ("path", "MG  H / AI", "NMG  H / AI"))
    for prow in ordered.itertuples(index=False):
        k, lab, pn = prow.path_key, prow.path_label, int(prow.path_num)
        def f(B, _k=k):
            v = B.get(_k, (np.nan, 1))
            return "n/a" if pd.isna(v[0]) else f"{v[0]:+.2f}{star(v[1])}"
        print(" %2d %-26s %-22s %-22s"
              % (pn, lab, f"{f(HB['MG'])} / {f(AB['MG'])}", f"{f(HB['NMG'])} / {f(AB['NMG'])}"))


if __name__ == "__main__":
    main()
