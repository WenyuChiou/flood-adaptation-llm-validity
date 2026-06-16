"""SI figure: within-group human-vs-LLM structural concordance scatter (MG | NMG).

The continuous within-group fidelity view -- x = human standardized beta, y = LLM standardized
beta, y=x diagonal; the lower-right / upper-left shaded wedges = SIGN REVERSED -- drawn separately
within each stratum (MG | NMG). This is the SI companion to the MAIN sec-4.4 figure
(figures.equity), whose (c)/(d) panels show the same per-group structure as a sign+existence grid.
The scatter keeps the magnitude view for readers who want it, but magnitude is NOT interpreted in
the text (variance-compression confound); only sign + existence are read. SP (stakeholder
perception) does not cohere (sec 4.1), so SP paths read by sign only.

Run:  python -c "from floodllm.figures import equity_concordance_si as e; e.main('nothink','fe')"
"""
import numpy as np, pandas as pd
from floodllm.analysis.stats_providers import FI, compute_equity_runs
from floodllm import registry
from floodllm.figures import style as F
from floodllm.figures._labels import annotate_scatter, marker_halo
F.apply_style()
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


def concord(ax, HB, AB, lim, pathnums):
    """Per-group concordance scatter: human beta (x) vs LLM beta (y), y=x diagonal; the lower-right
    and upper-left wedges (human and LLM disagree in sign) shaded grey. Marker colour = appraisal
    (TP/CP/SP), shape = the source side (SC/PA/FE) or FI; fill encodes the human/LLM significance
    pair (full = both p<.05, open = both n.s., left-half = human only, right-half = LLM only)."""
    ax.axhspan(0, lim, xmin=0, xmax=0.5, color="#000", alpha=0.05, zorder=0)         # upper-left reversed
    ax.axhspan(-lim, 0, xmin=0.5, xmax=1, color="#000", alpha=0.05, zorder=0)        # lower-right reversed
    ax.plot([-lim, lim], [-lim, lim], ls="--", color="#888", lw=1.0, zorder=1)
    ax.axhline(0, color="#ddd", lw=0.6, zorder=0); ax.axvline(0, color="#ddd", lw=0.6, zorder=0)
    shapes_used = set(); items = []
    for k, pnum in pathnums:
        h_t = HB.get(k, (np.nan, 1)); a_t = AB.get(k, (np.nan, 1))
        h, a = h_t[0], a_t[0]
        if pd.isna(h) or pd.isna(a):
            continue
        dv, iv = k.split("~")[0], k.split("~")[1]
        if dv == FI:                                      # appraisal -> insurance layer
            appraisal, shape_key = iv, "FI"
        else:                                             # antecedent -> appraisal layer
            appraisal, shape_key = dv, iv
        col = F.APPRAISAL_COLOR.get(appraisal, "#555")    # colour = appraisal; shape = source side
        mshape = F.PATH_SHAPE.get(shape_key, "o")
        shapes_used.add(shape_key)
        hsig, asig = h_t[1] < .05, a_t[1] < .05
        fs = {(True, True): "full", (True, False): "left",
              (False, True): "right", (False, False): "none"}[(hsig, asig)]
        mk, = ax.plot(h, a, mshape, ms=7.0, mfc=col, mfcalt="white", mec=col, mew=1.1,
                      fillstyle=fs, zorder=4)
        mk.set_path_effects(marker_halo(1.3))             # white underlay: overlapping markers stay distinct
        items.append({"x": h, "y": a, "text": f"P{int(pnum)}", "artist": mk})
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    rev = ax.text(-0.95 * lim, 0.84 * lim, "reversed", color="#999", style="italic", fontsize=6)
    return shapes_used, items, rev


def main(arm="nothink", model="fe"):
    stats = compute_equity_runs(arm, model)          # LLM betas = median across the runs
    tag = stats["tag"].iloc[0]
    structure = stats[stats["section"] == "structure"]
    spread = stats[stats["section"] == "spread"]
    ordered = (structure[["path_key", "path_num"]].drop_duplicates().sort_values("path_num"))
    pathnums = [(r.path_key, int(r.path_num)) for r in ordered.itertuples(index=False)]
    NMAP = {g: int(spread[spread["group"] == g]["human_n"].iloc[0]) for g in ["MG", "NMG"]}

    HB = {g: {r.path_key: (r.human_beta, r.human_p)
              for r in structure[structure["group"] == g].itertuples(index=False)}
          for g in ["MG", "NMG"]}
    AB = {g: {r.path_key: (r.ai_beta, r.ai_p)
              for r in structure[structure["group"] == g].itertuples(index=False)}
          for g in ["MG", "NMG"]}
    allb = [abs(v) for col in ("human_beta", "ai_beta") for v in structure[col].dropna().tolist()]
    lim = float(max(0.75, np.ceil(max(allb, default=0.7) * 10) / 10 + 0.10))

    fig, axs = plt.subplots(1, 2, figsize=(150 * F.MM, 88 * F.MM), sharey=True)
    shapes_used = set(); panel_items = {}; rev_txt = {}
    for ax, g in zip(axs, ["MG", "NMG"]):
        s, items_g, rev = concord(ax, HB[g], AB[g], lim, pathnums)
        shapes_used |= s; panel_items[g] = items_g; rev_txt[g] = rev
        ax.set_xlabel(r"Human path coefficient ($\beta$)")
        ax.text(0.5, 1.04, f"{g}  (n={NMAP[g]})", transform=ax.transAxes,
                ha="center", fontsize=9, fontweight="bold")
    axs[0].set_ylabel(r"LLM-generated household path coefficient ($\beta$)")
    plt.setp(axs[1].get_yticklabels(), visible=False)
    F.panel(axs[0], "a"); F.panel(axs[1], "b")

    sh = [Line2D([], [], marker=F.PATH_SHAPE[k], ls="none", ms=7.5, mfc="#cfcfcf", mec="#333",
                 mew=0.5, label=lab)
          for k, lab in [("SC", "SC→"), ("PA", "PA→"), ("FE", "FE→"), ("FI", "→FI")]
          if k in shapes_used]
    co = [Patch(fc=F.APPRAISAL_COLOR[k], ec="#333", lw=0.4, label=k) for k in ["TP", "CP", "SP"]]
    fi = [Line2D([], [], marker="o", ls="none", ms=8.5, mfc="#777", mfcalt="white", mec="#777",
                 mew=1.0, fillstyle=f, label=lab)
          for f, lab in [("full", "both sig"), ("left", "human only"), ("right", "LLM only"),
                         ("none", "both n.s.")]]
    fig.legend(handles=sh + co + fi, loc="lower center", bbox_to_anchor=(0.5, -0.02),
               ncol=len(sh) + len(co) + len(fi), frameon=False, fontsize=7.5, handletextpad=0.3,
               columnspacing=0.8)
    for ax, g in zip(axs, ["MG", "NMG"]):
        annotate_scatter(ax, panel_items[g], marker_ms=6, fontsize=6.0, obstacles=[rev_txt[g]])
    stem = "fig_equity_concordance" if arm == "nothink" else f"fig_equity_concordance_{tag}"
    # SI companion -> always paper_figs/si/, regardless of the arm's registry is_si flag
    F.save(fig, stem, model, out_root=registry.out_root(arm), is_si=True)


if __name__ == "__main__":
    main()
