"""Sec 4.3 figure: structural-path comparison, human survey vs AI-generated household
(score-only), FULL theoretical model (Fig 3, 9 paths, all five constructs retained --
every construct passes alpha and the standardized betas are in range). Pooled fit.
Per path: standardized beta, human (dark) vs AI (open). Numbers -> companion table.

Run:  python src/fig_structure_full.py
"""
from floodllm.analysis.stats_providers import (
    FI,
    STRUCTURE_ITEMS,
    STRUCTURE_LAB,
    STRUCTURE_PATHS,
    STRUCTURE_PNUM,
    compute_structure,
    fit_structure_betas,
)
from floodllm.figures import style as F
from floodllm.figures._labels import annotate_scatter, marker_halo
from floodllm.paths import ARMS
F.apply_style()
import numpy as np
import matplotlib.pyplot as plt

AI_CSV = ARMS["nothink"]["singlerun_csv"]
M = STRUCTURE_ITEMS
# (IV, DV, display) grouped by outcome
PATHS = STRUCTURE_PATHS
LAB = STRUCTURE_LAB
# P-numbers match the human theoretical model (figures_source/Figure3_human_model.png) P1-P9
PNUM = STRUCTURE_PNUM
def fit_betas(df):
    """Back-compat (betas, n) view of fit_structure_betas for the repro test +
    _capture_repro; the third return (per-path p) is consumed only by compute_structure."""
    betas, _pvals, n = fit_structure_betas(df)
    return betas, n


def main(arm="nothink", model="figure3"):
    cfg = ARMS[arm]
    stats = compute_structure(arm, model)
    hn = int(stats["human_n"].iloc[0])
    an = int(stats["ai_n"].iloc[0])

    lim = (-0.80, 1.0)
    MS = 7.5
    COL = {"TP": F.ccolor("TP"), "CP": F.ccolor("CP"), "SP": F.ccolor("SP"), FI: "#555555"}

    fig, ax = plt.subplots(figsize=(116 * F.MM, 108 * F.MM))
    ax.plot(lim, lim, ls="--", color="#bbb", lw=0.8, zorder=0)              # AI = human (concordance)
    ax.axhline(0, color="#eeeeee", lw=0.8, zorder=0)
    ax.axvline(0, color="#eeeeee", lw=0.8, zorder=0)
    items = []
    has_fe = False
    for row in stats.itertuples(index=False):
        iv, dv, h, a = row.iv, row.dv, row.human_beta, row.ai_beta
        if not (np.isfinite(h) and np.isfinite(a)):
            continue                                               # non-identified path -> table shows n/a
        col = COL.get(dv, "#555")
        mshape = "D" if iv == "FE" else "o"                        # diamond = FE-augmented path (P10-P12); circle = SC/PA + appraisal
        has_fe = has_fe or (iv == "FE")
        if (row.human_p >= 0.05) and (row.ai_p >= 0.05):           # no signal either side -> hollow
            mk, = ax.plot(h, a, mshape, ms=MS, mfc="white", mec=col, mew=1.6, zorder=3)
        else:
            mk, = ax.plot(h, a, mshape, ms=MS, color=col, mfc=col, mec="#222", mew=0.7, zorder=3)
        mk.set_path_effects(marker_halo(1.5))                      # white underlay: overlapping discs stay distinct
        items.append({"x": h, "y": a, "text": f"P{row.path_num}", "artist": mk})
    diag = ax.text(0.66, 0.74, "AI = human", rotation=45, color="#b0b0b0", fontsize=6.5,
                   style="italic", ha="center", va="center", rotation_mode="anchor")

    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
    ax.set_xlabel("Human standardized β", fontsize=8.5)
    ax.set_ylabel("AI (score-only) standardized β", fontsize=8.5)
    handles = [plt.Line2D([], [], marker="o", ls="none", ms=7, color=COL[k], mec="#222",
                          mew=0.6, label=lab) for k, lab in
               [("TP", "→ threat"), ("CP", "→ coping"),
                ("SP", "→ stakeholder"), (FI, "→ insurance")]]
    handles.append(plt.Line2D([], [], marker="o", ls="none", ms=7, mfc="white", mec="#222",
                              mew=1.4, label="n.s. both"))
    if has_fe:                                                     # diamond marks the flood-experience antecedent paths
        handles.append(plt.Line2D([], [], marker="D", ls="none", ms=6.5, mfc="#c9c9c9",
                                  mec="#222", mew=0.6, label="flood experience (FE)"))
    leg = ax.legend(handles=handles, loc="lower right", fontsize=5.8, frameon=True,
                    handletextpad=0.25, labelspacing=0.2, borderaxespad=0.15, borderpad=0.3)
    leg.get_frame().set_facecolor("white"); leg.get_frame().set_edgecolor("none")
    leg.get_frame().set_alpha(0.9)
    fig.tight_layout()
    annotate_scatter(ax, items, marker_ms=MS, fontsize=7, obstacles=[leg, diag])   # dodge + collision-free P# + leaders
    stem = "fig_structure_full" if arm == "nothink" else f"fig_structure_full_{cfg['singlerun_tag']}"
    F.save(fig, stem, model)

    print(f"\nTable: structural betas ({model}), human (n={hn}) vs AI score-only (n={an}); "
          f"{len(stats)} paths")
    print("%-10s %10s %10s %10s" % ("path", "human b", "AI b", "gap"))
    for row in stats.itertuples(index=False):
        print("%-10s %+10.2f %+10.2f %+10.2f" % (row.path, row.human_beta, row.ai_beta, row.gap))


if __name__ == "__main__":
    main()
