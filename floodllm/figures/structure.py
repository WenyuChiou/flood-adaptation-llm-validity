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
from floodllm.paths import ARMS
F.apply_style()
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
    COL = {"TP": F.ccolor("TP"), "CP": F.ccolor("CP"), "SP": F.ccolor("SP"), FI: "#555555"}
    OFF = {("SC", "TP"): (-11, 21), ("SC", "CP"): (-11, -21), ("PA", "TP"): (11, 1),
           ("PA", "CP"): (11, -3), ("SC", "SP"): (-9, 10), ("PA", "SP"): (10, -8),
           ("TP", FI): (12, -3), ("CP", FI): (11, -9), ("SP", FI): (-11, 10),
           # FE-augmented model (P10-P12); ignored by the figure3 default
           ("FE", "TP"): (11, 9), ("FE", "CP"): (-11, 8), ("FE", "SP"): (11, -9)}

    fig, ax = plt.subplots(figsize=(116 * F.MM, 108 * F.MM))
    ax.plot(lim, lim, ls="--", color="#bbb", lw=0.8, zorder=0)              # AI = human (concordance)
    ax.axhline(0, color="#eeeeee", lw=0.8, zorder=0)
    ax.axvline(0, color="#eeeeee", lw=0.8, zorder=0)
    for row in stats.itertuples(index=False):
        iv, dv, h, a = row.iv, row.dv, row.human_beta, row.ai_beta
        col = COL.get(dv, "#555")
        if (row.human_p >= 0.05) and (row.ai_p >= 0.05):           # no signal either side -> hollow
            ax.plot(h, a, "o", ms=8.5, mfc="white", mec=col, mew=1.6, zorder=3)
        else:
            ax.plot(h, a, "o", ms=8.5, color=col, mfc=col, mec="#222", mew=0.6, zorder=3)
        dx, dy = OFF.get((iv, dv), (10, 6))
        lead = (iv, dv) in {("SC", "TP"), ("SC", "CP")}
        ax.annotate(f"P{row.path_num}", (h, a), textcoords="offset points",
                    xytext=(dx, dy), fontsize=7, fontweight="bold",
                    ha="left" if dx >= 0 else "right", va="center", color="#222",
                    arrowprops=dict(arrowstyle="-", lw=0.5, color="#999") if lead else None)
    ax.text(0.66, 0.74, "AI = human", rotation=45, color="#b0b0b0", fontsize=6.5,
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
    leg = ax.legend(handles=handles, loc="lower right", fontsize=5.8, frameon=True,
                    handletextpad=0.25, labelspacing=0.2, borderaxespad=0.15, borderpad=0.3)
    leg.get_frame().set_facecolor("white"); leg.get_frame().set_edgecolor("none")
    leg.get_frame().set_alpha(0.9)
    fig.tight_layout()
    stem = "fig_structure_full" if arm == "nothink" else f"fig_structure_full_{cfg['singlerun_tag']}"
    F.save(fig, stem, model)

    print(f"\nTable: structural betas ({model}), human (n={hn}) vs AI score-only (n={an}); "
          f"{len(stats)} paths")
    print("%-10s %10s %10s %10s" % ("path", "human b", "AI b", "gap"))
    for row in stats.itertuples(index=False):
        print("%-10s %+10.2f %+10.2f %+10.2f" % (row.path, row.human_beta, row.ai_beta, row.gap))


if __name__ == "__main__":
    main()
