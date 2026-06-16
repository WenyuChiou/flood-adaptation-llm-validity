"""Sec 4.3 figure (SQ1 structure): structural-path comparison, human survey vs LLM-generated
household (score-only). MAIN model = fe (12 paths, SC/PA/FE -> TP/CP/SP -> FI; figure3 9-path
-> SI). Pooled fit, by-destination P1-P12. Per path: standardized beta, human vs LLM; magnitude
(distance from y=x) is NOT interpreted -- sign + existence only. SP (stakeholder perception) does
not cohere (sec 4.1) so SP paths read by sign only (SI). Numbers -> companion table.

Run:  python -c "from floodllm.figures import structure; structure.main('nothink','fe')"
"""
from floodllm.analysis.stats_providers import (
    FI,
    STRUCTURE_ITEMS,
    STRUCTURE_LAB,
    STRUCTURE_PATHS,
    STRUCTURE_PNUM,
    compute_structure_runs,
    fit_structure_betas,
)
from floodllm import registry
from floodllm.figures import style as F
from floodllm.figures._labels import annotate_scatter, marker_halo
from floodllm.paths import ARMS
F.apply_style()
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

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


def main(arm="nothink", model="fe"):             # fe = main model (2026-06-15, "都用FE"); pass model="figure3" for the SI robustness figure
    cfg = ARMS[arm]
    stats = compute_structure_runs(arm, model)   # LLM betas = median across the 10 runs (B1)
    hn = int(stats["human_n"].iloc[0])
    an = int(stats["ai_n"].iloc[0])

    lim = (-0.80, 1.0)
    MS = 7.5
    # Every path involves exactly one appraisal (TP/CP/SP): colour encodes that appraisal,
    # shape encodes the OTHER end -- the antecedent source (SC/PA/FE) for the antecedent->appraisal
    # layer, or FI for the appraisal->insurance layer. So marker shape x colour identifies the path.
    SHAPE = F.PATH_SHAPE
    APPR_COL = F.APPRAISAL_COLOR

    fig, ax = plt.subplots(figsize=(116 * F.MM, 108 * F.MM))
    # REVERSED quadrants (human and LLM disagree in sign) shaded grey, as in fig_equity:
    # upper-left = human<0 / LLM>0, lower-right = human>0 / LLM<0. lim is asymmetric, so β=0 is
    # not at axes-centre -- locate its axes-fraction f0 for the axhspan x-bounds.
    lo, hi = lim
    f0 = (0 - lo) / (hi - lo)                                              # axes-fraction of β = 0
    ax.axhspan(0, hi, xmin=0, xmax=f0, color="#000", alpha=0.05, zorder=0)  # upper-left reversed
    ax.axhspan(lo, 0, xmin=f0, xmax=1, color="#000", alpha=0.05, zorder=0)  # lower-right reversed
    ax.plot(lim, lim, ls="--", color="#bbb", lw=0.8, zorder=0)              # LLM = human (concordance)
    ax.axhline(0, color="#eeeeee", lw=0.8, zorder=0)
    ax.axvline(0, color="#eeeeee", lw=0.8, zorder=0)
    items = []
    shapes_used = set()
    for row in stats.itertuples(index=False):
        iv, dv, h, a = row.iv, row.dv, row.human_beta, row.ai_beta
        if not (np.isfinite(h) and np.isfinite(a)):
            continue                                               # non-identified path -> table shows n/a
        if dv == FI:                                               # appraisal -> insurance layer
            appraisal, shape_key = iv, "FI"
        else:                                                      # antecedent -> appraisal layer
            appraisal, shape_key = dv, iv
        col = APPR_COL.get(appraisal, "#555")
        mshape = SHAPE.get(shape_key, "o")
        shapes_used.add(shape_key)
        # FILL = human/LLM significance pair (full=both p<.05, open=both n.s., left=human only, right=LLM only)
        fs = {(True, True): "full", (True, False): "left", (False, True): "right",
              (False, False): "none"}[(row.human_p < .05, row.ai_p < .05)]
        mk, = ax.plot(h, a, mshape, ms=MS + 1, mfc=col, mfcalt="white", mec=col, mew=1.1,
                      fillstyle=fs, zorder=3)
        mk.set_path_effects(marker_halo(1.5))                      # white underlay: overlapping markers stay distinct
        items.append({"x": h, "y": a, "text": f"P{row.path_num}", "artist": mk})
    diag = ax.text(0.66, 0.74, "LLM = human", rotation=45, color="#b0b0b0", fontsize=6.5,
                   style="italic", ha="center", va="center", rotation_mode="anchor")
    # label the reversed shading in the lower-right reversed corner (upper-left is taken by the legend)
    rev = ax.text(0.97, -0.78, "reversed", color="#999", style="italic", fontsize=6.5,
                  ha="right", va="bottom")

    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
    ax.set_xlabel("Human standardized β", fontsize=8.5)
    ax.set_ylabel("LLM-generated household standardized β", fontsize=8.5)
    # legend: symbols + direct names only (NO "shape = source / colour = appraisal" X = Y text).
    sh = [plt.Line2D([], [], marker=SHAPE[k], ls="none", ms=7.5, mfc="#cfcfcf", mec="#222",
                     mew=0.6, label=lab)
          for k, lab in [("SC", "SC→"), ("PA", "PA→"), ("FE", "FE→"), ("FI", "→FI")]
          if k in shapes_used]
    co = [Patch(fc=APPR_COL[k], ec="#222", lw=0.4, label=k) for k in ["TP", "CP", "SP"]]
    fi = [plt.Line2D([], [], marker="o", ls="none", ms=8.5, mfc="#777", mfcalt="white", mec="#777",
                     mew=1.0, fillstyle=f, label=lab)
          for f, lab in [("full", "both sig"), ("left", "human only"), ("right", "LLM only"),
                         ("none", "both n.s.")]]
    leg = ax.legend(handles=sh + co + fi, loc="upper left", fontsize=7.5, frameon=True, ncol=2,
                    handletextpad=0.4, labelspacing=0.6, columnspacing=1.0, borderaxespad=0.2,
                    borderpad=0.5)
    leg.get_frame().set_facecolor("white"); leg.get_frame().set_edgecolor("none")
    leg.get_frame().set_alpha(0.9)
    fig.tight_layout()
    annotate_scatter(ax, items, marker_ms=MS, fontsize=6.5, obstacles=[leg, diag, rev])   # P# labels: dodge + collision-free + leaders
    stem = "fig_structure_full" if arm == "nothink" else f"fig_structure_full_{cfg['singlerun_tag']}"
    F.save(fig, stem, model, **registry.save_kw(arm))

    print(f"\nTable: structural betas ({model}), human (n={hn}) vs LLM (n={an}); "
          f"{len(stats)} paths")
    print("%-10s %10s %10s %10s" % ("path", "human b", "LLM b", "gap"))
    for row in stats.itertuples(index=False):
        print("%-10s %+10.2f %+10.2f %+10.2f" % (row.path, row.human_beta, row.ai_beta, row.gap))


if __name__ == "__main__":
    main()
