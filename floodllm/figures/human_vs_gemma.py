"""Definitive seminar comparisons of Human and Gemma 4:12B responses.

This module builds the three projected results figures that are direct
Gemma-only cuts of the manuscript comparisons:

* G1: overall decision-variable distributions (SQ2)
* G2: overall decision-making pathways (SQ2)
* G4: MG--NMG pathway contrasts within Human and Gemma (SQ3)

Measurement quality is built by :mod:`measurement_structure`, and direct
MG--NMG decision-variable differences are built by :mod:`group_difference`.
The discarded item-loading scatter and the old by-group Human-versus-Gemma
distribution layout are intentionally not generated.

All outputs use ``gemma_full37``. Run with ``PYTHONHASHSEED=0``.
"""
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from floodllm.analysis.multiplicity import significance_label
from floodllm.analysis.stats_providers import (
    CONS, FI, ARMS, compute_levels_spread, compute_structure_runs,
    compute_equity_runs,
)
from floodllm.datasets import build_survey_dataset, load_llm_dataset
from floodllm.figures import style as F
from floodllm.figures._labels import annotate_scatter, marker_halo
# Every visual constant comes from the three-way module. Restating any of them here is how the
# gemma-only cut would end up saying "Surveyed β" under a figure whose sibling says "Human β".
from floodllm.figures.cross_model_3way import (
    CG, CH, FI_GAP_SPREAD,
    GEMMA_NAME, SONNET, _fi_col, hv, adjusted_pooled_mean_pvalues,
)
from floodllm.paths import ROOT

warnings.filterwarnings("ignore")
F.apply_style()

OUT = ROOT / "outputs" / "human_vs_gemma" / "figures"
ARM = "gemma_full37"
GROUP_STRUCTURE_DATA = (
    ROOT / "paper" / "SM" / "tables" / "_data" / "SI_structure_bygroup.csv"
)

# The manuscript and seminar use the same visual grammar but not the same
# viewing distance.  These sizes are deliberately larger than the paper
# figures because each talk figure is read from a projected 16:9 slide.
FS_VIOLIN = dict(tick=20, label=22, title=24, legend=20, annot=18, panel=22)
FS_STRUCT = dict(tick=16, label=18, title=22, legend=14, annot=12, panel=20)
FS_STRUCT_BG = dict(tick=15, label=17, title=20, legend=13, annot=11, panel=18)

# Fig 7/9's legend with the Sonnet patch removed; the two remaining entries are untouched.
LEG = [Patch(fc=CH[0], ec=CH[1], label="Human"),
       Patch(fc=CG[0], ec=CG[1], ls="--", label=GEMMA_NAME)]


def _save(fig, stem):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{stem}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return OUT / f"{stem}.png"


# ---------------------------------------------------------------- G1 = Fig 7 minus Sonnet
def fig_levels():
    g = compute_levels_spread(ARM)
    s = compute_levels_spread(SONNET)
    gd = {r.construct: (np.asarray(r.human_values, float), np.asarray(r.ai_values, float))
          for r in g.itertuples()}
    sd = {r.construct: np.asarray(r.ai_values, float) for r in s.itertuples()}
    hum = build_survey_dataset(grouping="mgnmg")
    aig = load_llm_dataset(ARMS[ARM]["singlerun_csv"])
    ais = load_llm_dataset(ARMS[SONNET]["singlerun_csv"])
    panels = list(CONS) + [FI]
    panel_values = []
    for c in panels:
        if c == FI:
            h = np.asarray(hum["INS"], float); gg = _fi_col(aig); ss = _fi_col(ais)
        else:
            h, gg = gd[c]; ss = sd[c]
        panel_values.append((c, h, gg, ss))
    adjusted_p = adjusted_pooled_mean_pvalues(panel_values)
    xpos = []
    fig, ax = plt.subplots(figsize=(11, 4.8))
    for i, (c, h, gg, _ss) in enumerate(panel_values):
        x = i + (FI_GAP_SPREAD if c == FI else 0.0); xpos.append(x)
        hv(ax, h, x, "L", CH[0], CH[1], 0.85, 0.17)
        hv(ax, gg, x, "R", CG[0], CG[1], 0.5, 0.13, dashed=True)
        if (gsig := significance_label(adjusted_p[(c, "gemma")])):
            ax.text(x + 0.20, 5.34, gsig, color=CG[1], fontsize=FS_VIOLIN["annot"], ha="center",
                    fontweight="bold")
    ax.axvline((xpos[-2] + xpos[-1]) / 2, color="#bbb", ls=":", lw=1)
    ax.set_xticks(xpos); ax.set_xticklabels(list(CONS) + ["FI"], fontsize=FS_VIOLIN["tick"])
    ax.tick_params(axis="y", labelsize=FS_VIOLIN["tick"])
    ax.set_ylim(0.8, 5.5)
    ax.set_ylabel("Score per household (1–5)", fontsize=FS_VIOLIN["label"])
    ax.spines[["top", "right"]].set_visible(False)
    fig.legend(handles=LEG, loc="upper center", ncol=2, frameon=False,
               fontsize=FS_VIOLIN["legend"], bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    return _save(fig, "G1_levels")


# ---------------------------------------------------------------- G2/G4 shared beta grammar
_LIM = (-0.80, 1.0)


def _beta_panel(ax, stats, title, fs):
    """Fig 8's panel(), verbatim except that it also accepts the by-group frame's path_key."""
    lo, hi = _LIM; f0 = (0 - lo) / (hi - lo); MS = 7.0
    ax.axhspan(0, hi, xmin=0, xmax=f0, color="#000", alpha=0.05, zorder=0)
    ax.axhspan(lo, 0, xmin=f0, xmax=1, color="#000", alpha=0.05, zorder=0)
    ax.plot(_LIM, _LIM, ls="--", color="#bbb", lw=0.8, zorder=0)
    ax.axhline(0, color="#eee", lw=0.8); ax.axvline(0, color="#eee", lw=0.8)
    items, shapes = [], set()
    for row in stats.itertuples(index=False):
        h, a = row.human_beta, row.ai_beta
        if not (np.isfinite(h) and np.isfinite(a)):
            continue
        # compute_structure_runs gives iv/dv columns; compute_equity_runs gives one "dv~iv"
        # path_key. Reading only one of them is why the three-way module carries two near-identical
        # copies of this scatter.
        dv, iv = (row.dv, row.iv) if hasattr(row, "dv") else row.path_key.split("~")
        ap, sk = (iv, "FI") if dv == FI else (dv, iv)
        col = F.APPRAISAL_COLOR.get(ap, "#555"); mkr = F.PATH_SHAPE.get(sk, "o"); shapes.add(sk)
        fill = {(1, 1): "full", (1, 0): "left", (0, 1): "right",
                (0, 0): "none"}[(int(row.human_p < .05), int(row.ai_p < .05))]
        mk, = ax.plot(h, a, mkr, ms=MS + 1, mfc=col, mfcalt="white", mec=col, mew=1.1,
                      fillstyle=fill, zorder=3)
        mk.set_path_effects(marker_halo(1.5))
        items.append({"x": h, "y": a, "text": f"P{int(row.path_num)}", "artist": mk})
    ax.set_xlim(_LIM); ax.set_ylim(_LIM); ax.set_aspect("equal")
    ax.set_xlabel("Human β", fontsize=fs["label"]); ax.tick_params(labelsize=fs["tick"])
    if title:
        ax.set_title(title, fontsize=fs["title"], fontweight="bold")
    annotate_scatter(ax, items, marker_ms=MS, fontsize=fs["annot"])
    return shapes


def _beta_legend(fig, shapes, fs, ncol=6, y=-0.06):
    """Fig 8's legend, unchanged."""
    sh = [plt.Line2D([], [], marker=F.PATH_SHAPE[k], ls="none", ms=8, mfc="#cfcfcf", mec="#222",
                     mew=0.6, label=l)
          for k, l in [("SC", "SC→"), ("PA", "PA→"), ("FE", "FE→"), ("FI", "→FI")] if k in shapes]
    co = [Patch(fc=F.APPRAISAL_COLOR[k], ec="#222", lw=0.4, label=k) for k in ["TP", "CP", "SP"]]
    fil = [plt.Line2D([], [], marker="o", ls="none", ms=9, mfc="#777", mfcalt="white", mec="#777",
                      mew=1.0, fillstyle=f, label=l)
           for f, l in [("full", "both sig"), ("left", "human only"),
                        ("right", "LLM only"), ("none", "both n.s.")]]
    fig.legend(handles=sh + co + fil, loc="lower center", ncol=ncol, fontsize=fs["legend"],
               frameon=False, bbox_to_anchor=(0.5, y))


def fig_structure():
    """Fig 8 panel (a) on its own: half the canvas, same square panel."""
    fig, ax = plt.subplots(figsize=(105 * F.MM, 120 * F.MM))
    shapes = _beta_panel(ax, compute_structure_runs(ARM, "fe"), GEMMA_NAME, FS_STRUCT)
    ax.set_ylabel("LLM β", fontsize=FS_STRUCT["label"])
    _beta_legend(fig, shapes, FS_STRUCT, ncol=4, y=-0.10)
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    return _save(fig, "G2_structure")


# ---------------------------------------------------------------- G4 = direct SQ3 pathway comparison
def _parse_starred_estimate(value):
    """Return the displayed coefficient and whether that within-group path is significant."""
    token = str(value).strip().split()[0]
    return float(token.replace("*", "")), "*" in token


def _group_contrast_rows(source):
    """Build MG-vs-NMG rows for one response source from the current SI evidence table."""
    table = pd.read_csv(GROUP_STRUCTURE_DATA)
    prefix = "Human" if source == "Human survey" else "gemma"
    rows = []
    for row in table.itertuples(index=False):
        mg_beta, mg_sig = _parse_starred_estimate(getattr(row, f"{prefix}_MG"))
        nmg_beta, nmg_sig = _parse_starred_estimate(getattr(row, f"{prefix}_NMG"))
        relation = str(row.Relation).replace("→", "->")
        iv, dv = [part.strip() for part in relation.split("->")]
        rows.append({
            "source": source,
            "path_num": int(str(row.Path).replace("P", "")),
            "iv": iv,
            "dv": dv,
            "mg_beta": mg_beta,
            "nmg_beta": nmg_beta,
            "mg_sig": mg_sig,
            "nmg_sig": nmg_sig,
            "nmg_minus_mg": nmg_beta - mg_beta,
            "abs_group_gap": abs(nmg_beta - mg_beta),
        })
    return pd.DataFrame(rows)


def _group_contrast_panel(ax, rows, title, fs):
    """Plot MG beta on x and NMG beta on y; half fills encode within-group significance."""
    lo, hi = _LIM
    zero_fraction = (0 - lo) / (hi - lo)
    marker_size = 7.0
    ax.axhspan(0, hi, xmin=0, xmax=zero_fraction, color="#000", alpha=0.05, zorder=0)
    ax.axhspan(lo, 0, xmin=zero_fraction, xmax=1, color="#000", alpha=0.05, zorder=0)
    ax.plot(_LIM, _LIM, ls="--", color="#bbb", lw=0.8, zorder=0)
    ax.axhline(0, color="#eee", lw=0.8)
    ax.axvline(0, color="#eee", lw=0.8)

    items, shapes = [], set()
    for row in rows.itertuples(index=False):
        appraisal, source_key = ((row.iv, "FI") if row.dv == FI else (row.dv, row.iv))
        color = F.APPRAISAL_COLOR.get(appraisal, "#555")
        marker = F.PATH_SHAPE.get(source_key, "o")
        shapes.add(source_key)
        fill = {
            (1, 1): "full",
            (1, 0): "left",
            (0, 1): "right",
            (0, 0): "none",
        }[(int(row.mg_sig), int(row.nmg_sig))]
        artist, = ax.plot(
            row.mg_beta,
            row.nmg_beta,
            marker,
            ms=marker_size + 1,
            mfc=color,
            mfcalt="white",
            mec=color,
            mew=1.1,
            fillstyle=fill,
            zorder=3,
        )
        artist.set_path_effects(marker_halo(1.5))
        items.append({
            "x": row.mg_beta,
            "y": row.nmg_beta,
            "text": f"P{row.path_num}",
            "artist": artist,
        })

    ax.set_xlim(_LIM)
    ax.set_ylim(_LIM)
    ax.set_aspect("equal")
    ax.set_xlabel("MG β (n=148)", fontsize=fs["label"])
    ax.set_title(title, fontsize=fs["title"], fontweight="bold", pad=12)
    ax.tick_params(labelsize=fs["tick"])
    annotate_scatter(ax, items, marker_ms=marker_size, fontsize=fs["annot"])
    return shapes


def _group_contrast_legend(fig, shapes, fs, y=-0.045):
    shape_handles = [
        plt.Line2D([], [], marker=F.PATH_SHAPE[key], ls="none", ms=8,
                   mfc="#cfcfcf", mec="#222", mew=0.6, label=label)
        for key, label in [("SC", "SC→"), ("PA", "PA→"), ("FE", "FE→"), ("FI", "→FI")]
        if key in shapes
    ]
    color_handles = [
        Patch(fc=F.APPRAISAL_COLOR[key], ec="#222", lw=0.4, label=key)
        for key in ["TP", "CP", "SP"]
    ]
    fill_handles = [
        plt.Line2D([], [], marker="o", ls="none", ms=9, mfc="#777", mfcalt="white",
                   mec="#777", mew=1.0, fillstyle=fill, label=label)
        for fill, label in [
            ("full", "both sig"),
            ("left", "MG only"),
            ("right", "NMG only"),
            ("none", "both n.s."),
        ]
    ]
    fig.legend(
        handles=shape_handles + color_handles + fill_handles,
        loc="lower center",
        ncol=6,
        fontsize=fs["legend"],
        frameon=False,
        bbox_to_anchor=(0.5, y),
    )


def fig_structure_bygroup():
    """Directly compare MG and NMG paths within Human and within Gemma.

    The previous version put Human on x and Gemma on y in separate MG/NMG
    panels.  That answered within-group source correspondence, not SQ3's
    question about whether the two sources exhibit the same MG--NMG contrasts.
    """
    sources = ["Human survey", GEMMA_NAME]
    frames = [_group_contrast_rows(source) for source in sources]
    fig, axes = plt.subplots(
        1, 2, figsize=(220 * F.MM, 132 * F.MM), sharex=True, sharey=True
    )
    shapes = set()
    for panel_index, (ax, source, rows) in enumerate(zip(axes, sources, frames)):
        shapes |= _group_contrast_panel(ax, rows, source, FS_STRUCT_BG)
        ax.text(
            -0.02,
            1.04,
            f"({chr(97 + panel_index)})",
            transform=ax.transAxes,
            fontsize=FS_STRUCT_BG["panel"],
            fontweight="bold",
            va="bottom",
            ha="left",
        )
    axes[0].set_ylabel("NMG β (n=788)", fontsize=FS_STRUCT_BG["label"])
    _group_contrast_legend(fig, shapes, FS_STRUCT_BG)
    fig.tight_layout(rect=[0, 0.22, 1, 1], w_pad=2.0)

    OUT.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_csv(
        OUT / "G4_structure_bygroup_data.csv", index=False
    )
    png = OUT / "G4_structure_bygroup.png"
    svg = OUT / "G4_structure_bygroup.svg"
    fig.savefig(png, dpi=360, bbox_inches="tight", facecolor="white")
    fig.savefig(svg, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return png


def main():
    for fn in (fig_levels, fig_structure, fig_structure_bygroup):
        print(f"  wrote {fn().name}")
    print(f"-> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
