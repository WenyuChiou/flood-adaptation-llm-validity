"""The manuscript's LLM figures with the frontier column removed -- nothing else changed.

These are Fig 7-10 minus Sonnet. Not redrawn, not relabelled, not resized: same half-violin, same
mean +/- 1 SD whisker, same Welch-t stars, same beta-vs-beta grammar, same axis text ("Human",
"Human β", "LLM β", "human only", "LLM only"), same type sizes, same canvas. Everything that
governs how a panel LOOKS is imported from cross_model_3way rather than restated here, so the two
cannot drift and no wording the paper already settled can be quietly changed from this file.

  G1 fig_levels             pooled construct distributions + FI          (= Fig 7 minus Sonnet)
  G2 fig_structure          twelve paths, human beta vs LLM beta         (= Fig 8 panel (a) alone)
  G3 fig_levels_bygroup     MG vs NMG distributions                      (= Fig 9 minus Sonnet)
  G4 fig_structure_bygroup  MG vs NMG paths                              (= Fig 10 row (a)(b))
  G5 fig_cfa_retention      NEW -- per-item measurement comparison

Why a separate module rather than a flag: dropping a source is not a parameter over there. Three
sources means two half-violins to the right of the human anchor and a two-panel structure figure;
two sources means one of each, and the by-group grid loses a row. A flag threaded through those
functions would leave empty panels and legends naming a model that was not drawn.

G5 is the only new drawing, and it is the one the lineup never had. Item retention lives in
Table S13 and the main text never shows it, so the dimension on which the two sources disagree most
concretely -- which questions survive each source's own CFA -- can currently only be read by
scanning 37 rows. It reuses G2's grammar deliberately: human value on x, LLM value on y, agreement
in the marker fill.

Everything is gemma_full37: all 37 items as fielded, scored on the 23 its own CFA retains. The
human side is the published measurement model, not re-derived.

FOR THE TALK ONLY (author, 2026-08-25). The MANUSCRIPT keeps the three-way figures in
paper/main/figures/, and Sonnet stays in them -- one model is enough to carry a fourteen-slide
argument, but the paper's comparison is across models and dropping one there would remove a result.
Nothing here is cited by the manuscript and nothing here is synced into paper/main/figures/. If a
change is wanted "in the paper", it belongs in cross_model_3way, not in this file.

Run:  PYTHONPATH=. python -m floodllm.figures.human_vs_gemma
Writes to outputs/human_vs_gemma/figures/.
"""
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from floodllm.analysis.purify import LOADING_MIN
from floodllm.analysis.retention import retention_table
from floodllm.analysis.stats_providers import (
    CONS, FI, ARMS, compute_levels_spread, compute_equity, compute_structure_runs,
    compute_equity_runs,
)
from floodllm.datasets import build_survey_dataset
from floodllm.figures import style as F
from floodllm.figures._labels import annotate_scatter, marker_halo
# Every visual constant comes from the three-way module. Restating any of them here is how the
# gemma-only cut would end up saying "Surveyed β" under a figure whose sibling says "Human β".
from floodllm.figures.cross_model_3way import (
    CG, CH, FI_GAP_BYGROUP, FI_GAP_SPREAD, FS_STRUCT, FS_STRUCT_BG, FS_VIOLIN,
    GEMMA_NAME, _fi_col, _fi_colname, _star, hv,
)
from floodllm.paths import ROOT

warnings.filterwarnings("ignore")
F.apply_style()

OUT = ROOT / "outputs" / "human_vs_gemma" / "figures"
ARM = "gemma_full37"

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
    gd = {r.construct: (np.asarray(r.human_values, float), np.asarray(r.ai_values, float))
          for r in g.itertuples()}
    hum = build_survey_dataset(grouping="mgnmg")
    aig = pd.read_csv(ARMS[ARM]["singlerun_csv"])
    panels = list(CONS) + [FI]
    xpos = []
    fig, ax = plt.subplots(figsize=(11, 4.8))
    for i, c in enumerate(panels):
        x = i + (FI_GAP_SPREAD if c == FI else 0.0); xpos.append(x)
        if c == FI:
            h = np.asarray(hum["INS"], float); gg = _fi_col(aig)
        else:
            h, gg = gd[c]
        hv(ax, h, x, "L", CH[0], CH[1], 0.85, 0.17)
        hv(ax, gg, x, "R", CG[0], CG[1], 0.5, 0.13, dashed=True)
        if (gsig := _star(gg, h)):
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


# ---------------------------------------------------------------- G3 = Fig 9 minus Sonnet
def fig_levels_bygroup():
    eq = compute_equity(ARM, "fe"); sp = eq[eq.section == "spread"]
    G = {(r.construct, r.group): (np.asarray(r.human_values, float),
                                  np.asarray(r.ai_values, float)) for r in sp.itertuples()}
    hum = build_survey_dataset(grouping="mgnmg")
    aig = pd.read_csv(ARMS[ARM]["singlerun_csv"])

    def fi(df, grp, col):
        d = df[df["group"] == grp]; return np.asarray(d[col], float)

    ns = {g: int((hum["group"] == g).sum()) for g in ["MG", "NMG"]}
    panels = list(CONS) + [FI]; X = 1.3
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.6), sharey=True)
    for j, (ax, grp) in enumerate(zip(axes, ["MG", "NMG"])):
        xs = []
        for i, c in enumerate(panels):
            x = i * X + (FI_GAP_BYGROUP if c == FI else 0.0); xs.append(x)
            if c == FI:
                h = fi(hum, grp, "INS"); ga = fi(aig, grp, _fi_colname(aig))
            else:
                h, ga = G[(c, grp)]
            hv(ax, h, x, "L", CH[0], CH[1], 0.9, 0.18)
            hv(ax, ga, x, "R", CG[0], CG[1], 0.5, 0.13, dashed=True)
            if (sg := _star(ga, h)):
                ax.text(x + 0.20, 5.34, sg, color=CG[1], fontsize=FS_VIOLIN["annot"], ha="center",
                        fontweight="bold")
        ax.axvline((xs[-2] + xs[-1]) / 2, color="#bbb", ls=":", lw=1)
        ax.set_xticks(xs); ax.set_xticklabels(list(CONS) + ["FI"], fontsize=FS_VIOLIN["tick"])
        ax.tick_params(axis="y", labelsize=FS_VIOLIN["tick"])
        ax.set_ylim(0.8, 5.55); ax.set_xlim(-0.8, xs[-1] + 0.7)
        ax.set_title(f"{grp} (n={ns[grp]})", fontsize=FS_VIOLIN["title"], fontweight="bold")
        ax.text(-0.01, 1.05, f"({chr(97 + j)})", transform=ax.transAxes,
                fontsize=FS_VIOLIN["panel"], fontweight="bold", va="bottom", ha="left")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Score per household (1–5)", fontsize=FS_VIOLIN["label"])
    fig.legend(handles=LEG, loc="upper center", ncol=2, frameon=False,
               fontsize=FS_VIOLIN["legend"], bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return _save(fig, "G3_levels_bygroup")


# ---------------------------------------------------------------- G4 = Fig 10 top row
def fig_structure_bygroup():
    eq = compute_equity_runs(ARM, "fe")
    hum = build_survey_dataset(grouping="mgnmg")
    fig, axes = plt.subplots(1, 2, figsize=(190 * F.MM, 105 * F.MM), sharex=True, sharey=True)
    shapes = set()
    for j, (ax, grp) in enumerate(zip(axes, ["MG", "NMG"])):
        n = int((hum["group"] == grp).sum())
        rows = eq[(eq.section == "structure") & (eq.group == grp)]
        shapes |= _beta_panel(ax, rows, f"{grp} (n={n})", FS_STRUCT_BG)
        ax.text(-0.02, 1.04, f"({chr(97 + j)})", transform=ax.transAxes,
                fontsize=FS_STRUCT_BG["panel"], fontweight="bold", va="bottom", ha="left")
    axes[0].set_ylabel("LLM β", fontsize=FS_STRUCT_BG["label"])
    _beta_legend(fig, shapes, FS_STRUCT_BG)
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    return _save(fig, "G4_structure_bygroup")


# ---------------------------------------------------------------- G5 the measurement comparison
# Marker fill carries the same meaning as in G2/G4: filled = both sources keep the item, left half =
# human only, right half = LLM only, hollow = neither. The two dashed lines are the retention
# threshold, so the four regions they cut ARE the four verdicts -- an item's position and its fill
# say the same thing twice, which is what makes a disagreement visible rather than merely encoded.
_VERDICT_FILL = {"both": "full", "human only": "left", "model only": "right", "neither": "none"}


def fig_cfa_retention():
    table, _ = retention_table(ARM)
    n_runs = int(table["n_runs"].iloc[0])
    lim = (-0.55, 1.02)
    f0 = (LOADING_MIN - lim[0]) / (lim[1] - lim[0])

    fig, ax = plt.subplots(figsize=(150 * F.MM, 150 * F.MM))
    ax.axvspan(LOADING_MIN, lim[1], ymin=0, ymax=f0, color="#000", alpha=0.05, zorder=0)
    ax.axhspan(LOADING_MIN, lim[1], xmin=0, xmax=f0, color="#000", alpha=0.05, zorder=0)
    ax.plot(lim, lim, ls="--", color="#ddd", lw=0.8, zorder=0)
    ax.axhline(0, color="#eee", lw=0.8); ax.axvline(0, color="#eee", lw=0.8)
    ax.axvline(LOADING_MIN, ls=(0, (4, 3)), color="#888", lw=1.0, zorder=1)
    ax.axhline(LOADING_MIN, ls=(0, (4, 3)), color="#888", lw=1.0, zorder=1)

    items = []
    for row in table.itertuples(index=False):
        h, a = row.human_loading, row.gen_loading_median
        if not (np.isfinite(h) and np.isfinite(a)):
            continue
        # CONSTRUCT_COLOR, not APPRAISAL_COLOR: the latter covers only TP/CP/SP, so social capital
        # and place attachment -- half the instrument -- would both render in the same fallback grey.
        col = F.CONSTRUCT_COLOR.get(row.construct, "#555")
        mk, = ax.plot(h, a, "o", ms=8, mfc=col, mfcalt="white", mec=col, mew=1.2,
                      fillstyle=_VERDICT_FILL[row.verdict], zorder=3)
        mk.set_path_effects(marker_halo(1.5))
        # Label everything EXCEPT the items both sources keep. Those twenty sit in one dense blob in
        # the top-right corner, where the labels collided into an unreadable pile, and they are the
        # agreement this figure is not about. The seventeen that are named are the whole finding.
        if row.verdict != "both":
            items.append({"x": h, "y": a, "text": row.item.replace("Q", ""), "artist": mk})
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
    ax.set_xlabel("Human λ", fontsize=FS_STRUCT["label"])
    ax.set_ylabel(f"LLM λ (median of {n_runs} runs)", fontsize=FS_STRUCT["label"])
    ax.tick_params(labelsize=FS_STRUCT["tick"])
    ax.text(LOADING_MIN + 0.02, lim[0] + 0.03, f"retention threshold λ = {LOADING_MIN:.2f}",
            fontsize=FS_STRUCT["annot"], color="#666", rotation=90, va="bottom")
    annotate_scatter(ax, items, marker_ms=8, fontsize=FS_STRUCT["annot"])

    co = [Patch(fc=F.CONSTRUCT_COLOR[k], ec="#222", lw=0.4, label=k) for k in CONS]
    fil = [plt.Line2D([], [], marker="o", ls="none", ms=9, mfc="#777", mfcalt="white", mec="#777",
                      mew=1.0, fillstyle=f, label=l)
           for f, l in [("full", "kept by both (unlabelled)"), ("left", "human only"),
                        ("right", "LLM only"), ("none", "dropped by both")]]
    fig.legend(handles=co, loc="lower center", ncol=5, fontsize=FS_STRUCT["legend"],
               frameon=False, bbox_to_anchor=(0.5, 0.02), title="construct")
    fig.legend(handles=fil, loc="lower center", ncol=4, fontsize=FS_STRUCT["legend"],
               frameon=False, bbox_to_anchor=(0.5, -0.045), title="retained by")
    fig.tight_layout(rect=[0, 0.09, 1, 1])
    return _save(fig, "G5_cfa_retention")


def summary():
    """The counts a caption for G5 needs, computed rather than remembered."""
    table, _ = retention_table(ARM)
    v = table["verdict"].value_counts()
    print(f"  {len(table)} fielded items | human keeps {int(table.human_kept.sum())}, "
          f"{GEMMA_NAME} keeps {int((table.gen_kept_runs > table.n_runs / 2).sum())}")
    for k in ("both", "human only", "model only", "neither"):
        print(f"    {k:12} {int(v.get(k, 0)):2}")
    neg = table[table.gen_loading_median < 0]
    if len(neg):
        print(f"  loads NEGATIVE for {GEMMA_NAME} on {len(neg)} item(s): "
              + ", ".join(f"{r.item} ({r.gen_loading_median:+.2f} vs {r.human_loading:+.2f})"
                          for r in neg.itertuples(index=False)))


def main():
    for fn in (fig_levels, fig_structure, fig_levels_bygroup, fig_structure_bygroup,
               fig_cfa_retention):
        print(f"  wrote {fn().name}")
    print(f"-> {OUT.relative_to(ROOT)}")
    summary()


if __name__ == "__main__":
    main()
