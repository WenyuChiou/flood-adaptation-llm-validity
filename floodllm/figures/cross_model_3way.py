"""Definitive paper comparisons (Human | Gemma 4:12B | Claude Sonnet 4.6).

Consolidates the three comparison figures into one reproducible builder. They were
previously generated ad-hoc (no committed source); this module restores the
outputs/ -> regenerable contract the paper README assumes.

  Fig 7  fig_levels_spread_3way    pooled construct distributions + FI (variance compression)
  Fig 8  fig_structure_2panel      path-coefficient concordance, gemma | sonnet
  Group fig_structure_bygroup      MG vs NMG group-specific structure concordance

The old ``fig_levels_bygroup_3way`` layout compared Human with each LLM separately
inside MG and NMG panels.  It did not directly show whether the MG--NMG difference
seen in one response source was present in another, so it is retained only as a
legacy callable and is not produced by :func:`main`.  The direct within-source
MG--NMG comparison is built by :mod:`floodllm.figures.group_difference`.

Run:  PYTHONPATH=. python -m floodllm.figures.cross_model_3way
Writes PNG to outputs/gemma_vs_sonnet/figures/ and syncs to paper/main/figures/.

Two knobs gather the layout choices the paper iterates on:
  FS_VIOLIN/FS_STRUCT/FS_STRUCT_BG -> type sizes, one dict per figure (canvas size and panel
                      count differ a lot across Fig 7/8/9/10, so sizes are tuned per figure,
                      not shared).
  FI_GAP_*         -> how far the single-action insurance panel sits from the five
                      multi-item constructs (kept slightly apart + a dotted rule,
                      because FI is one action item, not a coherent construct).
"""
import shutil
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.stats import ttest_ind

from floodllm import config, paths
from floodllm.datasets import build_survey_dataset, load_llm_dataset
from floodllm.analysis.stats_providers import (
    CONS, FI, ARMS,
    compute_levels_spread, compute_equity, compute_structure_runs, compute_equity_runs,
)
from floodllm.analysis.multiplicity import holm_adjust, significance_label
from floodllm.figures import style as F
from floodllm.figures._labels import annotate_scatter, marker_halo
from floodllm.paths import ROOT

warnings.filterwarnings("ignore")
F.apply_style()

OUT = ROOT / "outputs" / "gemma_vs_sonnet" / "figures"
PAPER = ROOT / "paper" / "main" / "figures"
# No SM constant. This module used to declare one, and its finish message told the author that Fig 9
# had been copied into the supplement -- which it never did: nothing ever assigned to it, and the
# supplement carries no images at all (build_sm_document assembles twenty table and text exhibits;
# the .docx has no media entries). The stale claim outlived the design that motivated it.
# The arms these figures report, and the names their captions use.
#
# GEMMA moved to the survey-faithful arm on 2026-08-20, when its ten runs finished. The old
# "nothink" arm answered the 24 items the HUMAN measurement model had already retained, which
# hands the model a purified instrument no respondent ever saw; gemma_survey answers all 37 items
# as fielded and is scored on the 23 its own CFA keeps. Every SI table already reported that arm,
# so leaving the figures on "nothink" meant Fig 7-10 and Tables S9-S16 described different data
# under the same model name -- the failure this repo keeps finding, and the reason the arm is
# named in one place.
#
# SONNET deliberately stays on the earlier arm: it was elicited on the human-retained 24, so it is
# NOT on the same footing, and the captions and the SI footnotes say so. sonnet_survey is
# configured and has not been run.
#
# The item set is NOT passed here. compute_levels_spread / compute_equity / compute_structure_runs
# resolve it per arm through stats_providers._arm_item_set, so a full-instrument arm is scored on
# its own retained items even when the caller says nothing.
GEMMA, SONNET = "gemma_survey", "sonnet46_nothink"
# Prose names, matching the manuscript's figure captions. The raw identifiers belong in Table S5,
# where the exact model string is the point.
GEMMA_NAME = "Gemma 4:12B"
SONNET_NAME = "Claude Sonnet 4.6"


def sonnet_display_name(arm):
    """Describe the instrument of the selected Sonnet arm."""
    suffix = "\n(legacy 24-item arm)" if ARMS[arm].get("legacy", False) else ""
    return SONNET_NAME + suffix


def _fi_colname(df):
    """Name of the elicited insurance column for this arm.

    Presence is not enough -- an all-NaN column of the preferred name would win and discard a
    populated one further down the list, and hv() would then silently skip that half-violin with
    only a warning: a wrong figure rather than an error. Same rule datasets.load_llm_dataset
    applies, so the figure and the SEM cannot disagree about which column is the outcome."""
    for col in config.INSURANCE_LLM_COLS:
        if col in df.columns and df[col].notna().any():
            return col
    raise KeyError(
        f"no usable insurance column; have "
        f"{sorted(c for c in df.columns if c.startswith('action_'))}")


def _fi_col(df):
    """The elicited insurance column, whatever this arm called it.

    Arms disagree: the committed ones wrote action_insurance, the survey-faithful one asks the
    questionnaire's own item and writes action_fi. Hardcoding either name makes this module
    KeyError on the other arm."""
    return np.asarray(df[_fi_colname(df)], float)

# (fill, edge) per source
CH = ("#C9C9C9", "#444")     # human anchor
CG = ("#9ecae1", "#1f6fb4")  # gemma
CS = ("#fcae91", "#cb2d22")  # sonnet

# tunable type sizes -- one dict PER figure, not one shared across all four. Canvas size and panel
# count differ a lot (11x4.8in/1 panel -> 7.5x7.9in/4 dense panels), so a single point size reads
# either too small on the wide violin figures or too cramped on the dense 4-panel structure grid.
# Same role names in every dict (tick/label/title/legend/annot[/panel]) so the figure functions stay
# interchangeable; only the values are tuned per figure.
FS_VIOLIN = dict(tick=15, label=16, title=18, legend=14, annot=13, panel=17)     # Fig 7 (1 panel), Fig 10 (2 wide panels)
FS_STRUCT = dict(tick=12, label=13, title=15, legend=11, annot=9, panel=15)      # Fig 8 (2 panels)
FS_STRUCT_BG = dict(tick=11, label=12, title=14, legend=10, annot=8, panel=12)   # Fig 9 (4 dense panels)

# extra horizontal offset that sets FI apart from the 5 multi-item constructs
FI_GAP_SPREAD = 0.18    # Fig 7 (base construct spacing = 1.0)
FI_GAP_BYGROUP = 0.15   # Fig 9 (base construct spacing = X below)

def comparison_legend(sonnet=SONNET):
    return [Patch(fc=CH[0], ec=CH[1], label="Human"),
            Patch(fc=CG[0], ec=CG[1], ls="--", label=GEMMA_NAME),
            Patch(fc=CS[0], ec=CS[1], ls="--", label=sonnet_display_name(sonnet))]


LEG = comparison_legend()


def hv(ax, d, pos, side, face, edge, alpha, medoff, dashed=False, w=0.8):
    """One half-violin (clipped to L or R of pos) + mean line + +/-1 SD whisker (always visible;
    the whisker length reads as the between-household spread, so the LLM compression shows directly)."""
    d = np.asarray(d, float)
    d = d[~np.isnan(d)]
    if len(d) < 2:
        warnings.warn(f"hv(): {len(d)} non-NaN values at pos={pos}; panel skipped", stacklevel=2)
        return
    vp = ax.violinplot([d], positions=[pos], showextrema=False, widths=w)
    for b in vp["bodies"]:
        v = b.get_paths()[0].vertices
        v[:, 0] = np.clip(v[:, 0], -np.inf, pos) if side == "L" else np.clip(v[:, 0], pos, np.inf)
        b.set_facecolor(face); b.set_edgecolor(edge); b.set_alpha(alpha); b.set_linewidth(1.0)
        if dashed:
            b.set_linestyle((0, (4, 2)))
    m = np.mean(d); sd = np.std(d, ddof=1); sgn = -1 if side == "L" else 1
    ax.hlines(m, pos, pos + sgn * 0.34, color=edge, lw=2.0, zorder=7)          # mean
    ax.vlines(pos + sgn * medoff, m - sd, m + sd, color=edge, lw=1.1, zorder=7)  # +/-1 SD


def _star(ai, h):
    ai = np.asarray(ai, float); h = np.asarray(h, float)
    ai = ai[~np.isnan(ai)]; h = h[~np.isnan(h)]
    if len(ai) < 2 or len(h) < 2:
        return None
    p = ttest_ind(ai, h, equal_var=False)[1]
    return significance_label(p)


def _save(fig, stem, dest=None):
    """dest=None -> the manuscript figure set, written via the shared OUT directory.

    An explicit dest redirects BOTH writes. OUT is not scratch space: paper/sync_assets.sh treats
    outputs/gemma_vs_sonnet/figures/ as the single source of truth for Fig 7-10 and copies from it
    into paper/main/figures/ on every run. Writing a preview there while redirecting only the copy
    would leave the next unrelated sync to push that preview into the manuscript — protecting the
    direct write and not the shared intermediate is not protection."""
    out = OUT if dest is None else dest
    dest = PAPER if dest is None else dest
    # PNG only (no vector PDF) -- per author preference for the paper figure set.
    out.mkdir(parents=True, exist_ok=True)
    dest.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{stem}.png", dpi=200, bbox_inches="tight")
    if out != dest:
        shutil.copy(out / f"{stem}.png", dest / f"{stem}.png")


def adjusted_pooled_mean_pvalues(panel_values):
    """Use one fixed Human--Gemma/Sonnet family for paper and talk cuts."""
    raw_p = []
    for _, human, gemma, sonnet in panel_values:
        raw_p.extend([
            float(ttest_ind(gemma, human, equal_var=False, nan_policy="omit").pvalue),
            float(ttest_ind(sonnet, human, equal_var=False, nan_policy="omit").pvalue),
        ])
    adjusted = holm_adjust(raw_p)
    return {
        (construct, source): float(adjusted[2 * index + offset])
        for index, (construct, *_values) in enumerate(panel_values)
        for offset, source in enumerate(("gemma", "sonnet"))
    }


def fig_spread(gemma=GEMMA, sonnet=SONNET, dest=None):
    """Fig 7: pooled distributions, Human vs gemma vs sonnet, FI panel set apart."""
    g = compute_levels_spread(gemma); s = compute_levels_spread(sonnet)
    gd = {r.construct: (np.asarray(r.human_values, float), np.asarray(r.ai_values, float)) for r in g.itertuples()}
    sd_ = {r.construct: np.asarray(r.ai_values, float) for r in s.itertuples()}
    hum = build_survey_dataset(grouping="mgnmg")
    aig = load_llm_dataset(ARMS[gemma]["singlerun_csv"]); ais = load_llm_dataset(ARMS[sonnet]["singlerun_csv"])
    panels = list(CONS) + [FI]; xpos = []
    panel_values = []
    for c in panels:
        if c == FI:
            h = np.asarray(hum["INS"], float)
            gg = _fi_col(aig); ss = _fi_col(ais)
        else:
            h, gg = gd[c]; ss = sd_[c]
        panel_values.append((c, h, gg, ss))
    adjusted_p = adjusted_pooled_mean_pvalues(panel_values)

    fig, ax = plt.subplots(figsize=(11, 4.8))
    for i, (c, h, gg, ss) in enumerate(panel_values):
        x = i + (FI_GAP_SPREAD if c == FI else 0.0); xpos.append(x)
        hv(ax, h, x, "L", CH[0], CH[1], 0.85, 0.17)
        hv(ax, gg, x, "R", CG[0], CG[1], 0.5, 0.13, dashed=True)
        hv(ax, ss, x, "R", CS[0], CS[1], 0.5, 0.30, dashed=True)
        gsig = significance_label(adjusted_p[(c, "gemma")])
        ssig = significance_label(adjusted_p[(c, "sonnet")])
        if gsig:
            ax.text(x + 0.20, 5.34, gsig, color=CG[1], fontsize=FS_VIOLIN["annot"], ha="center", fontweight="bold")
        if ssig:
            ax.text(x + 0.20, 5.14, ssig, color=CS[1], fontsize=FS_VIOLIN["annot"], ha="center", fontweight="bold")
    ax.axvline((xpos[-2] + xpos[-1]) / 2, color="#bbb", ls=":", lw=1)
    ax.set_xticks(xpos); ax.set_xticklabels(list(CONS) + ["FI"], fontsize=FS_VIOLIN["tick"])
    ax.tick_params(axis="y", labelsize=FS_VIOLIN["tick"])
    ax.set_ylim(0.8, 5.5); ax.set_ylabel("Score per household (1–5)", fontsize=FS_VIOLIN["label"])
    ax.spines[["top", "right"]].set_visible(False)
    fig.legend(handles=comparison_legend(sonnet), loc="upper center", ncol=3, frameon=False, fontsize=FS_VIOLIN["legend"], bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    _save(fig, "fig_levels_spread_3way", dest); plt.close(fig)


def fig_bygroup(gemma=GEMMA, sonnet=SONNET, dest=None):
    """Fig 10: MG vs NMG by-group distributions + FI, AI-vs-human significance stars."""
    def bg(arm):
        eq = compute_equity(arm, "fe"); sp = eq[eq.section == "spread"]
        return {(r.construct, r.group): (np.asarray(r.human_values, float), np.asarray(r.ai_values, float)) for r in sp.itertuples()}
    G = bg(gemma); S = bg(sonnet)
    hum = build_survey_dataset(grouping="mgnmg")
    aig = load_llm_dataset(ARMS[gemma]["singlerun_csv"]); ais = load_llm_dataset(ARMS[sonnet]["singlerun_csv"])

    def fi(df, grp, col):
        d = df[df["group"] == grp]; return np.asarray(d[col], float)

    ns = {g: int((hum["group"] == g).sum()) for g in ["MG", "NMG"]}
    panels = list(CONS) + [FI]; X = 1.3
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.6), sharey=True)
    for j, (ax, grp) in enumerate(zip(axes, ["MG", "NMG"])):
        n = ns[grp]
        xs = []
        for i, c in enumerate(panels):
            x = i * X + (FI_GAP_BYGROUP if c == FI else 0.0); xs.append(x)
            if c == FI:
                h = fi(hum, grp, "INS")
                gcol = _fi_colname(aig); scol = _fi_colname(ais)
                ga = fi(aig, grp, gcol); sa = fi(ais, grp, scol)
            else:
                h, ga = G[(c, grp)]; _, sa = S[(c, grp)]
            hv(ax, h, x, "L", CH[0], CH[1], 0.9, 0.18)
            hv(ax, ga, x, "R", CG[0], CG[1], 0.5, 0.13, dashed=True)
            hv(ax, sa, x, "R", CS[0], CS[1], 0.5, 0.30, dashed=True)
            sg = _star(ga, h); ss = _star(sa, h)
            if sg:
                ax.text(x + 0.20, 5.34, sg, color=CG[1], fontsize=FS_VIOLIN["annot"], ha="center", fontweight="bold")
            if ss:
                ax.text(x + 0.20, 5.12, ss, color=CS[1], fontsize=FS_VIOLIN["annot"], ha="center", fontweight="bold")
        ax.axvline((xs[-2] + xs[-1]) / 2, color="#bbb", ls=":", lw=1)
        ax.set_xticks(xs); ax.set_xticklabels(list(CONS) + ["FI"], fontsize=FS_VIOLIN["tick"])
        ax.tick_params(axis="y", labelsize=FS_VIOLIN["tick"])
        ax.set_ylim(0.8, 5.55); ax.set_xlim(-0.8, xs[-1] + 0.7)
        ax.set_title(f"{grp} (n={n})", fontsize=FS_VIOLIN["title"], fontweight="bold")
        ax.text(-0.01, 1.05, f"({chr(97 + j)})", transform=ax.transAxes, fontsize=FS_VIOLIN["panel"],
                fontweight="bold", va="bottom", ha="left")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Score per household (1–5)", fontsize=FS_VIOLIN["label"])
    fig.legend(handles=comparison_legend(sonnet), loc="upper center", ncol=3, frameon=False, fontsize=FS_VIOLIN["legend"], bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save(fig, "fig_levels_bygroup_3way", dest); plt.close(fig)


def fig_structure(gemma=GEMMA, sonnet=SONNET, dest=None):
    """Fig 8: path-coefficient concordance, Human beta (x) vs LLM beta (y)."""
    lim = (-0.80, 1.0); MS = 7.0; lo, hi = lim; f0 = (0 - lo) / (hi - lo)

    def panel(ax, stats, title):
        ax.axhspan(0, hi, xmin=0, xmax=f0, color="#000", alpha=0.05, zorder=0)
        ax.axhspan(lo, 0, xmin=f0, xmax=1, color="#000", alpha=0.05, zorder=0)
        ax.plot(lim, lim, ls="--", color="#bbb", lw=0.8, zorder=0)
        ax.axhline(0, color="#eee", lw=0.8); ax.axvline(0, color="#eee", lw=0.8)
        items = []; shapes = set()
        for row in stats.itertuples(index=False):
            iv, dv, h, a = row.iv, row.dv, row.human_beta, row.ai_beta
            if not (np.isfinite(h) and np.isfinite(a)):
                continue
            ap, sk = (iv, "FI") if dv == FI else (dv, iv)
            col = F.APPRAISAL_COLOR.get(ap, "#555"); mkr = F.PATH_SHAPE.get(sk, "o"); shapes.add(sk)
            fs = {(1, 1): "full", (1, 0): "left", (0, 1): "right", (0, 0): "none"}[(int(row.human_p < .05), int(row.ai_p < .05))]
            mk, = ax.plot(h, a, mkr, ms=MS + 1, mfc=col, mfcalt="white", mec=col, mew=1.1, fillstyle=fs, zorder=3)
            mk.set_path_effects(marker_halo(1.5))
            items.append({"x": h, "y": a, "text": f"P{row.path_num}", "artist": mk})
        ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
        ax.set_xlabel("Human β", fontsize=FS_STRUCT["label"]); ax.tick_params(labelsize=FS_STRUCT["tick"])
        ax.set_title(title, fontsize=FS_STRUCT["title"], fontweight="bold")
        annotate_scatter(ax, items, marker_ms=MS, fontsize=FS_STRUCT["annot"])
        return shapes

    fig, axes = plt.subplots(1, 2, figsize=(210 * F.MM, 120 * F.MM))
    shapes = panel(axes[0], compute_structure_runs(gemma, "fe"), GEMMA_NAME)
    shapes |= panel(axes[1], compute_structure_runs(sonnet, "fe"), sonnet_display_name(sonnet))
    for j, ax in enumerate(axes):
        ax.text(-0.02, 1.04, f"({chr(97 + j)})", transform=ax.transAxes, fontsize=FS_STRUCT["panel"],
                fontweight="bold", va="bottom", ha="left")
    axes[0].set_ylabel("LLM β", fontsize=FS_STRUCT["label"])
    sh = [plt.Line2D([], [], marker=F.PATH_SHAPE[k], ls="none", ms=8, mfc="#cfcfcf", mec="#222", mew=0.6, label=l)
          for k, l in [("SC", "SC→"), ("PA", "PA→"), ("FE", "FE→"), ("FI", "→FI")] if k in shapes]
    co = [Patch(fc=F.APPRAISAL_COLOR[k], ec="#222", lw=0.4, label=k) for k in ["TP", "CP", "SP"]]
    fil = [plt.Line2D([], [], marker="o", ls="none", ms=9, mfc="#777", mfcalt="white", mec="#777", mew=1.0, fillstyle=f, label=l)
           for f, l in [("full", "both sig"), ("left", "human only"), ("right", "LLM only"), ("none", "both n.s.")]]
    fig.legend(handles=sh + co + fil, loc="lower center", ncol=6, fontsize=FS_STRUCT["legend"], frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    _save(fig, "fig_structure_2panel", dest); plt.close(fig)


def fig_structure_bygroup(gemma=GEMMA, sonnet=SONNET, dest=None):
    """Main-text figure (Fig 9, paired with the pooled-structure Fig 8): by-group (MG vs NMG)
    path-coefficient concordance, Human beta (x) vs LLM beta (y), one row per model. MG (n~148) is
    power-limited: non-estimable paths are dropped (blank) and the MG structure is read with that
    caveat, not as a robust tested between-group structural claim (between-group chi-square stays moot).
    Same visual grammar as Fig 8 (shape = predictor, colour = appraisal outcome, fill = sig pattern).
    LLM betas are the MEDIAN across the 10 runs, matching Fig 8 and the by-group structural SI
    table (si_numbering key "structure_bygroup"; paper/si_numbering.py owns its number)."""
    lim = (-0.80, 1.0); MS = 7.0; lo, hi = lim; f0 = (0 - lo) / (hi - lo)

    def panel(ax, rows, title):
        ax.axhspan(0, hi, xmin=0, xmax=f0, color="#000", alpha=0.05, zorder=0)
        ax.axhspan(lo, 0, xmin=f0, xmax=1, color="#000", alpha=0.05, zorder=0)
        ax.plot(lim, lim, ls="--", color="#bbb", lw=0.8, zorder=0)
        ax.axhline(0, color="#eee", lw=0.8); ax.axvline(0, color="#eee", lw=0.8)
        items = []; shapes = set()
        for row in rows.itertuples(index=False):
            dv, iv = row.path_key.split("~")
            h, a = row.human_beta, row.ai_beta
            if not (np.isfinite(h) and np.isfinite(a)):
                continue
            ap, sk = (iv, "FI") if dv == FI else (dv, iv)
            col = F.APPRAISAL_COLOR.get(ap, "#555"); mkr = F.PATH_SHAPE.get(sk, "o"); shapes.add(sk)
            fs = {(1, 1): "full", (1, 0): "left", (0, 1): "right", (0, 0): "none"}[(int(row.human_p < .05), int(row.ai_p < .05))]
            mk, = ax.plot(h, a, mkr, ms=MS + 1, mfc=col, mfcalt="white", mec=col, mew=1.1, fillstyle=fs, zorder=3)
            mk.set_path_effects(marker_halo(1.5))
            items.append({"x": h, "y": a, "text": f"P{int(row.path_num)}", "artist": mk})
        ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
        if title:
            ax.set_title(title, fontsize=FS_STRUCT_BG["title"], fontweight="bold")
        ax.tick_params(labelsize=FS_STRUCT_BG["tick"])
        annotate_scatter(ax, items, marker_ms=MS, fontsize=FS_STRUCT_BG["annot"])
        return shapes

    # median across the 10 runs -- same estimator as the pooled Fig 8 (compute_structure_runs) and
    # as the "structure_bygroup" SI table, which reports these very betas. (Was compute_equity =
    # run 1, which made this figure contradict that table on 3 paths' significance verdict.) Path
    # betas are per-run scalars, so a median across independently fitted runs does NOT shrink
    # within-run dispersion -- unlike the LEVELS figures (Fig 7/10/11), which must stay single-run
    # or they would fake compression.
    eqg = compute_equity_runs(gemma, "fe"); eqs = compute_equity_runs(sonnet, "fe")

    def st(eq, grp):
        return eq[(eq.section == "structure") & (eq.group == grp)]

    fig, axes = plt.subplots(2, 2, figsize=(190 * F.MM, 200 * F.MM), sharex=True, sharey=True)
    shapes = set()
    letters = iter("abcd")
    for r, eq in [(0, eqg), (1, eqs)]:
        for c, grp in [(0, "MG"), (1, "NMG")]:
            ax = axes[r, c]
            shapes |= panel(ax, st(eq, grp), "")
            ax.text(-0.02, 1.04, f"({next(letters)})", transform=ax.transAxes, fontsize=FS_STRUCT_BG["panel"],
                    fontweight="bold", va="bottom", ha="left")
    for c, grp in [(0, "MG"), (1, "NMG")]:
        n = int(st(eqg, grp)["human_n"].iloc[0])
        axes[0, c].set_title(f"{grp} (n={n})", fontsize=FS_STRUCT_BG["title"], fontweight="bold")
        axes[1, c].set_xlabel("Human β", fontsize=FS_STRUCT_BG["label"])
    axes[0, 0].set_ylabel(f"{GEMMA_NAME}\nLLM β", fontsize=FS_STRUCT_BG["label"], fontweight="bold")
    axes[1, 0].set_ylabel(f"{sonnet_display_name(sonnet)}\nLLM β", fontsize=FS_STRUCT_BG["label"], fontweight="bold")
    sh = [plt.Line2D([], [], marker=F.PATH_SHAPE[k], ls="none", ms=8, mfc="#cfcfcf", mec="#222", mew=0.6, label=l)
          for k, l in [("SC", "SC→"), ("PA", "PA→"), ("FE", "FE→"), ("FI", "→FI")] if k in shapes]
    co = [Patch(fc=F.APPRAISAL_COLOR[k], ec="#222", lw=0.4, label=k) for k in ["TP", "CP", "SP"]]
    fil = [plt.Line2D([], [], marker="o", ls="none", ms=9, mfc="#777", mfcalt="white", mec="#777", mew=1.0, fillstyle=f, label=l)
           for f, l in [("full", "both sig"), ("left", "human only"), ("right", "LLM only"), ("none", "both n.s.")]]
    fig.legend(handles=sh + co + fil, loc="lower center", ncol=6, fontsize=FS_STRUCT_BG["legend"], frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    _save(fig, "fig_structure_bygroup", dest); plt.close(fig)


def main(gemma=GEMMA, sonnet=SONNET, dest=None):
    fig_spread(gemma, sonnet, dest)
    fig_structure(gemma, sonnet, dest)
    fig_structure_bygroup(gemma, sonnet, dest)
    print(f"rebuilt definitive source-comparison figures for {GEMMA_NAME} ({gemma}) "
          f"vs {sonnet_display_name(sonnet)} ({sonnet}) "
          f"-> {PAPER.relative_to(ROOT)}; source: {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
