"""Shared paper-ready figure style — FIGURE_PLAN §1 (lock once, reuse).

Elsevier/IJDRR: vector PDF + embedded TrueType, Okabe-Ito colorblind-safe,
fixed construct colors, human = dark anchor / LLM = open accent (never
red/green pass-fail), mandatory CIs, declarative captions. Import in every
paper figure script. Run from repo root: python src/make_paper_figs.py
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt  # noqa: F401  (re-exported for figure scripts)

from floodllm.paths import OUTPUT_DIR

# --- Okabe-Ito palette (colorblind-safe; grayscale-separable) ---
OI = dict(orange="#E69F00", sky="#56B4E9", green="#009E73", yellow="#F0E442",
          blue="#0072B2", vermillion="#D55E00", purple="#CC79A7", black="#000000")

# fixed construct hue (PMT/PADM); SP yellow gets a dark edge
CONSTRUCT_COLOR = {"SC": OI["green"], "PA": OI["purple"], "TP": OI["blue"],
                   "CP": OI["vermillion"], "SP": OI["yellow"], "INS": "#333333", "FE": OI["sky"]}
CONSTRUCT_EDGE = {"SP": "#8a7d00"}
CONS_ORDER = ["SC", "PA", "TP", "CP", "SP"]
CONSTRUCT_FULL = {"SC": "social capital", "PA": "place attachment", "TP": "threat perception",
                  "CP": "coping perception", "SP": "stakeholder perception", "INS": "insurance intention",
                  "FE": "flood experience"}

# Path encoding for the beta-vs-beta scatters (structure + equity): every path involves exactly
# one appraisal (TP/CP/SP) -> COLOUR; the OTHER end is the source antecedent (SC/PA/FE) for the
# antecedent->appraisal layer, or FI for the appraisal->insurance layer -> SHAPE.
PATH_SHAPE = {"SC": "o", "PA": "s", "FE": "D", "FI": "^"}
APPRAISAL_COLOR = {c: CONSTRUCT_COLOR[c] for c in ("TP", "CP", "SP")}

# human = anchor (dark, solid, filled); LLM = instrument (accent, dashed, open)
HUMAN = dict(color="#222222", mfc="#222222", marker="o", ls="-")
LLM = dict(color=OI["orange"], mfc="white", marker="o", ls="--")

MM = 1 / 25.4
W1, W15, W2 = 90 * MM, 140 * MM, 190 * MM   # Elsevier single / 1.5 / double-column (inches)
OUTDIR = f"{OUTPUT_DIR}/paper_figs"


def apply_style():
    mpl.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.6, "lines.linewidth": 1.2, "lines.markersize": 5,
        "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
        "axes.grid": False, "legend.frameon": False,
    })


def ccolor(c):
    return CONSTRUCT_COLOR.get(c, "#777777")


def cedge(c):
    return CONSTRUCT_EDGE.get(c, "none")


def legend_above(ax, handles=None, ncol=2, loc="lower center", y=1.0):
    """Place the legend OUTSIDE the data region (just above the axes), so it can
    never overlap the plotted data. Titles go in the caption, not the figure."""
    kw = dict(loc=loc, bbox_to_anchor=(0.5, y), ncol=ncol, frameon=False,
              fontsize=7, handletextpad=0.4, columnspacing=1.3, borderaxespad=0.15)
    return ax.legend(handles=handles, **kw) if handles is not None else ax.legend(**kw)


def panel(ax, letter):
    """Minimal panel identifier (NOT a title) — top-left, outside the data."""
    ax.text(-0.02, 1.04, f"({letter})", transform=ax.transAxes, fontsize=9,
            fontweight="bold", va="bottom", ha="left")


def preliminary_flag(ax, text="PRELIMINARY  e4b, n=937; single model (pending phi4)"):
    ax.text(0.985, 0.02, text, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=6, color="#7a7a7a", style="italic",
            bbox=dict(boxstyle="round,pad=0.25", fc="#f5f5f5", ec="#b5b5b5", lw=0.4))


def mark_preliminary(artists):
    """Hatch + lower opacity for a list of bars/patches (the 'not settled' cue)."""
    for a in np.atleast_1d(artists):
        try:
            a.set_hatch("////")
            a.set_alpha(0.6)
        except Exception:
            pass


def save(fig, stem, model="figure3"):
    """Write outputs/<model>/paper_figs/<stem>.pdf + .png, routing SI (think-arm) figures
    into a paper_figs/si/ subfolder so the main-text (score-only / nothink) figures sit
    alone in paper_figs/.

    The caller owns the arm/tag suffix: main-text figures pass a tag-free stem
    (e.g. "fig_structure_full") or the explicit nothink tag ("..._fiwg12bD3nt"); SI variants
    pass the think tag ("..._fiwg12bD3"). A stem ending in the think tag (but NOT the "...nt"
    nothink tag) is the SI signal.

    model routes the output folder for the two-model comparison:
    outputs/figure3/paper_figs (no-FE baseline) vs outputs/fe/paper_figs (FE-augmented)."""
    is_si = stem.endswith("_fiwg12bD3")   # think-arm tag; nothink ends "..._fiwg12bD3nt" -> stays main
    outdir = os.path.join(OUTPUT_DIR, model, "paper_figs", "si") if is_si \
        else os.path.join(OUTPUT_DIR, model, "paper_figs")
    os.makedirs(outdir, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(outdir, f"{stem}.{ext}"))
    print(f"WROTE {outdir}/{stem}.pdf + .png")


def boot_stat(values, fn, nboot=2000, seed=0, lo=2.5, hi=97.5):
    """Percentile bootstrap CI of fn over a single sample."""
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    rng = np.random.RandomState(seed)
    n = len(v)
    out = [fn(v[rng.randint(0, n, n)]) for _ in range(nboot)]
    return np.nanpercentile(out, [lo, hi])


def boot_ratio(num_vals, den_vals, fn, nboot=2000, seed=0, lo=2.5, hi=97.5):
    """Percentile bootstrap CI of fn(num)/fn(den) for two INDEPENDENT samples."""
    a = np.asarray(num_vals, float); a = a[~np.isnan(a)]
    b = np.asarray(den_vals, float); b = b[~np.isnan(b)]
    rng = np.random.RandomState(seed)
    na, nb = len(a), len(b)
    out = [fn(a[rng.randint(0, na, na)]) / fn(b[rng.randint(0, nb, nb)]) for _ in range(nboot)]
    return np.nanpercentile(out, [lo, hi])
