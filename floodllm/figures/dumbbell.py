"""Sec 4.3 / 4.4 companion: fidelity DUMBBELL -- per-path human vs LLM-generated household
standardized path coefficient.

Descriptive: each row shows the human estimate and the LLM-generated-household estimate
joined by a neutral connector, so the reader reads magnitude and sign / direction (a marker
crossing 0) directly. COLOUR encodes the source (human dark / LLM orange) and FILL encodes
significance -- a filled marker is significant (p<.05), an open (white-face) marker is not --
the same "fill encodes significance" key the concordance scatter uses, so all figures share
one significance legend. Pairs with the concordance scatter: `main` is the POOLED dumbbell
(pairs with fig_structure_full); `main_equity` is the within-group MG | NMG dumbbell (pairs
with fig_equity), sharing one source / significance key.

Run:  python -c "from floodllm.figures import dumbbell; dumbbell.main('nothink','fe')"
"""
import numpy as np, pandas as pd
from floodllm import registry
from floodllm.analysis.stats_providers import FI, compute_equity_runs, compute_structure_runs
from floodllm.figures import style as F
from floodllm.paths import ARMS
F.apply_style()
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

XLIM = (-0.8, 1.0)


def _short(path_key):
    dv, iv = path_key.split("~")
    return f"{iv}→{'FI' if dv == FI else dv}"


def _ncount(s, g):
    rows = s[(s["section"] == "spread") & (s["group"] == g)]["human_n"]
    if rows.empty:
        raise ValueError(f"compute_equity_runs returned no spread row for group {g!r}")
    return int(rows.iloc[0])


def _panel(ax, items):
    """Draw one dumbbell panel. items: list of (y, hb, hp, ab, ap).
    COLOUR = source (human dark / LLM orange); FILL = significance (filled p<.05, open n.s.) --
    the same fill-encodes-significance key as the concordance scatter (no special star marker)."""
    ax.axvline(0, color="#888", lw=0.9, zorder=0)
    ax.axvspan(-1.0, 0, color="#000", alpha=0.03, zorder=0)        # left of 0 = negative effect
    for y, hb, hp, ab, ap in items:
        ax.plot([hb, ab], [y, y], color="#b0b0b0", lw=2.2, zorder=2, solid_capstyle="round")
        hface = "#222" if hp < .05 else "white"                    # FILL = significance: filled p<.05, open n.s.
        aface = F.OI["orange"] if ap < .05 else "white"
        ax.plot(hb, y, "o", ms=8, mfc=hface, mec="#222", mew=1.8, zorder=5)             # human
        ax.plot(ab, y, "o", ms=8, mfc=aface, mec=F.OI["orange"], mew=1.8, zorder=5)     # LLM-generated household
    ax.set_xlim(*XLIM)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)


def _legend_handles(ai_lab):
    """Shared key: COLOUR = source (human dark / LLM orange), FILL = significance
    (filled p<.05, open n.s.) -- the same fill-encodes-significance key as the concordance scatter.
    Placed OUTSIDE the data (above the panel) so the wide LLM label never overlaps a top-row marker."""
    return [Line2D([], [], marker="o", ls="none", ms=8, mfc="#222", mec="#222", label="human"),
            Line2D([], [], marker="o", ls="none", ms=8, mfc=F.OI["orange"], mec=F.OI["orange"], label=ai_lab),
            Line2D([], [], marker="o", ls="none", ms=8, mfc="#777", mec="#777", label="significant (p<.05)"),
            Line2D([], [], marker="o", ls="none", ms=8, mfc="white", mec="#777", mew=1.6, label="n.s.")]


def main(arm="nothink", model="figure3"):
    """POOLED dumbbell (sec 4.3) -- one panel, all households."""
    cfg = ARMS[arm]
    stats = compute_structure_runs(arm, model)   # LLM betas = median across the 10 runs (B1)
    ai_lab = "LLM-generated household"

    paths = [(int(r.path_num), _short(f"{r.dv}~{r.iv}"), r.human_beta, r.human_p, r.ai_beta, r.ai_p)
             for r in stats.itertuples(index=False)
             if np.isfinite(r.human_beta) and np.isfinite(r.ai_beta)]
    paths.sort(key=lambda t: t[0])
    n = len(paths)

    fig, ax = plt.subplots(figsize=(122 * F.MM, (28 + 9.0 * n) * F.MM))
    _panel(ax, [(n - 1 - i, hb, hp, ab, ap) for i, (pn, lab, hb, hp, ab, ap) in enumerate(paths)])
    ax.set_yticks(range(n))
    ax.set_yticklabels([f"P{pn}  {lab}" for pn, lab, *_ in reversed(paths)], fontsize=8.5)
    ax.set_ylim(-0.85, n - 0.4)
    ax.set_xlabel("Standardized path coefficient (β)", fontsize=9.5)
    F.legend_above(ax, handles=_legend_handles(ai_lab), ncol=2, y=1.005)   # above the panel -> no data overlap

    fig.tight_layout()
    stem = "fig_structure_dumbbell" if arm == "nothink" else f"fig_structure_dumbbell_{cfg['singlerun_tag']}"
    F.save(fig, stem, model, **registry.save_kw(arm))
    print(f"saved pooled dumbbell ({model}, {arm}): {n} paths")


def main_equity(arm="nothink", model="figure3"):
    """WITHIN-GROUP dumbbell (sec 4.4) -- MG | NMG panels, shared y-axis + one human/LLM key."""
    cfg = ARMS[arm]
    s = compute_equity_runs(arm, model)   # per-group LLM betas = median across the 10 runs (B1)
    st = s[s["section"] == "structure"]
    ai_lab = "LLM-generated household"

    bg = {}
    for g in ["MG", "NMG"]:
        rows = {}
        for r in st[st["group"] == g].itertuples(index=False):
            if pd.notna(r.human_beta) and pd.notna(r.ai_beta):
                rows[int(r.path_num)] = (_short(r.path_key), r.human_beta, r.human_p, r.ai_beta, r.ai_p)
        bg[g] = rows
    allpn = sorted(set(bg["MG"]) | set(bg["NMG"]))
    n = len(allpn)
    ypos = {pn: n - 1 - i for i, pn in enumerate(allpn)}
    label = {pn: (bg["MG"].get(pn) or bg["NMG"].get(pn))[0] for pn in allpn}
    nmap = {g: _ncount(s, g) for g in ["MG", "NMG"]}

    fig, axes = plt.subplots(1, 2, figsize=(185 * F.MM, (34 + 9.0 * n) * F.MM), sharey=True)
    for ax, g in zip(axes, ["MG", "NMG"]):
        _panel(ax, [(ypos[pn], *bg[g][pn][1:]) for pn in bg[g]])
        ax.set_xlabel("Standardized path coefficient (β)", fontsize=9.5)
        ax.text(0.5, 1.012, f"{g}  (n={nmap[g]})", transform=ax.transAxes, ha="center",
                va="bottom", fontsize=10, fontweight="bold")
    axes[0].set_yticks(range(n))
    axes[0].set_yticklabels([f"P{pn}  {label[pn]}" for pn in reversed(allpn)], fontsize=8.5)
    axes[0].set_ylim(-0.85, n - 0.4)
    plt.setp(axes[1].get_yticklabels(), visible=False)

    fig.tight_layout()
    fig.legend(handles=_legend_handles(ai_lab), loc="lower center", bbox_to_anchor=(0.5, 1.0),
               ncol=4, frameon=False, fontsize=8, handletextpad=0.4, columnspacing=1.6)  # above titles
    stem = "fig_equity_dumbbell" if arm == "nothink" else f"fig_equity_dumbbell_{cfg['singlerun_tag']}"
    F.save(fig, stem, model, **registry.save_kw(arm))
    print(f"saved equity dumbbell ({model}, {arm}): {n} paths (MG {len(bg['MG'])}, NMG {len(bg['NMG'])})")


if __name__ == "__main__":
    main()
