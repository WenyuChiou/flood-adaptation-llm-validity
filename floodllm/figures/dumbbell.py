"""Sec 4.3 / 4.4 companion: fidelity DUMBBELL -- per-path human vs AI (score-only)
standardized path coefficient, flagging only the non-significant endpoints ("n.s.").

Descriptive: each row shows the human estimate (dark dot) and the AI estimate (open dot)
joined by a neutral connector, so the reader reads magnitude, sign / direction (a marker
crossing 0), and significance directly. A path whose DIRECTION is reproduced -- human and
AI both significant (p<.05) and the same sign -- is drawn with a STAR instead of a dot, so
the consistent paths stand out at a glance; everything else (reversed / lost / manufactured
/ either endpoint n.s.) stays a circle. Pairs with the concordance
scatter: `main` is the POOLED dumbbell (pairs with fig_structure_full); `main_equity`
is the within-group MG | NMG dumbbell (pairs with fig_equity), sharing one human/AI key.

Run:  python -c "from floodllm.figures import dumbbell; dumbbell.main('nothink','fe')"
"""
import numpy as np, pandas as pd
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
    """Draw one dumbbell panel. items: list of (y, hb, hp, ab, ap)."""
    ax.axvline(0, color="#888", lw=0.9, zorder=0)
    ax.axvspan(-1.0, 0, color="#000", alpha=0.03, zorder=0)        # left of 0 = negative effect
    for y, hb, hp, ab, ap in items:
        ax.plot([hb, ab], [y, y], color="#b0b0b0", lw=2.2, zorder=2, solid_capstyle="round")
        # CONSISTENT pair = human AND AI both significant (p<.05) AND same sign -> star marker
        # (the path's DIRECTION is reproduced); everything else stays a circle.
        consistent = (hp < .05) and (ap < .05) and ((hb > 0) == (ab > 0))
        mk, hms, ams = ("*", 16, 16.5) if consistent else ("o", 7, 7.5)
        ax.plot(hb, y, mk, ms=hms, color="#222", mec="#222", zorder=5)                      # human
        ax.plot(ab, y, mk, ms=ams, mfc="white", mec=F.OI["orange"], mew=2.1, zorder=5)      # AI (open)
        # only FLAG the non-significant endpoints (the informative exceptions); significant = unlabelled.
        # at n~800-900 every significant path is p<.001, so star COUNTS carry no information.
        dy_h, dy_a = (7, 7) if abs(hb - ab) >= 0.10 else (7, -12)  # close markers -> one label up, one down
        if hp >= 0.05:
            ax.annotate("n.s.", (hb, y), textcoords="offset points", xytext=(0, dy_h),
                        ha="center", va="bottom" if dy_h > 0 else "top", fontsize=6.5, color="#222")
        if ap >= 0.05:
            ax.annotate("n.s.", (ab, y), textcoords="offset points", xytext=(0, dy_a),
                        ha="center", va="bottom" if dy_a > 0 else "top", fontsize=6.5, color=F.OI["orange"])
    ax.set_xlim(*XLIM)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)


def _ha_legend(ax, ai_lab):
    """Single human/AI key INSIDE the axes (upper-right corner -- empty, since the top rows
    have the AI estimate on the left). The 'n.s. = not significant' convention goes in the caption."""
    handles = [Line2D([], [], marker="o", ls="none", ms=7, color="#222", label="human"),
               Line2D([], [], marker="o", ls="none", ms=7, mfc="white", mec=F.OI["orange"],
                      mew=1.9, label=ai_lab),
               Line2D([], [], marker="*", ls="none", ms=13, color="#555", mec="#555",
                      label="both significant, same sign")]
    leg = ax.legend(handles=handles, loc="upper right", ncol=1, fontsize=8, frameon=True,
                    framealpha=0.9, edgecolor="none", borderpad=0.5, handletextpad=0.4)
    leg.get_frame().set_facecolor("white")


def main(arm="nothink", model="figure3"):
    """POOLED dumbbell (sec 4.3) -- one panel, all households."""
    cfg = ARMS[arm]
    stats = compute_structure_runs(arm, model)   # AI betas = median across the 10 runs (B1)
    ai_lab = "AI (score-only)" if arm == "nothink" else "AI (reasoning)"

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
    _ha_legend(ax, ai_lab)

    fig.tight_layout()
    stem = "fig_structure_dumbbell" if arm == "nothink" else f"fig_structure_dumbbell_{cfg['singlerun_tag']}"
    F.save(fig, stem, model)
    print(f"saved pooled dumbbell ({model}, {arm}): {n} paths")


def main_equity(arm="nothink", model="figure3"):
    """WITHIN-GROUP dumbbell (sec 4.4) -- MG | NMG panels, shared y-axis + one human/AI key."""
    cfg = ARMS[arm]
    s = compute_equity_runs(arm, model)   # per-group AI betas = median across the 10 runs (B1)
    st = s[s["section"] == "structure"]
    ai_lab = "AI (score-only)" if arm == "nothink" else "AI (reasoning)"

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

    _ha_legend(axes[1], ai_lab)              # one shared human/AI key inside the NMG panel (no per-panel dup)
    fig.tight_layout()
    stem = "fig_equity_dumbbell" if arm == "nothink" else f"fig_equity_dumbbell_{cfg['singlerun_tag']}"
    F.save(fig, stem, model)
    print(f"saved equity dumbbell ({model}, {arm}): {n} paths (MG {len(bg['MG'])}, NMG {len(bg['NMG'])})")


if __name__ == "__main__":
    main()
