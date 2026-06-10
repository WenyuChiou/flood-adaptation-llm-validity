"""MAIN Fig (H2 structure): decision-path concordance, human vs AI. Paper-ready via
figstyle. SCATTER (professor's format): x = human standardized beta, y = AI beta;
y=x diagonal = perfect concordance. The SAME-SIGN quadrants (both +, both -) = direction
preserved (ACCEPTABLE); the OPPOSITE-SIGN quadrants (shaded) = REVERSED; a point near the
vertical axis (human ~ 0, n.s.) with a significant AI beta = AI MANUFACTURES a path absent
in humans. Magnitude (distance from y=x) is NOT interpreted: standardized beta is confounded
by the AI's variance compression (sec 4.2), so only sign + existence are claimed.
Colour = outcome construct; NUMBER identifies the path (key -> caption).

Marker fill = path-level significance (SEM convention): filled = AI path p<.05, open = AI
path n.s. Both-n.s. (no-signal) paths are listed in the TABLE only, not drawn on the plot.
Significance separates a distorted REAL path from a MANUFACTURED one; the fidelity criterion
is sign + existence, not magnitude (no inflated/attenuated verdicts).

Abbreviations follow the source SEM paper: social capital, place attachment, flood
experience are spelled out; the others are abbreviated TP (threat perception),
CP (coping perception), SP (stakeholder perception), FI (flood insurance) -- defined
once in the caption. Usage:  python src/fig_structure.py [TAG]   (default fiwg12b)
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, "src")
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import numpy as np, pandas as pd
import figstyle as F
F.apply_style()
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

TAG = sys.argv[1] if len(sys.argv) > 1 else "fiwg12b"
NAME = {"fiwg12b": "gemma4:12b", "fiwllama": "llama3.1:8b", "fiwe4b": "gemma4:e4b",
        "fiwolmo": "olmo2:7b", "fiwq38": "qwen3:8b", "fiwq35": "qwen3.5:4b"}.get(TAG, TAG)
# labels follow the source SEM paper: SC/PA/FE spelled out, perception constructs as TP/CP/SP
PATHS = [("TP~SC", "social capital -> TP"), ("TP~PA", "place attachment -> TP"),
         ("TP~FE", "flood experience -> TP"), ("CP~SC", "social capital -> CP"),
         ("CP~PA", "place attachment -> CP"), ("CP~FE", "flood experience -> CP"),
         ("SP~FE", "flood experience -> SP"), ("INS~TP", "TP -> FI"),
         ("INS~CP", "CP -> FI"), ("INS~SP", "SP -> FI")]
NUM = {k: i + 1 for i, (k, _) in enumerate(PATHS)}
NUM_OFF = {"TP~SC": (5, 4), "TP~PA": (6, -3), "TP~FE": (5, 4), "CP~SC": (5, -11),
           "CP~PA": (6, 2), "CP~FE": (5, 4), "SP~FE": (-12, 4), "INS~TP": (6, 2),
           "INS~CP": (6, -11), "INS~SP": (-14, 4)}
DVLAB = {"TP": "to TP", "CP": "to CP", "SP": "to SP", "INS": "to FI"}
ALPHA = 0.05


def load(f):
    d = pd.read_csv(f); d = d[(d["group"] == "POOLED") & (d["kind"] == "structural")]
    out = {}
    for _, r in d.iterrows():
        p = r["p_value"]
        out[r["path"]] = (r["est_std"], 1.0 if pd.isna(p) else float(p))
    return out


def verdict(h, hp, a, ap, m=0.10):
    # Only SCALE-INVARIANT verdicts are claimed: reversed / manufactured / lost / ns.
    # Same-sign + both-significant = direction reproduced (ACCEPTABLE). We do NOT split
    # into inflated/attenuated: the standardized beta is confounded by the AI's variance
    # compression (sec 4.2), so a larger AI beta does not mean a genuinely stronger path.
    if pd.isna(h) or pd.isna(a):
        return "na"
    hsig, asig = hp < ALPHA, ap < ALPHA
    if not hsig and not asig:
        return "ns"                      # no relationship either side
    if not hsig and asig:
        return "manufactured"            # AI invents a path absent in humans
    if hsig and not asig:
        return "lost"                    # AI loses a real human path
    if np.sign(h) != np.sign(a):
        return "reversed"
    if abs(a - h) <= m:
        return "reproduced"              # same sign + close magnitude
    return "direction-ok"                # same sign, magnitude differs (not interpreted)


def star(p):
    return "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ""


def main():
    H = load("outputs/sem_paths_survey.csv")
    A = load(f"outputs/sem_paths_{TAG}.csv")
    # data-driven axis: never clip an out-of-bounds (Heywood / suppression) beta off the figure
    allb = [v for k, _ in PATHS for v in (H.get(k, (np.nan, 1))[0], A.get(k, (np.nan, 1))[0])
            if not pd.isna(v)]
    lim = max(0.7, (np.ceil(max(abs(b) for b in allb) * 10) / 10 + 0.10) if allb else 0.7)
    fig, ax = plt.subplots(figsize=(95 * F.MM, 95 * F.MM))
    ax.axhspan(0, lim, xmin=0, xmax=0.5, color="#000000", alpha=0.045, zorder=0)
    ax.axhspan(-lim, 0, xmin=0.5, xmax=1, color="#000000", alpha=0.045, zorder=0)
    ax.plot([-lim, lim], [-lim, lim], ls="--", color="#888888", lw=1.0, zorder=1)
    ax.axhline(0, color="#cccccc", lw=0.6, zorder=0); ax.axvline(0, color="#cccccc", lw=0.6, zorder=0)
    # region guides for the reviewer (positions scale with the axis bound)
    ax.text(-0.94 * lim, 0.86 * lim, "reversed", color="#999999", style="italic", fontsize=6.5)
    ax.text(0.43 * lim, -0.94 * lim, "reversed", color="#999999", style="italic", fontsize=6.5)
    ax.text(-0.74 * lim, -0.66 * lim, "y = x", color="#999999", style="italic", fontsize=6.5, rotation=45)
    seen = set()
    for k, _ in PATHS:
        (h, hp), (a, ap) = H.get(k, (np.nan, 1)), A.get(k, (np.nan, 1))
        if pd.isna(h) or pd.isna(a):
            continue
        if (hp >= ALPHA) and (ap >= ALPHA):
            continue                                   # both n.s. = no signal -> TABLE only, not on the plot
        dv = k.split("~")[0]
        col = F.ccolor(dv)
        mfc = col if ap < ALPHA else "white"           # filled = AI path significant; open = AI n.s.
        ax.plot(h, a, marker="o", ms=8, color=col, mfc=mfc, mec="#333333", mew=0.8, zorder=4)
        ax.annotate(str(NUM[k]), (h, a), textcoords="offset points", xytext=NUM_OFF.get(k, (5, 4)),
                    fontsize=7.5, color="#333333", fontweight="bold")
        seen.add(dv)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    ax.set_xlabel("Human path coefficient ($\\beta$)")
    ax.set_ylabel("AI path coefficient ($\\beta$)")
    # legend = the outcome-construct categories ONLY (3 for g12b: TP / CP / insurance).
    # filled vs open (AI significance) is defined in the CAPTION, not the legend.
    h1 = [Line2D([], [], marker="o", ls="none", color=F.ccolor(d), mec="#333", mew=0.5, label=DVLAB[d])
          for d in ["TP", "CP", "SP", "INS"] if d in seen]
    F.legend_above(ax, handles=h1, ncol=len(h1))
    fig.tight_layout()
    F.save(fig, f"fig_structure_{TAG}")

    # ---- table + key (numbers + verdict + significance live here) ----
    # TABLE = raw numbers ONLY (no interpretive verdict column): the reader compares
    # Human beta vs AI beta directly. Sign flip (reversed) and human-blank/AI-starred
    # (manufactured) are read off the numbers + stars themselves.
    print(f"\nTABLE (sec 4.3 structure): decision-path concordance, human vs AI ({NAME}).")
    print("Significance follows the source SEM paper:  *** p<.001   ** p<.01   * p<.05   (blank = n.s.)")
    print(" #  path                          Human b      AI b")
    cnt = {}
    for k, lab in PATHS:
        (h, hp), (a, ap) = H.get(k, (np.nan, 1)), A.get(k, (np.nan, 1))
        cnt[verdict(h, hp, a, ap)] = cnt.get(verdict(h, hp, a, ap), 0) + 1
        print(" %2d  %-28s %+.2f%-3s    %+.2f%-3s"
              % (NUM[k], lab, h, star(hp), a, star(ap)))
    # NOT a table column -- a read-off for the PROSE only (objective: from sign + significance):
    print("\n[prose note, NOT in the table] sign+existence read-off:",
          ", ".join(f"{n} {v}" for v, n in sorted(cnt.items())))


if __name__ == "__main__":
    main()
