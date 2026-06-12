"""SC-dropped figures (decision 2026-06-10): the AI cannot measure social capital
(uniformly positive near-constant answers, alpha 0.46-0.59), so the structural model
drops SC and uses the reliable place-attachment (PA) factor as the community construct.
Every standardized path is |b|<=1 and directly comparable human vs AI. Self-contained so
the separate-factor fig_structure.py / fig_equity.py stay untouched.

Reads the tidy sem_paths written by sem_struct_dropsc.py:
  outputs/sem_paths_survey_s.csv   and   outputs/sem_paths_<TAG>_s.csv
Violins (sec 4.4 a,b) still show the FIVE constructs (SC included) on the single-run
itemwise CSV -- SC's flattening is the point; only the path scatters drop SC.

Produces:  fig_structure_s_<TAG>  (sec 4.3)  and  fig_equity_s_<TAG>  (sec 4.4 2x2)
Usage:  python src/fig_struct_dropsc.py [TAG]   (default fiwg12bD3)
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, "src")
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import numpy as np, pandas as pd
import config
import figstyle as F
F.apply_style()
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from sem_analysis import build_survey_dataset

CONS = ["SC", "PA", "TP", "CP", "SP"]
TAG = sys.argv[1] if len(sys.argv) > 1 else "fiwg12bD3"
NAME = {"fiwg12b": "gemma4:12b", "fiwg12bD3": "gemma4:12b", "fiwllama": "llama3.1:8b",
        "fiwe4b": "gemma4:e4b", "fiwolmo": "olmo2:7b"}.get(TAG, TAG)
ALPHA = 0.05
# SC dropped; community sentiment = place attachment
# FE paths dropped (2026-06-11): flood experience is a supplied background attribute -> sec-5
# attribute analysis, not a structural node. 5 latent paths remain; SP exogenous (SP -> FI only).
PATHS = [("TP~PA", "place attachment -> TP"), ("CP~PA", "place attachment -> CP"),
         ("INS~TP", "TP -> FI"), ("INS~CP", "CP -> FI")]
NUM = {k: i + 1 for i, (k, _) in enumerate(PATHS)}
# small default label offset; near-coincident points get a pulled-out label + hairline leader
NUM_OFF = {}
LEADER = {}   # re-add per-path (label_offset) if any two points coincide in the 5-path layout
DVLAB = {"TP": "to TP", "CP": "to CP", "SP": "to SP", "INS": "to FI"}


def load_paths(label):
    d = pd.read_csv(f"outputs/sem_paths_{label}_s.csv")
    d = d[d["kind"] == "structural"]
    out = {}
    for _, r in d.iterrows():
        p = r["p_value"]
        out[(r["path"], r["group"])] = (r["est_std"], 1.0 if pd.isna(p) else float(p))
    return out


def itemwise_csv(tag):
    for p in (f"outputs/itemwise_full/llm_sem_data_{tag}_itemwise.csv",
              f"outputs/llm_sem_data_{tag}_itemwise.csv"):
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"no itemwise CSV for {tag}")


def comp(df, c):
    its = [i for i in config.CONSTRUCT_ITEMS[c] if i in df.columns]
    return df[its].apply(pd.to_numeric, errors="coerce").mean(axis=1).dropna().values


def star(p):
    return "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ""


def half(ax, data, pos, side, face, edge, dashed=False):
    vp = ax.violinplot([data], positions=[pos], showextrema=False, widths=0.85)
    for b in vp["bodies"]:
        v = b.get_paths()[0].vertices
        v[:, 0] = np.clip(v[:, 0], -np.inf, pos) if side == "left" else np.clip(v[:, 0], pos, np.inf)
        b.set_facecolor(face); b.set_edgecolor(edge); b.set_alpha(0.9); b.set_linewidth(1.0)
        if dashed:
            b.set_linestyle((0, (4, 2)))
    sd = np.std(data, ddof=1); med = np.median(data)
    s = -1 if side == "left" else 1
    ax.hlines(med, pos, pos + s * 0.40, color=edge, lw=2.0, zorder=6)
    xw = pos + s * 0.18
    ax.vlines(xw, med - sd, med + sd, color=edge, lw=1.2, zorder=6)
    ax.hlines([med - sd, med + sd], xw - 0.05, xw + 0.05, color=edge, lw=1.0, zorder=6)


def concord(ax, HP, AP, group, lim):
    ax.axhspan(0, lim, xmin=0, xmax=0.5, color="#000", alpha=0.045, zorder=0)
    ax.axhspan(-lim, 0, xmin=0.5, xmax=1, color="#000", alpha=0.045, zorder=0)
    ax.plot([-lim, lim], [-lim, lim], ls="--", color="#888", lw=1.0, zorder=1)
    ax.axhline(0, color="#ccc", lw=0.6, zorder=0); ax.axvline(0, color="#ccc", lw=0.6, zorder=0)
    seen = set()
    for k, _ in PATHS:
        h, hp = HP.get((k, group), (np.nan, 1)); a, ap = AP.get((k, group), (np.nan, 1))
        if pd.isna(h) or pd.isna(a) or (hp >= ALPHA and ap >= ALPHA):
            continue
        dv = k.split("~")[0]; col = F.ccolor(dv)
        ax.plot(h, a, marker="o", ms=7, color=col, mfc=(col if ap < ALPHA else "white"),
                mec="#333", mew=0.7, zorder=4)
        lead = LEADER.get(k)
        if lead is not None:
            ax.annotate(str(NUM[k]), (h, a), textcoords="offset points", xytext=lead,
                        fontsize=7, color="#333", fontweight="bold", zorder=7, ha="center", va="center",
                        arrowprops=dict(arrowstyle="-", lw=0.5, color="#888", shrinkA=1, shrinkB=4))
        else:
            ax.annotate(str(NUM[k]), (h, a), textcoords="offset points", xytext=NUM_OFF.get(k, (5, 3)),
                        fontsize=7, color="#333", fontweight="bold", zorder=7)
        seen.add(dv)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    ax.text(-0.96 * lim, 0.82 * lim, "reversed", color="#999", style="italic", fontsize=6)
    ax.text(0.42 * lim, -0.95 * lim, "reversed", color="#999", style="italic", fontsize=6)
    return seen


def _lim(HP, AP, groups):
    vals = [abs(P.get((k, g), (np.nan, 1))[0]) for k, _ in PATHS for g in groups
            for P in (HP, AP) if not pd.isna(P.get((k, g), (np.nan, 1))[0])]
    return float(max(0.7, np.ceil((max(vals) if vals else 0.7) * 10) / 10 + 0.10))


def fig_structure(HP, AP):
    lim = _lim(HP, AP, ["POOLED"])
    fig, ax = plt.subplots(figsize=(95 * F.MM, 95 * F.MM))
    seen = concord(ax, HP, AP, "POOLED", lim)
    ax.text(-0.74 * lim, -0.66 * lim, "y = x", color="#999", style="italic", fontsize=6.5, rotation=45)
    ax.set_xlabel("Human path coefficient ($\\beta$)")
    ax.set_ylabel("AI path coefficient ($\\beta$)")
    h1 = [Line2D([], [], marker="o", ls="none", color=F.ccolor(d), mec="#333", mew=0.5, label=DVLAB[d])
          for d in ["TP", "CP", "SP", "INS"] if d in seen]
    # legend INSIDE, in the empty left band (all points sit at x>0); vertical, no frame
    ax.legend(handles=h1, loc="center left", ncol=1, fontsize=7, frameon=False,
              handletextpad=0.3, labelspacing=0.35, borderaxespad=0.7)
    fig.tight_layout()
    F.save(fig, f"fig_structure_s_{TAG}")

    print(f"\nTABLE (sec 4.3, SC dropped): path concordance, human vs AI ({NAME}).")
    print(" #  %-28s %-10s %-10s" % ("path", "Human b", "AI b"))
    for k, lab in PATHS:
        (h, hp), (a, ap) = HP.get((k, "POOLED"), (np.nan, 1)), AP.get((k, "POOLED"), (np.nan, 1))
        print(" %2d  %-28s %+.2f%-3s   %+.2f%-3s" % (NUM[k], lab, h, star(hp), a, star(ap)))


def fig_equity(HP, AP):
    H = build_survey_dataset(grouping="mgnmg")
    A = pd.read_csv(itemwise_csv(TAG))
    grp = {g: (H[H["group"] == g], A[A["group"] == g]) for g in ["MG", "NMG"]}
    fig = plt.figure(figsize=(185 * F.MM, 165 * F.MM))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05], hspace=0.42, wspace=0.12)
    axV = {"MG": fig.add_subplot(gs[0, 0])}; axV["NMG"] = fig.add_subplot(gs[0, 1], sharey=axV["MG"])
    axS = {"MG": fig.add_subplot(gs[1, 0])}; axS["NMG"] = fig.add_subplot(gs[1, 1], sharey=axS["MG"])
    for g in ["MG", "NMG"]:
        Hg, Ag = grp[g]
        for i, c in enumerate(CONS):
            half(axV[g], comp(Hg, c), i, "left", "#CFCFCF", F.HUMAN["color"])
            half(axV[g], comp(Ag, c), i, "right", "white", F.LLM["color"], dashed=True)
        axV[g].set_xticks(range(len(CONS)))
        axV[g].set_xticklabels(["Social\ncapital", "Place\nattachment", "TP", "CP", "SP"])
        axV[g].set_ylim(1, 5); axV[g].set_xlim(-0.7, len(CONS) - 0.3)
        axV[g].text(0.5, 1.06, g, transform=axV[g].transAxes, ha="center", fontsize=9, fontweight="bold")
    axV["MG"].set_ylabel("Construct score per household (1–5)")
    plt.setp(axV["NMG"].get_yticklabels(), visible=False)

    slim = _lim(HP, AP, ["MG", "NMG"])
    seen = set()
    for g in ["MG", "NMG"]:
        seen |= concord(axS[g], HP, AP, g, slim)
        axS[g].set_xlabel("Human path coefficient ($\\beta$)")
        axS[g].text(0.5, 1.04, g, transform=axS[g].transAxes, ha="center", fontsize=9, fontweight="bold")
    axS["MG"].set_ylabel("AI path coefficient ($\\beta$)")
    plt.setp(axS["NMG"].get_yticklabels(), visible=False)

    F.panel(axV["MG"], "a"); F.panel(axV["NMG"], "b"); F.panel(axS["MG"], "c"); F.panel(axS["NMG"], "d")
    fig.legend(handles=[Patch(fc="#CFCFCF", ec=F.HUMAN["color"], label="Human"),
                        Patch(fc="white", ec=F.LLM["color"], ls="--", label=f"AI household ({NAME})")],
               loc="upper center", bbox_to_anchor=(0.5, 1.005), ncol=2, frameon=False, fontsize=8)
    sc = [Line2D([], [], marker="o", ls="none", color=F.ccolor(d), mec="#333", mew=0.4, label=DVLAB[d], ms=6)
          for d in ["TP", "CP", "SP", "INS"] if d in seen]
    axS["MG"].legend(handles=sc, loc="lower right", fontsize=6.5, frameon=False,
                     handletextpad=0.3, labelspacing=0.25, borderaxespad=0.3)
    F.save(fig, f"fig_equity_s_{TAG}")


def fig_overall(HP, AP):
    """MERGED pooled fidelity figure (replaces standalone sec 4.2 + 4.3): (a) construct
    levels as split violins, (b) decision-path concordance scatter -- the SAME two layers
    as the sec-4.4 equity figure, pooled instead of split by group. Violins use the same
    single-run itemwise CSV as fig_levels_spread; scatter reuses concord (= fig_structure)."""
    H = build_survey_dataset(grouping="mgnmg")
    A = pd.read_csv(itemwise_csv(TAG))
    lim = _lim(HP, AP, ["POOLED"])
    fig = plt.figure(figsize=(150 * F.MM, 172 * F.MM))
    gs = fig.add_gridspec(2, 1, height_ratios=[0.82, 1.30], hspace=0.28)

    # (a) levels -- pooled split violins
    axV = fig.add_subplot(gs[0])
    for i, c in enumerate(CONS):
        half(axV, comp(H, c), i, "left", "#CFCFCF", F.HUMAN["color"])
        half(axV, comp(A, c), i, "right", "white", F.LLM["color"], dashed=True)
    axV.set_xticks(range(len(CONS)))
    axV.set_xticklabels(["Social\ncapital", "Place\nattachment", "TP", "CP", "SP"])
    axV.set_ylim(1, 5); axV.set_xlim(-0.7, len(CONS) - 0.3)
    axV.set_ylabel("Construct score per household (1–5)")

    # (b) structure -- pooled concordance scatter
    axS = fig.add_subplot(gs[1])
    seen = concord(axS, HP, AP, "POOLED", lim)
    axS.text(-0.74 * lim, -0.66 * lim, "y = x", color="#999", style="italic", fontsize=6.5, rotation=45)
    axS.set_xlabel("Human path coefficient ($\\beta$)")
    axS.set_ylabel("AI path coefficient ($\\beta$)")
    sc = [Line2D([], [], marker="o", ls="none", color=F.ccolor(d), mec="#333", mew=0.4, label=DVLAB[d], ms=6)
          for d in ["TP", "CP", "SP", "INS"] if d in seen]
    axS.legend(handles=sc, loc="center left", fontsize=6.5, frameon=False,
               handletextpad=0.3, labelspacing=0.3, borderaxespad=0.5)

    F.panel(axV, "a"); F.panel(axS, "b")
    fig.legend(handles=[Patch(fc="#CFCFCF", ec=F.HUMAN["color"], label="Human"),
                        Patch(fc="white", ec=F.LLM["color"], ls="--", label=f"AI household ({NAME})")],
               loc="upper center", bbox_to_anchor=(0.5, 1.005), ncol=2, frameon=False, fontsize=8)
    F.save(fig, f"fig_overall_{TAG}")


def main():
    HP, AP = load_paths("survey"), load_paths(TAG)
    fig_overall(HP, AP)      # merged pooled figure (sec 4.2 + 4.3)
    fig_structure(HP, AP)    # standalone sec-4.3 scatter (kept; also prints the 4.3 table)
    fig_equity(HP, AP)


if __name__ == "__main__":
    main()
