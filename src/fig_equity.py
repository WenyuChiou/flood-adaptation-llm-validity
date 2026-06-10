"""MAIN Fig (H3 group / equity): WITHIN-GROUP fidelity, 2x2.
Paper-ready via figstyle. TAG-param. The equity question = "are the AI households usable
for the marginalized group itself?" -> tested WITHIN each stratum (no fragile between-group
inference here; the cross-group chi-square difference test is a separate, secondary analysis).

Columns = MG (marginalized) | NMG (non-marginalized).
Row 1 (a,b)  SPREAD: the sec-4.2 split violin (human dark / AI orange dashed, median + ±1 SD)
             drawn within each group. A narrower AI violin = the AI flattens the household-to-
             household variation inside that stratum. Numeric SD ratio + CI -> Table A.
Row 2 (c,d)  STRUCTURE: the sec-4.3 path-concordance scatter (x human beta, y AI beta, y=x,
             shaded = REVERSED) drawn within each group. Does the AI reproduce the MG decision
             pathways? the NMG ones? Read by SIGN + EXISTENCE; both-n.s. paths -> Table B only.

Abbreviations follow the source SEM paper: social capital, place attachment, flood experience
spelled out; TP threat perception, CP coping perception, SP stakeholder perception, FI flood
insurance. Incoherent AI constructs (alpha<.60) are NOT marked on the violin; the caveat is in
the caption + Table A. Usage:  python src/fig_equity.py [TAG]   (default fiwg12b)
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
TAG = sys.argv[1] if len(sys.argv) > 1 else "fiwg12b"
NAME = {"fiwg12b": "gemma4:12b", "fiwg12bD3": "gemma4:12b+demo", "fiwllama": "llama3.1:8b",
        "fiwe4b": "gemma4:e4b", "fiwolmo": "olmo2:7b", "fiwq38": "qwen3:8b",
        "fiwq35": "qwen3.5:4b"}.get(TAG, TAG)
BAND = (0.90, 1.11)
INCOH = 0.60
ALPHA = 0.05
# structural paths H4-H13 (same set + numbering as sec 4.3, for cross-reference)
PATHS = [("TP~SC", "social capital -> TP"), ("TP~PA", "place attachment -> TP"),
         ("TP~FE", "flood experience -> TP"), ("CP~SC", "social capital -> CP"),
         ("CP~PA", "place attachment -> CP"), ("CP~FE", "flood experience -> CP"),
         ("SP~FE", "flood experience -> SP"), ("INS~TP", "TP -> FI"),
         ("INS~CP", "CP -> FI"), ("INS~SP", "SP -> FI")]
NUM = {k: i + 1 for i, (k, _) in enumerate(PATHS)}
DVLAB = {"TP": "to TP", "CP": "to CP", "SP": "to SP", "INS": "to FI"}


def _csv_for(tag):
    for p in (f"outputs/llm_sem_data_{tag}_itemwise.csv",
              f"outputs/itemwise_full/llm_sem_data_{tag}_itemwise.csv"):
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"no itemwise CSV for {tag}")


def comp(df, c):
    its = [i for i in config.CONSTRUCT_ITEMS[c] if i in df.columns]
    return df[its].apply(pd.to_numeric, errors="coerce").mean(axis=1).dropna().values


def cron(df, c):
    its = [i for i in config.CONSTRUCT_ITEMS[c] if i in df.columns]
    X = df[its].apply(pd.to_numeric, errors="coerce").dropna()
    k = X.shape[1]
    if k < 2 or X.shape[0] < 3:
        return float("nan")
    iv = X.var(0, ddof=1).sum(); tv = X.sum(1).var(ddof=1)
    return (k / (k - 1)) * (1 - iv / tv) if tv else float("nan")


def spread_verdict(lo, hi, b=BAND):
    if hi < b[0]: return "compressed"
    if lo > b[1]: return "inflated"
    if b[0] < lo and hi < b[1]: return "equiv"
    return "inconcl"


def load_paths(tag):
    d = pd.read_csv(f"outputs/sem_paths_{tag}.csv")
    d = d[d["kind"] == "structural"]
    out = {}
    for _, r in d.iterrows():
        p = r["p_value"]
        out[(r["path"], r["group"])] = (r["est_std"], 1.0 if pd.isna(p) else float(p))
    return out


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


def violins(ax, Hg, Ag):
    for i, c in enumerate(CONS):
        half(ax, comp(Hg, c), i, "left", "#CFCFCF", F.HUMAN["color"])
        half(ax, comp(Ag, c), i, "right", "white", F.LLM["color"], dashed=True)
    ax.set_xticks(range(len(CONS)))
    ax.set_xticklabels(["Social\ncapital", "Place\nattachment", "TP", "CP", "SP"])
    ax.set_ylim(1, 5); ax.set_xlim(-0.7, len(CONS) - 0.3)


def concord(ax, HP, AP, group, lim):
    """Per-group path concordance scatter (sec 4.3 idiom). Returns outcome constructs seen."""
    ax.axhspan(0, lim, xmin=0, xmax=0.5, color="#000", alpha=0.045, zorder=0)
    ax.axhspan(-lim, 0, xmin=0.5, xmax=1, color="#000", alpha=0.045, zorder=0)
    ax.plot([-lim, lim], [-lim, lim], ls="--", color="#888", lw=1.0, zorder=1)
    ax.axhline(0, color="#ccc", lw=0.6, zorder=0); ax.axvline(0, color="#ccc", lw=0.6, zorder=0)
    seen = set()
    for k, _ in PATHS:
        h, hp = HP.get((k, group), (np.nan, 1))
        a, ap = AP.get((k, group), (np.nan, 1))
        if pd.isna(h) or pd.isna(a):
            continue
        if hp >= ALPHA and ap >= ALPHA:
            continue                                   # both n.s. -> Table B only
        dv = k.split("~")[0]; col = F.ccolor(dv)
        mfc = col if ap < ALPHA else "white"
        ax.plot(h, a, marker="o", ms=7, color=col, mfc=mfc, mec="#333", mew=0.7, zorder=4)
        ax.annotate(str(NUM[k]), (h, a), textcoords="offset points", xytext=(5, 3),
                    fontsize=7, color="#333", fontweight="bold")
        seen.add(dv)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    ax.text(-0.96 * lim, 0.82 * lim, "reversed", color="#999", style="italic", fontsize=6)
    ax.text(0.42 * lim, -0.95 * lim, "reversed", color="#999", style="italic", fontsize=6)
    return seen


def _scatter_lim(HP, AP):
    """Common axis bound for both per-group scatters (capture extreme AI betas)."""
    vals = []
    for k, _ in PATHS:
        for g in ("MG", "NMG"):
            for P in (HP, AP):
                b = P.get((k, g), (np.nan, 1))[0]
                if not pd.isna(b):
                    vals.append(abs(b))
    m = max(vals) if vals else 0.7
    # data-driven, NO silent upper cap: an extreme Heywood/suppression beta must stay VISIBLE
    # (the table reports it), not be clipped off the scatter.
    return float(max(0.75, np.ceil(m * 10) / 10 + 0.10))


def main():
    H = build_survey_dataset(grouping="mgnmg")
    A = pd.read_csv(_csv_for(TAG))
    HP, AP = load_paths("survey"), load_paths(TAG)
    grp = {"MG": (H[H["group"] == "MG"], A[A["group"] == "MG"]),
           "NMG": (H[H["group"] == "NMG"], A[A["group"] == "NMG"])}

    fig = plt.figure(figsize=(185 * F.MM, 165 * F.MM))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05], hspace=0.42, wspace=0.12)
    axV = {"MG": fig.add_subplot(gs[0, 0])}
    axV["NMG"] = fig.add_subplot(gs[0, 1], sharey=axV["MG"])
    axS = {"MG": fig.add_subplot(gs[1, 0])}
    axS["NMG"] = fig.add_subplot(gs[1, 1], sharey=axS["MG"])

    # ---- row 1: within-group violins ----
    seen = set()
    for g in ["MG", "NMG"]:
        violins(axV[g], *grp[g])
    axV["MG"].set_ylabel("Construct score per household (1–5)")
    plt.setp(axV["NMG"].get_yticklabels(), visible=False)
    # short group labels (MG/NMG) on ALL four panels; full names -> caption
    for g in ["MG", "NMG"]:
        axV[g].text(0.5, 1.06, g, transform=axV[g].transAxes, ha="center",
                    fontsize=9, fontweight="bold")

    # ---- row 2: within-group concordance ----
    slim = _scatter_lim(HP, AP)
    for g in ["MG", "NMG"]:
        seen |= concord(axS[g], HP, AP, g, slim)
    axS["MG"].set_ylabel("AI path coefficient ($\\beta$)")
    plt.setp(axS["NMG"].get_yticklabels(), visible=False)
    for g in ["MG", "NMG"]:
        axS[g].set_xlabel("Human path coefficient ($\\beta$)")
        axS[g].text(0.5, 1.04, g, transform=axS[g].transAxes, ha="center",
                    fontsize=9, fontweight="bold")

    F.panel(axV["MG"], "a"); F.panel(axV["NMG"], "b")
    F.panel(axS["MG"], "c"); F.panel(axS["NMG"], "d")

    # ---- legends: violins (Human/AI) top; scatter outcome colour inside panel c ----
    fig.legend(handles=[
        Patch(fc="#CFCFCF", ec=F.HUMAN["color"], label="Human (reference)"),
        Patch(fc="white", ec=F.LLM["color"], ls="--", label=f"AI household ({NAME})")],
        loc="upper center", bbox_to_anchor=(0.5, 1.005), ncol=2, frameon=False, fontsize=8)
    sc = [Line2D([], [], marker="o", ls="none", color=F.ccolor(d), mec="#333", mew=0.4,
                 label=DVLAB[d], ms=6) for d in ["TP", "CP", "SP", "INS"] if d in seen]
    axS["MG"].legend(handles=sc, loc="lower left", fontsize=6.5, frameon=False,
                     handletextpad=0.3, labelspacing=0.25, borderaxespad=0.3)
    F.save(fig, f"fig_equity_{TAG}")

    # ---------- tables ----------
    print(f"\nTABLE A (sec 4.4 within-group spread): SD ratio (AI/human) per construct ({NAME}).")
    print("Pre-registered equivalence band 0.90-1.11; ratio<band = AI flattens within-group variation.")
    print("%-4s %-22s %-22s %s" % ("grp", "construct", "SD ratio [95% CI]", "verdict (alpha note)"))
    for g in ["MG", "NMG"]:
        Hg, Ag = grp[g]
        for c in CONS:
            h, a = comp(Hg, c), comp(Ag, c)
            r = np.std(a, ddof=1) / np.std(h, ddof=1)
            lo, hi = F.boot_ratio(a, h, lambda x: np.std(x, ddof=1))
            al = cron(Ag, c)
            note = "  [AI alpha<.60: caution]" if (not np.isnan(al) and al < INCOH) else ""
            print("%-4s %-22s %.2f [%.2f, %.2f]      %-11s%s"
                  % (g, F.CONSTRUCT_FULL[c].title(), r, lo, hi, spread_verdict(lo, hi), note))

    print(f"\nTABLE B (sec 4.4 within-group structure): per-group paths, human vs AI ({NAME}).")
    print("Significance:  *** p<.001  ** p<.01  * p<.05  (blank = n.s.)   [both-n.s. paths shown here, not on plot]")
    print(" #  %-26s %-20s %-20s" % ("path", "MG  Human / AI", "NMG  Human / AI"))
    for k, lab in PATHS:
        def f(P, g):
            b, p = P.get((k, g), (np.nan, 1))
            return "n/a" if np.isnan(b) else f"{b:+.2f}{star(p)}"
        print(" %2d %-26s %-20s %-20s"
              % (NUM[k], lab, f"{f(HP,'MG')} / {f(AP,'MG')}", f"{f(HP,'NMG')} / {f(AP,'NMG')}"))
    print("  NOTE: SP does not cohere for the AI (alpha ~.53); within NMG its factor is near-single-")
    print("  indicator (Heywood) -> SP-based paths (#7 flood exp->SP, #10 SP->FI) go to SI, sign only.")
    print("  CP coheres (alpha ~.85); the only CP caution is NMG CP~SC collinearity (|std b|>1 -> sign).")


if __name__ == "__main__":
    main()
