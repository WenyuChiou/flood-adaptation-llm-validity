"""MAIN Fig 4 (sec 4.4 = SQ2 group fidelity), 2x2 (score-only, fe 12-path model; figure3 -> SI).

Row 1 (a,b)  SPREAD: sec-4.2 split violin (human dark / LLM orange dashed, median + 1 SD) within each
             group (MG | NMG). A narrower LLM violin = the LLM flattens household-to-household
             variation inside that stratum.
Row 2 (c,d)  STRUCTURE -- WITHIN-group human-vs-LLM path concordance, per stratum: (c) MG, (d) NMG.
             x = human standardized beta, y = LLM standardized beta; y=x = the LLM reproduces the human
             path; the lower-right / upper-left shaded wedges = SIGN REVERSED. Magnitude (distance from
             y=x) is NOT interpreted -- sign + existence only. Same visual grammar + legend as the
             sec-4.3 pooled concordance, split by stratum.

The between-group (MG vs NMG) PATHWAY difference is NOT claimed -- measurement non-invariance (sec
4.1) + MG n=148 underpower preclude a cross-group beta comparison; cross-group reads are descriptive
only (the distortions concentrate in NMG, where the human structure is estimable; MG is sparse). The
between-group LEVEL difference (the manufacture finding) is reported in Table 4B (Welch's t).

Run:  python -c "from floodllm.figures import equity; equity.main('nothink','fe')"
"""
import sys
import numpy as np, pandas as pd
from floodllm.analysis.stats_providers import CONS, FI, compute_equity, compute_equity_runs
from floodllm import registry
from floodllm.figures import style as F
from floodllm.figures._labels import annotate_scatter, marker_halo
F.apply_style()
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


def _ensure_utf8_stdout():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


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


def violins(ax, spread_rows):
    for i, row in enumerate(spread_rows.itertuples(index=False)):
        half(ax, row.human_values, i, "left", "#CFCFCF", F.HUMAN["color"])
        half(ax, row.ai_values, i, "right", "white", F.LLM["color"], dashed=True)
    ax.set_xticks(range(len(CONS)))
    ax.set_xticklabels(["SC", "PA", "TP", "CP", "SP"], fontsize=6.8)
    ax.set_ylim(1, 5); ax.set_xlim(-0.7, len(CONS) - 0.3)


def concord(ax, HB, AB, lim, pathnums):
    """Within-group human-vs-LLM path concordance (same grammar as the sec-4.3 pooled scatter): x =
    human beta, y = LLM beta, y=x diagonal; lower-right / upper-left shaded wedges = sign REVERSED.
    Marker colour = appraisal (TP/CP/SP), shape = source side (SC/PA/FE) or FI; FILL = the human/LLM
    significance pair (full = both p<.05, open = both n.s., left = human only, right = LLM only)."""
    ax.axhspan(0, lim, xmin=0, xmax=0.5, color="#000", alpha=0.05, zorder=0)        # upper-left reversed
    ax.axhspan(-lim, 0, xmin=0.5, xmax=1, color="#000", alpha=0.05, zorder=0)       # lower-right reversed
    ax.plot([-lim, lim], [-lim, lim], ls="--", color="#888", lw=1.0, zorder=1)
    ax.axhline(0, color="#ddd", lw=0.6, zorder=0); ax.axvline(0, color="#ddd", lw=0.6, zorder=0)
    shapes_used = set(); items = []
    for k, pnum in pathnums:
        h_t = HB.get(k, (np.nan, 1)); a_t = AB.get(k, (np.nan, 1))
        h, a = h_t[0], a_t[0]
        if pd.isna(h) or pd.isna(a):
            continue
        dv, iv = k.split("~")
        appraisal, shape_key = (iv, "FI") if dv == FI else (dv, iv)
        col = F.APPRAISAL_COLOR.get(appraisal, "#555")
        mshape = F.PATH_SHAPE.get(shape_key, "o")
        shapes_used.add(shape_key)
        fs = {(True, True): "full", (True, False): "left",
              (False, True): "right", (False, False): "none"}[(h_t[1] < .05, a_t[1] < .05)]
        mk, = ax.plot(h, a, mshape, ms=7.0, mfc=col, mfcalt="white", mec=col, mew=1.1,
                      fillstyle=fs, zorder=4)
        mk.set_path_effects(marker_halo(1.3))
        items.append({"x": h, "y": a, "text": f"P{int(pnum)}", "artist": mk})
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    rev = ax.text(-0.95 * lim, 0.86 * lim, "reversed", color="#999", style="italic", fontsize=6)
    return shapes_used, items, rev


def main(arm="nothink", model="fe"):             # fe = main model; pass model="figure3" for the SI robustness figure
    _ensure_utf8_stdout()
    stats = compute_equity(arm, model)               # run 1 -> violin distributions
    stats_runs = compute_equity_runs(arm, model)     # median across runs -> per-group concordance betas
    tag = stats["tag"].iloc[0]
    spread = stats[stats["section"] == "spread"]
    structure = stats_runs[stats_runs["section"] == "structure"]
    ordered = (structure[["path_key", "path_num"]].drop_duplicates().sort_values("path_num"))
    pathnums = [(r.path_key, int(r.path_num)) for r in ordered.itertuples(index=False)]
    NMAP = {g: int(spread[spread["group"] == g]["human_n"].iloc[0]) for g in ["MG", "NMG"]}
    HB = {g: {r.path_key: (r.human_beta, r.human_p) for r in structure[structure["group"] == g].itertuples(index=False)}
          for g in ["MG", "NMG"]}
    AB = {g: {r.path_key: (r.ai_beta, r.ai_p) for r in structure[structure["group"] == g].itertuples(index=False)}
          for g in ["MG", "NMG"]}
    allb = [abs(v) for col in ("human_beta", "ai_beta") for v in structure[col].dropna().tolist()]
    lim = float(max(0.75, np.ceil(max(allb, default=0.7) * 10) / 10 + 0.10))

    fig = plt.figure(figsize=(170 * F.MM, 158 * F.MM))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.74, 1.26], hspace=0.30, wspace=0.06)
    axV = {"MG": fig.add_subplot(gs[0, 0])}
    axV["NMG"] = fig.add_subplot(gs[0, 1], sharey=axV["MG"])
    axS = {"MG": fig.add_subplot(gs[1, 0])}
    axS["NMG"] = fig.add_subplot(gs[1, 1], sharey=axS["MG"])

    for g in ["MG", "NMG"]:
        violins(axV[g], spread[spread["group"] == g])
        axV[g].text(0.5, 1.06, f"{g}  (n={NMAP[g]})", transform=axV[g].transAxes,
                    ha="center", fontsize=9, fontweight="bold")
    axV["MG"].set_ylabel("Construct score\nper household (1-5)")
    plt.setp(axV["NMG"].get_yticklabels(), visible=False)

    shapes_used = set(); panel_items = {}; rev_txt = {}
    for g in ["MG", "NMG"]:
        s, items_g, rev = concord(axS[g], HB[g], AB[g], lim, pathnums)
        shapes_used |= s; panel_items[g] = items_g; rev_txt[g] = rev
        axS[g].set_xlabel(r"Human $\beta$")
        axS[g].text(0.5, 1.03, f"{g}  (n={NMAP[g]})", transform=axS[g].transAxes,
                    ha="center", fontsize=9, fontweight="bold")
    axS["MG"].set_ylabel(r"LLM-generated household $\beta$")
    plt.setp(axS["NMG"].get_yticklabels(), visible=False)

    F.panel(axV["MG"], "a"); F.panel(axV["NMG"], "b"); F.panel(axS["MG"], "c"); F.panel(axS["NMG"], "d")

    fig.legend(handles=[
        Patch(fc="#CFCFCF", ec=F.HUMAN["color"], label="Human (reference)"),
        Patch(fc="white", ec=F.LLM["color"], ls="--", label="LLM-generated household")],
        loc="upper center", bbox_to_anchor=(0.5, 1.005), ncol=2, frameon=False, fontsize=9.5)

    # shape / colour / fill legend -- SAME format as the sec-4.3 figure (in-axes, framed, ncol=2)
    sh = [Line2D([], [], marker=F.PATH_SHAPE[k], ls="none", ms=7.5, mfc="#cfcfcf", mec="#222",
                 mew=0.6, label=lab)
          for k, lab in [("SC", "SC→"), ("PA", "PA→"), ("FE", "FE→"), ("FI", "→FI")] if k in shapes_used]
    co = [Patch(fc=F.APPRAISAL_COLOR[k], ec="#222", lw=0.4, label=k) for k in ["TP", "CP", "SP"]]
    fi = [Line2D([], [], marker="o", ls="none", ms=8.5, mfc="#777", mfcalt="white", mec="#777",
                 mew=1.0, fillstyle=f, label=lab)
          for f, lab in [("full", "both sig"), ("left", "human only"), ("right", "LLM only"),
                         ("none", "both n.s.")]]
    leg = axS["MG"].legend(handles=sh + co + fi, loc="upper left", fontsize=7.0, frameon=True, ncol=2,
                           handletextpad=0.4, labelspacing=0.5, columnspacing=1.0, borderaxespad=0.2,
                           borderpad=0.5)
    leg.get_frame().set_facecolor("white"); leg.get_frame().set_edgecolor("none"); leg.get_frame().set_alpha(0.9)

    annotate_scatter(axS["MG"], panel_items["MG"], marker_ms=6, fontsize=6.0, obstacles=[rev_txt["MG"], leg])
    annotate_scatter(axS["NMG"], panel_items["NMG"], marker_ms=6, fontsize=6.0, obstacles=[rev_txt["NMG"]])

    stem = "fig_equity" if arm == "nothink" else f"fig_equity_{tag}"
    F.save(fig, stem, model, **registry.save_kw(arm))


if __name__ == "__main__":
    main()
