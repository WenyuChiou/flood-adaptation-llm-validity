"""MAIN Fig (sec 4.4 = SQ2 group fidelity): WITHIN-GROUP fidelity, 2x2 (score-only, fe 12-path model; figure3 -> SI).

The equity question = "are the LLM-generated households usable FOR the marginalized group
itself?" -> tested WITHIN each stratum. This is the de-circularized quantity: within-group
spread/structure does NOT depend on the MG/NMG label (no fragile, circular between-group gap).

Columns = MG (marginalized n=148) | NMG (non-marginalized n=789).
Row 1 (a,b)  SPREAD: sec-4.2 split violin (human dark / LLM orange dashed, median + 1 SD) drawn
             within each group. Narrower LLM violin = LLM flattens household-to-household variation
             inside that stratum (-> it cannot tell apart who, within the group, is most in need).
Row 2 (c,d)  STRUCTURE: sec-4.3 path-concordance scatter (x human beta, y LLM beta, y=x; lower-right
             / upper-left shaded = SIGN REVERSED) drawn within each group, full model fit inline.

Run:  python src/fig_equity.py
"""
import sys
import numpy as np, pandas as pd
from floodllm.analysis.stats_providers import (
    CONS,
    EQUITY_NAME_MAP,
    FI,
    STRUCTURE_ITEMS,
    compute_equity,
    compute_equity_runs,
    fit_equity_betas,
)
from floodllm import registry
from floodllm.figures import style as F
from floodllm.figures._labels import annotate_scatter, marker_halo
from floodllm.paths import ARMS
F.apply_style()
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

NAME_MAP = EQUITY_NAME_MAP
SPREAD_CSV = ARMS["nothink"]["singlerun_csv"]  # single run (design lock)
SEM_CSV = ARMS["nothink"]["singlerun_csv"]     # single run (design lock); no averaging (averaging shrinks SD)
M = STRUCTURE_ITEMS
fit_betas = fit_equity_betas


def _ensure_utf8_stdout():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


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


def violins(ax, spread_rows):
    for i, row in enumerate(spread_rows.itertuples(index=False)):
        half(ax, row.human_values, i, "left", "#CFCFCF", F.HUMAN["color"])
        half(ax, row.ai_values, i, "right", "white", F.LLM["color"], dashed=True)
    ax.set_xticks(range(len(CONS)))
    ax.set_xticklabels(["SC", "PA", "TP", "CP", "SP"], fontsize=6.8)
    ax.set_ylim(1, 5); ax.set_xlim(-0.7, len(CONS) - 0.3)


def concord(ax, HB, AB, lim, pathnums):
    ax.axhspan(0, lim, xmin=0, xmax=0.5, color="#000", alpha=0.05, zorder=0)         # upper-left reversed (human<0, LLM>0)
    ax.axhspan(-lim, 0, xmin=0.5, xmax=1, color="#000", alpha=0.05, zorder=0)        # lower-right reversed (human>0, LLM<0)
    ax.plot([-lim, lim], [-lim, lim], ls="--", color="#888", lw=1.0, zorder=1)
    ax.axhline(0, color="#ddd", lw=0.6, zorder=0); ax.axvline(0, color="#ddd", lw=0.6, zorder=0)
    shapes_used = set(); items = []
    for k, pnum in pathnums:
        h_t = HB.get(k, (np.nan, 1)); a_t = AB.get(k, (np.nan, 1))
        h, a = h_t[0], a_t[0]
        if pd.isna(h) or pd.isna(a):
            continue
        dv, iv = k.split("~")[0], k.split("~")[1]
        if dv == FI:                                      # appraisal -> insurance layer
            appraisal, shape_key = iv, "FI"
        else:                                             # antecedent -> appraisal layer
            appraisal, shape_key = dv, iv
        col = F.APPRAISAL_COLOR.get(appraisal, "#555")    # colour = appraisal; shape = source side
        mshape = F.PATH_SHAPE.get(shape_key, "o")
        shapes_used.add(shape_key)
        # FILL encodes the human/LLM significance PAIR (colour=appraisal, shape=source kept):
        #   full = both p<.05 ; open = both n.s. ; left-half = human only ; right-half = LLM only.
        hsig, asig = h_t[1] < .05, a_t[1] < .05
        fs = {(True, True): "full", (True, False): "left",
              (False, True): "right", (False, False): "none"}[(hsig, asig)]
        mk, = ax.plot(h, a, mshape, ms=7.0, mfc=col, mfcalt="white", mec=col, mew=1.1,
                      fillstyle=fs, zorder=4)
        mk.set_path_effects(marker_halo(1.3))             # white underlay: overlapping markers stay distinct
        items.append({"x": h, "y": a, "text": f"P{int(pnum)}", "artist": mk})
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    rev = ax.text(-0.95 * lim, 0.84 * lim, "reversed", color="#999", style="italic", fontsize=6)
    return shapes_used, items, rev


def main(arm="nothink", model="fe"):             # fe = main model (2026-06-15, "都用FE"); pass model="figure3" for the SI robustness figure
    _ensure_utf8_stdout()
    cfg = ARMS[arm]
    stats = compute_equity(arm, model)              # run 1 -> violin distributions (Row 1)
    stats_runs = compute_equity_runs(arm, model)    # median across runs -> scatter betas (B1, Row 2)
    tag = stats["tag"].iloc[0]
    name = stats["model_name"].iloc[0]
    spread = stats[stats["section"] == "spread"]              # run 1: the violin distributions
    spread_runs = stats_runs[stats_runs["section"] == "spread"]   # median + run range: the console echo
    structure = stats_runs[stats_runs["section"] == "structure"]
    # model-agnostic ordered paths: 9 for figure3, 12 for fe (drives BOTH the scatter and
    # the console Table B, so neither hardwires the figure3 9-path EQUITY_PATHS alias)
    ordered = (structure[["path_key", "path_label", "path_num"]].drop_duplicates()
               .sort_values("path_num"))
    pathnums = [(r.path_key, int(r.path_num)) for r in ordered.itertuples(index=False)]
    NMAP = {g: int(spread[spread["group"] == g]["human_n"].iloc[0]) for g in ["MG", "NMG"]}

    HB = {
        g: {row.path_key: (row.human_beta, row.human_p)
            for row in structure[structure["group"] == g].itertuples(index=False)}
        for g in ["MG", "NMG"]
    }
    AB = {
        g: {row.path_key: (row.ai_beta, row.ai_p)
            for row in structure[structure["group"] == g].itertuples(index=False)}
        for g in ["MG", "NMG"]
    }
    allb = [
        abs(v)
        for col in ("human_beta", "ai_beta")
        for v in structure[col].dropna().tolist()
    ]
    lim = float(max(0.75, np.ceil(max(allb, default=0.7) * 10) / 10 + 0.10))

    fig = plt.figure(figsize=(190 * F.MM, 166 * F.MM))
    # give the scatters (row 2) more room than the violins (row 1) -- the c/d points crowd near 0.
    # height tuned so the bottom-row slot ~matches the equal-aspect square width: keeps the big square
    # from the wider figure but removes the vertical float/whitespace it had when the row was too tall.
    gs = fig.add_gridspec(2, 2, height_ratios=[0.82, 1.18], hspace=0.34, wspace=0.08)
    axV = {"MG": fig.add_subplot(gs[0, 0])}
    axV["NMG"] = fig.add_subplot(gs[0, 1], sharey=axV["MG"])
    axS = {"MG": fig.add_subplot(gs[1, 0])}
    axS["NMG"] = fig.add_subplot(gs[1, 1], sharey=axS["MG"])

    for g in ["MG", "NMG"]:
        violins(axV[g], spread[spread["group"] == g])
        axV[g].text(0.5, 1.06, f"{g}  (n={NMAP[g]})", transform=axV[g].transAxes,
                    ha="center", fontsize=9, fontweight="bold")
    axV["MG"].set_ylabel("Construct score per household (1-5)")
    plt.setp(axV["NMG"].get_yticklabels(), visible=False)

    shapes_used = set(); panel_items = {}; rev_txt = {}
    for g in ["MG", "NMG"]:
        s, items_g, rev = concord(axS[g], HB[g], AB[g], lim, pathnums)
        shapes_used |= s; panel_items[g] = items_g; rev_txt[g] = rev
        axS[g].set_xlabel(r"Human path coefficient ($\beta$)")
        axS[g].text(0.5, 1.04, f"{g}  (n={NMAP[g]})", transform=axS[g].transAxes,
                    ha="center", fontsize=9, fontweight="bold")
    axS["MG"].set_ylabel(r"LLM-generated household path coefficient ($\beta$)")
    plt.setp(axS["NMG"].get_yticklabels(), visible=False)

    F.panel(axV["MG"], "a"); F.panel(axV["NMG"], "b")
    F.panel(axS["MG"], "c"); F.panel(axS["NMG"], "d")

    fig.legend(handles=[
        Patch(fc="#CFCFCF", ec=F.HUMAN["color"], label="Human (reference)"),
        Patch(fc="white", ec=F.LLM["color"], ls="--", label="LLM-generated household")],
        loc="upper center", bbox_to_anchor=(0.5, 1.005), ncol=2, frameon=False, fontsize=10.5)
    # legend: symbols + direct names only (NO "shape = source / colour = appraisal" X = Y text).
    sh = [Line2D([], [], marker=F.PATH_SHAPE[k], ls="none", ms=7.5, mfc="#cfcfcf", mec="#333",
                 mew=0.5, label=lab)
          for k, lab in [("SC", "SC→"), ("PA", "PA→"), ("FE", "FE→"), ("FI", "→FI")]
          if k in shapes_used]
    co = [Patch(fc=F.APPRAISAL_COLOR[k], ec="#333", lw=0.4, label=k) for k in ["TP", "CP", "SP"]]
    fi = [Line2D([], [], marker="o", ls="none", ms=8.5, mfc="#777", mfcalt="white", mec="#777",
                 mew=1.0, fillstyle=f, label=lab)
          for f, lab in [("full", "both sig"), ("left", "human only"), ("right", "LLM only"),
                         ("none", "both n.s.")]]
    fig.legend(handles=sh + co + fi, loc="lower center", bbox_to_anchor=(0.5, -0.005),
               ncol=len(sh) + len(co) + len(fi), frameon=False, fontsize=8, handletextpad=0.3,
               columnspacing=0.85)
    for g in ["MG", "NMG"]:                                   # dodge + collision-free P# + leaders per panel
        annotate_scatter(axS[g], panel_items[g], marker_ms=6, fontsize=6.0, obstacles=[rev_txt[g]])
    stem = "fig_equity" if arm == "nothink" else f"fig_equity_{tag}"
    F.save(fig, stem, model, **registry.save_kw(arm))

    print(f"\nTABLE A (sec 4.4 within-group SPREAD): SD ratio LLM/human per construct ({name}); "
          "LLM = median of runs, [.,.] = min-max across runs.")
    print("ratio < ~0.9 = LLM compresses within-group household-to-household variation.")
    print("%-4s %-10s %s" % ("grp", "construct", "SD ratio [run range]"))
    for row in spread_runs.itertuples(index=False):
        print("%-4s %-10s %.2f [%.2f, %.2f]"
              % (row.group, row.construct, row.sd_ratio,
                 row.sd_ratio_min, row.sd_ratio_max))

    print(f"\nTABLE B (sec 4.4 within-group STRUCTURE): per-group standardized beta, human / LLM ({name}).")
    print("significance: *** p<.001  ** p<.01  * p<.05  (blank = n.s.) -- the 4 sig states are ALSO on the scatter via marker fill (full=both sig, half=one side, open=both n.s.).")
    print(" #  %-26s %-22s %-22s" % ("path", "MG  H / LLM", "NMG  H / LLM"))
    for prow in ordered.itertuples(index=False):
        k, lab, pn = prow.path_key, prow.path_label, int(prow.path_num)
        def f(B, _k=k):
            v = B.get(_k, (np.nan, 1))
            return "n/a" if pd.isna(v[0]) else f"{v[0]:+.2f}{star(v[1])}"
        print(" %2d %-26s %-22s %-22s"
              % (pn, lab, f"{f(HB['MG'])} / {f(AB['MG'])}", f"{f(HB['NMG'])} / {f(AB['NMG'])}"))


if __name__ == "__main__":
    main()
