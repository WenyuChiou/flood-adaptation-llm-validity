"""MAIN Fig 4 (sec 4.4 = SQ2 group fidelity), 2x2 (score-only, fe 12-path model; figure3 -> SI).

Row 1 (a,b)  SPREAD: sec-4.2 split violin (human dark / LLM orange dashed, median + 1 SD) within each
             group (MG | NMG). A narrower LLM violin = the LLM flattens household-to-household
             variation inside that stratum.
Row 2 (c,d)  STRUCTURE -- the between-group BETA RELATIONSHIP per side: (c) Human, (d) LLM. x = beta in
             NMG, y = beta in MG, per path; the y=x diagonal = the path is the SAME in both groups (no
             group difference), points OFF the diagonal = the path differs between groups. Marker
             colour = appraisal (TP/CP/SP), shape = the source side (SC/PA/FE) or FI; FILL = per-group
             significance (full = significant in BOTH groups, right-half = NMG only, left-half = MG
             only, open = neither). DESCRIPTIVE / sign-level only -- NO between-group coefficient test
             (measurement non-invariance, sec 4.1, and MG n=148 underpower preclude one). Every
             off-diagonal point is half/open (NMG-only, MG n.s.), so there is no firmly-established
             human between-group structural difference to reproduce -- the non-result is the point.

Between-group LEVEL (the manufacture finding) is reported in Table 4B (Welch's t); the violins above
already carry each group's median, so there is no separate level panel.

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


def _parse(path_key):
    """path_key = 'dv~iv'. (appraisal, shape-key): antecedent->appraisal => (dv, antecedent);
    appraisal->FI => (iv, 'FI')."""
    dv, iv = path_key.split("~")
    return (iv, "FI") if dv == FI else (dv, iv)


def beta_panel(ax, pts, lim):
    """One side's between-group beta scatter: x = beta(NMG), y = beta(MG); y=x diagonal = no group
    difference, off-diagonal = the path differs between groups. FILL = (sig in NMG, sig in MG)."""
    ax.plot([-lim, lim], [-lim, lim], ls="--", color="#888", lw=1.0, zorder=1)   # y=x: identical in both groups
    ax.axhline(0, color="#ddd", lw=0.6, zorder=0); ax.axvline(0, color="#ddd", lw=0.6, zorder=0)
    # key = (sigNMG, sigMG); "right" half = NMG-only (x-axis side), "left" = MG-only (y-axis side).
    fillmap = {(True, True): "full", (True, False): "right", (False, True): "left", (False, False): "none"}
    items = []
    for d in pts:
        col = F.APPRAISAL_COLOR.get(d["appraisal"], "#555")
        mshape = F.PATH_SHAPE.get(d["shape"], "o")
        mk, = ax.plot(d["x"], d["y"], mshape, ms=7.0, mfc=col, mfcalt="white", mec=col, mew=1.1,
                      fillstyle=fillmap[(d["sigNMG"], d["sigMG"])], zorder=4)
        mk.set_path_effects(marker_halo(1.3))
        items.append({"x": d["x"], "y": d["y"], "text": f"P{d['pnum']}", "artist": mk})
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    return items


def main(arm="nothink", model="fe"):             # fe = main model; pass model="figure3" for the SI robustness figure
    _ensure_utf8_stdout()
    stats = compute_equity(arm, model)               # run 1 -> violin distributions (Row 1)
    stats_runs = compute_equity_runs(arm, model)     # median across runs -> per-group betas (Row 2)
    tag = stats["tag"].iloc[0]
    spread = stats[stats["section"] == "spread"]
    structure = stats_runs[stats_runs["section"] == "structure"]
    NMAP = {g: int(spread[spread["group"] == g]["human_n"].iloc[0]) for g in ["MG", "NMG"]}

    ordered = (structure[["path_key", "path_num"]].drop_duplicates().sort_values("path_num"))
    by_group = {g: {r.path_key: (r.human_beta, r.human_p, r.ai_beta, r.ai_p)
                    for r in structure[structure["group"] == g].itertuples(index=False)}
                for g in ["MG", "NMG"]}
    human_pts, ai_pts, allb = [], [], []
    for prow in ordered.itertuples(index=False):
        k, pn = prow.path_key, int(prow.path_num)
        appr, shp = _parse(k)
        hMb, hMp, aMb, aMp = by_group["MG"].get(k, (np.nan, 1, np.nan, 1))
        hNb, hNp, aNb, aNp = by_group["NMG"].get(k, (np.nan, 1, np.nan, 1))
        if not (pd.isna(hNb) or pd.isna(hMb)):
            human_pts.append({"x": hNb, "y": hMb, "sigNMG": hNp < .05, "sigMG": hMp < .05,
                              "appraisal": appr, "shape": shp, "pnum": pn})
            allb += [abs(hNb), abs(hMb)]
        if not (pd.isna(aNb) or pd.isna(aMb)):
            ai_pts.append({"x": aNb, "y": aMb, "sigNMG": aNp < .05, "sigMG": aMp < .05,
                           "appraisal": appr, "shape": shp, "pnum": pn})
            allb += [abs(aNb), abs(aMb)]
    lim = float(max(0.75, np.ceil(max(allb, default=0.7) * 10) / 10 + 0.10))

    fig = plt.figure(figsize=(180 * F.MM, 188 * F.MM))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.66, 1.34], hspace=0.30, wspace=0.10)
    axV = {"MG": fig.add_subplot(gs[0, 0])}
    axV["NMG"] = fig.add_subplot(gs[0, 1], sharey=axV["MG"])
    axS = {"H": fig.add_subplot(gs[1, 0])}
    axS["A"] = fig.add_subplot(gs[1, 1], sharey=axS["H"])

    for g in ["MG", "NMG"]:
        violins(axV[g], spread[spread["group"] == g])
        axV[g].text(0.5, 1.07, f"{g}  (n={NMAP[g]})", transform=axV[g].transAxes,
                    ha="center", fontsize=9, fontweight="bold")
    axV["MG"].set_ylabel("Construct score\nper household (1-5)")
    plt.setp(axV["NMG"].get_yticklabels(), visible=False)

    iH = beta_panel(axS["H"], human_pts, lim)
    iA = beta_panel(axS["A"], ai_pts, lim)
    axS["H"].text(0.5, 1.03, "Human", transform=axS["H"].transAxes, ha="center", fontsize=9, fontweight="bold")
    axS["A"].text(0.5, 1.03, "LLM-generated household", transform=axS["A"].transAxes,
                  ha="center", fontsize=9, fontweight="bold")
    for ax in (axS["H"], axS["A"]):
        ax.set_xlabel(r"$\beta$ in NMG")
    axS["H"].set_ylabel(r"$\beta$ in MG")
    plt.setp(axS["A"].get_yticklabels(), visible=False)

    F.panel(axV["MG"], "a"); F.panel(axV["NMG"], "b"); F.panel(axS["H"], "c"); F.panel(axS["A"], "d")

    fig.legend(handles=[
        Patch(fc="#CFCFCF", ec=F.HUMAN["color"], label="Human (reference)"),
        Patch(fc="white", ec=F.LLM["color"], ls="--", label="LLM-generated household")],
        loc="upper center", bbox_to_anchor=(0.5, 1.005), ncol=2, frameon=False, fontsize=9.5)
    shapes_used = {d["shape"] for d in human_pts + ai_pts}
    sh = [Line2D([], [], marker=F.PATH_SHAPE[k], ls="none", ms=7.0, mfc="#cfcfcf", mec="#333",
                 mew=0.5, label=lab)
          for k, lab in [("SC", "SC→"), ("PA", "PA→"), ("FE", "FE→"), ("FI", "→FI")] if k in shapes_used]
    co = [Patch(fc=F.APPRAISAL_COLOR[k], ec="#333", lw=0.4, label=k) for k in ["TP", "CP", "SP"]]
    fi = [Line2D([], [], marker="o", ls="none", ms=8.0, mfc="#777", mfcalt="white", mec="#777",
                 mew=1.0, fillstyle=f, label=lab)
          for f, lab in [("full", "sig both groups"), ("right", "NMG only"),
                         ("left", "MG only"), ("none", "neither")]]
    fig.legend(handles=sh + co + fi, loc="lower center", bbox_to_anchor=(0.5, -0.02),
               ncol=len(sh) + len(co) + len(fi), frameon=False, fontsize=7.2, handletextpad=0.3,
               columnspacing=0.7)
    for ax, items in ((axS["H"], iH), (axS["A"], iA)):
        annotate_scatter(ax, items, marker_ms=6, fontsize=6.0)

    stem = "fig_equity" if arm == "nothink" else f"fig_equity_{tag}"
    F.save(fig, stem, model, **registry.save_kw(arm))


if __name__ == "__main__":
    main()
