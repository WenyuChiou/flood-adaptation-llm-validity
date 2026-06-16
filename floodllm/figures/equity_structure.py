"""SI Fig (sec 4.4 STRUCTURAL equity): the between-group BETA RELATIONSHIP per path, human vs LLM.
fe 12-path model; figure3 -> SI. Companion to the within-group structure verdict (Table 4C, main).

Same 4 per-group betas as Table 4C, re-axed to show the BETWEEN-group (MG vs NMG) relationship and
whether the LLM reproduces it: two panels, (a) Human, (b) LLM-generated household; x = beta in NMG,
y = beta in MG, per path. The y=x diagonal = the path is the SAME in both groups (no group
difference); the upper-left / lower-right shaded wedges = the path FLIPS SIGN between groups. Marker
colour = appraisal (TP/CP/SP), shape = the source side (SC/PA/FE) or FI; FILL encodes the per-group
significance pair (full = significant in BOTH groups, right-half = NMG only, left-half = MG only,
open = neither).

WHY THIS IS SI, NOT A MAIN PROOF: the between-group path comparison is not licensed as an inferential
test -- measurement non-invariance (sec 4.1) makes a cross-group beta uninterpretable, and MG (n=148)
is power-limited. We therefore read it DESCRIPTIVELY at the SIGN level only (which point is off the
diagonal / in a sign-flip wedge), NOT as a magnitude test. The figure carries its own caveat: every
OFF-diagonal point is OPEN/half-filled (significant in NMG only, n.s. in MG) -- i.e. there is no
FIRMLY-ESTABLISHED human between-group structural difference to reproduce, so structural equity
cannot be validated for the marginalized group. That non-result is the point. Main-text structural
equity is the within-group sign+existence verdict (Table 4C). SP paths read by sign only (sec 4.1).

Run:  python -c "from floodllm.figures import equity_structure as e; e.main('nothink','fe')"
"""
import numpy as np, pandas as pd
from floodllm.analysis.stats_providers import FI, compute_equity_runs
from floodllm import registry
from floodllm.figures import style as F
from floodllm.figures._labels import annotate_scatter, marker_halo
F.apply_style()
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


def _parse(path_key):
    """path_key = 'dv~iv'. Returns (appraisal, source-shape-key): for an antecedent->appraisal path
    the appraisal is the DV and the shape is the antecedent; for an appraisal->FI path the appraisal
    is the IV and the shape is FI."""
    dv, iv = path_key.split("~")
    return (iv, "FI") if dv == FI else (dv, iv)


def _panel(ax, pts, lim):
    """One side's between-group scatter: x = beta(NMG), y = beta(MG); y=x = no group difference,
    the upper-left / lower-right wedges = sign flip between groups. FILL = (sig in NMG, sig in MG)."""
    # axhspan xmin/xmax are AXES-fraction: 0.5 maps to x=0 only because xlim==ylim==(-lim, lim) (symmetric).
    ax.axhspan(0, lim, xmin=0, xmax=0.5, color="#000", alpha=0.05, zorder=0)    # upper-left: NMG<0, MG>0
    ax.axhspan(-lim, 0, xmin=0.5, xmax=1, color="#000", alpha=0.05, zorder=0)   # lower-right: NMG>0, MG<0
    ax.plot([-lim, lim], [-lim, lim], ls="--", color="#888", lw=1.0, zorder=1)
    ax.axhline(0, color="#ddd", lw=0.6, zorder=0); ax.axvline(0, color="#ddd", lw=0.6, zorder=0)
    # key = (sigNMG, sigMG); "right" half = NMG-only (x-axis side), "left" = MG-only (y-axis side).
    # NB: opposite half-fill convention from the retired per-side concordance file -- do not copy that one.
    fillmap = {(True, True): "full", (True, False): "right", (False, True): "left", (False, False): "none"}
    items = []
    for d in pts:
        col = F.APPRAISAL_COLOR.get(d["appraisal"], "#555")
        mshape = F.PATH_SHAPE.get(d["shape"], "o")
        fs = fillmap[(d["sigNMG"], d["sigMG"])]
        mk, = ax.plot(d["x"], d["y"], mshape, ms=7.5, mfc=col, mfcalt="white", mec=col, mew=1.1,
                      fillstyle=fs, zorder=4)
        mk.set_path_effects(marker_halo(1.3))
        items.append({"x": d["x"], "y": d["y"], "text": f"P{d['pnum']}", "artist": mk})
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    ax.text(-0.93 * lim, 0.84 * lim, "sign-flip", color="#999", style="italic", fontsize=6)
    ax.text(0.9 * lim, -0.86 * lim, "sign-flip", color="#999", style="italic", fontsize=6, ha="right")
    return items


def main(arm="nothink", model="fe"):
    stats = compute_equity_runs(arm, model)          # per-group betas = median across runs
    tag = stats["tag"].iloc[0]
    structure = stats[stats["section"] == "structure"]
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

    fig, axs = plt.subplots(1, 2, figsize=(152 * F.MM, 90 * F.MM), sharey=True)
    iH = _panel(axs[0], human_pts, lim)
    iA = _panel(axs[1], ai_pts, lim)
    axs[0].text(0.5, 1.04, "Human", transform=axs[0].transAxes, ha="center", fontsize=10, fontweight="bold")
    axs[1].text(0.5, 1.04, "LLM-generated household", transform=axs[1].transAxes,
                ha="center", fontsize=10, fontweight="bold")
    for ax in axs:
        ax.set_xlabel(r"$\beta$ in NMG")
    axs[0].set_ylabel(r"$\beta$ in MG")
    plt.setp(axs[1].get_yticklabels(), visible=False)
    F.panel(axs[0], "a"); F.panel(axs[1], "b")

    shapes_used = {d["shape"] for d in human_pts + ai_pts}
    sh = [Line2D([], [], marker=F.PATH_SHAPE[k], ls="none", ms=7.5, mfc="#cfcfcf", mec="#333",
                 mew=0.5, label=lab)
          for k, lab in [("SC", "SC→"), ("PA", "PA→"), ("FE", "FE→"), ("FI", "→FI")]
          if k in shapes_used]
    co = [Patch(fc=F.APPRAISAL_COLOR[k], ec="#333", lw=0.4, label=k) for k in ["TP", "CP", "SP"]]
    fi = [Line2D([], [], marker="o", ls="none", ms=8.5, mfc="#777", mfcalt="white", mec="#777",
                 mew=1.0, fillstyle=f, label=lab)
          for f, lab in [("full", "sig in both groups"), ("right", "NMG only"),
                         ("left", "MG only"), ("none", "neither")]]
    fig.legend(handles=sh + co + fi, loc="lower center", bbox_to_anchor=(0.5, -0.03),
               ncol=len(sh) + len(co) + len(fi), frameon=False, fontsize=7.3, handletextpad=0.3,
               columnspacing=0.7)
    for ax, items in ((axs[0], iH), (axs[1], iA)):
        annotate_scatter(ax, items, marker_ms=6, fontsize=6.0)
    stem = "fig_equity_structure" if arm == "nothink" else f"fig_equity_structure_{tag}"
    kw = registry.save_kw(arm)
    kw["is_si"] = True                               # SI: between-group beta read is descriptive only
    F.save(fig, stem, model, **kw)


if __name__ == "__main__":
    main()
