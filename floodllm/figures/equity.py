"""MAIN Fig (sec 4.4 equity): WITHIN-GROUP fidelity, 2x2 (score-only, full 9-path model).

The equity question = "are the AI-generated households usable FOR the marginalized group
itself?" -> tested WITHIN each stratum. This is the de-circularized quantity: within-group
spread/structure does NOT depend on the MG/NMG label (no fragile, circular between-group gap).

Columns = MG (marginalized n=148) | NMG (non-marginalized n=789).
Row 1 (a,b)  SPREAD: sec-4.2 split violin (human dark / AI orange dashed, median + 1 SD) drawn
             within each group. Narrower AI violin = AI flattens household-to-household variation
             inside that stratum (-> it cannot tell apart who, within the group, is most in need).
Row 2 (c,d)  STRUCTURE: sec-4.3 path-concordance scatter (x human beta, y AI beta, y=x; lower-right
             / upper-left shaded = SIGN REVERSED) drawn within each group, full model fit inline.

Run:  python src/fig_equity.py
"""
import sys
import numpy as np, pandas as pd
from floodllm import config
from floodllm.datasets import build_survey_dataset, load_llm_dataset
from floodllm.figures import style as F
from floodllm.paths import ARMS
from floodllm.sem import INSURANCE
F.apply_style()
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from semopy import Model

CONS = ["SC", "PA", "TP", "CP", "SP"]
FI = INSURANCE
NAME_MAP = {"fiwg12bD3nt": "gemma4:12b, score-only", "fiwg12bD3": "gemma4:12b"}
SPREAD_CSV = ARMS["nothink"]["singlerun_csv"]  # single run (design lock)
SEM_CSV = ARMS["nothink"]["runavg_csv"]        # run-averaged SEM input
M = {c: config.CONSTRUCT_ITEMS[c] for c in CONS}
DESC = "\n".join(f"{c} =~ {' + '.join(M[c])}" for c in CONS) + f"""
TP ~ SC + PA
CP ~ SC + PA
SP ~ SC + PA
{FI} ~ TP + CP + SP"""
PATHS = [("TP~SC", "social capital -> TP"), ("TP~PA", "place attachment -> TP"),
         ("CP~SC", "social capital -> CP"), ("CP~PA", "place attachment -> CP"),
         ("SP~SC", "social capital -> SP"), ("SP~PA", "place attachment -> SP"),
         (f"{FI}~TP", "TP -> FI"), (f"{FI}~CP", "CP -> FI"), (f"{FI}~SP", "SP -> FI")]
NUM = {k: i + 1 for i, (k, _) in enumerate(PATHS)}
DVLAB = {"TP": "to TP", "CP": "to CP", "SP": "to SP", FI: "to FI"}


def _ensure_utf8_stdout():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def star(p):
    return "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ""


def comp(df, c):
    its = [i for i in M[c] if i in df.columns]
    return df[its].apply(pd.to_numeric, errors="coerce").mean(axis=1).dropna().values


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
    ax.set_xticklabels(["Social\ncapital", "Place\nattach.", "TP", "CP", "SP"], fontsize=6.8)
    ax.set_ylim(1, 5); ax.set_xlim(-0.7, len(CONS) - 0.3)


def fit_betas(df, group):
    sub = df if group == "POOLED" else df[df["group"] == group]
    items = sum(M.values(), []) + [FI]
    sub = sub.dropna(subset=[c for c in items if c in df.columns])
    out = {}
    try:
        m = Model(DESC)
        m.fit(sub[[c for c in items if c in df.columns]])
        ins = m.inspect(std_est=True)
    except Exception as e:                                      # noqa: BLE001
        print(f"  [warn] {group} fit failed: {e}")
        return out, len(sub)
    sc = next((c for c in ["Est. Std", "Estimate Std", "est_std"] if c in ins.columns), None)
    ins["_std"] = pd.to_numeric(ins[sc], errors="coerce")
    ins["_p"] = pd.to_numeric(ins.get("p-value", np.nan), errors="coerce")
    for k, _ in PATHS:
        dv, iv = k.split("~")
        r = ins[(ins["op"] == "~") & (ins["lval"] == dv) & (ins["rval"] == iv)]
        if len(r):
            b = float(r["_std"].iloc[0])
            p = r["_p"].iloc[0]
            out[k] = (b, 1.0 if pd.isna(p) else float(p))
    return out, len(sub)


def concord(ax, HB, AB, lim):
    ax.axhspan(0, lim, xmin=0.5, xmax=1, color="#000", alpha=0.05, zorder=0)        # upper-left reversed
    ax.axhspan(-lim, 0, xmin=0, xmax=0.5, color="#000", alpha=0.05, zorder=0)       # lower-right reversed
    ax.plot([-lim, lim], [-lim, lim], ls="--", color="#888", lw=1.0, zorder=1)
    ax.axhline(0, color="#ddd", lw=0.6, zorder=0); ax.axvline(0, color="#ddd", lw=0.6, zorder=0)
    seen = set()
    for k, _ in PATHS:
        h = HB.get(k, (np.nan, 1))[0]
        a = AB.get(k, (np.nan, 1))[0]
        if pd.isna(h) or pd.isna(a):
            continue
        dv = k.split("~")[0]; col = F.ccolor(dv)
        ax.plot(h, a, "o", ms=7, color=col, mfc=col, mec="#333", mew=0.7, zorder=4)
        ax.annotate(f"P{NUM[k]}", (h, a), textcoords="offset points", xytext=(5, 3),
                    fontsize=6.6, color="#333", fontweight="bold")
        seen.add(dv)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    ax.text(-0.95 * lim, 0.84 * lim, "reversed", color="#999", style="italic", fontsize=6)
    return seen


def main(arm="nothink"):
    _ensure_utf8_stdout()
    cfg = ARMS[arm]
    tag = cfg["singlerun_tag"]
    name = NAME_MAP.get(tag, tag)
    H = build_survey_dataset(grouping="mgnmg")
    Asp = pd.read_csv(cfg["singlerun_csv"])
    Asem = load_llm_dataset(cfg["runavg_csv"])
    NMAP = {g: int((H["group"] == g).sum()) for g in ["MG", "NMG"]}

    HB = {g: fit_betas(H, g)[0] for g in ["MG", "NMG"]}
    AB = {g: fit_betas(Asem, g)[0] for g in ["MG", "NMG"]}
    allb = [abs(v[0]) for g in ("MG", "NMG") for d in (HB, AB) for v in d[g].values() if not pd.isna(v[0])]
    lim = float(max(0.75, np.ceil(max(allb, default=0.7) * 10) / 10 + 0.10))

    fig = plt.figure(figsize=(185 * F.MM, 165 * F.MM))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05], hspace=0.40, wspace=0.12)
    axV = {"MG": fig.add_subplot(gs[0, 0])}
    axV["NMG"] = fig.add_subplot(gs[0, 1], sharey=axV["MG"])
    axS = {"MG": fig.add_subplot(gs[1, 0])}
    axS["NMG"] = fig.add_subplot(gs[1, 1], sharey=axS["MG"])

    for g in ["MG", "NMG"]:
        violins(axV[g], H[H["group"] == g], Asp[Asp["group"] == g])
        axV[g].text(0.5, 1.06, f"{g}  (n={NMAP[g]})", transform=axV[g].transAxes,
                    ha="center", fontsize=9, fontweight="bold")
    axV["MG"].set_ylabel("Construct score per household (1-5)")
    plt.setp(axV["NMG"].get_yticklabels(), visible=False)

    seen = set()
    for g in ["MG", "NMG"]:
        seen |= concord(axS[g], HB[g], AB[g], lim)
        axS[g].set_xlabel(r"Human path coefficient ($\beta$)")
        axS[g].text(0.5, 1.04, f"{g}  (n={NMAP[g]})", transform=axS[g].transAxes,
                    ha="center", fontsize=9, fontweight="bold")
    axS["MG"].set_ylabel(r"AI path coefficient ($\beta$)")
    plt.setp(axS["NMG"].get_yticklabels(), visible=False)

    F.panel(axV["MG"], "a"); F.panel(axV["NMG"], "b")
    F.panel(axS["MG"], "c"); F.panel(axS["NMG"], "d")

    fig.legend(handles=[
        Patch(fc="#CFCFCF", ec=F.HUMAN["color"], label="Human (reference)"),
        Patch(fc="white", ec=F.LLM["color"], ls="--", label=f"AI-generated household ({name})")],
        loc="upper center", bbox_to_anchor=(0.5, 1.005), ncol=2, frameon=False, fontsize=8)
    sc = [Line2D([], [], marker="o", ls="none", color=F.ccolor(d), mec="#333", mew=0.4,
                 label=DVLAB[d], ms=6) for d in ["TP", "CP", "SP", FI] if d in seen]
    leg = axS["NMG"].legend(handles=sc, loc="lower right", fontsize=5.8, frameon=True,
                            handletextpad=0.25, labelspacing=0.2, borderaxespad=0.15,
                            borderpad=0.3)
    leg.get_frame().set_facecolor("white"); leg.get_frame().set_edgecolor("none")
    leg.get_frame().set_alpha(0.9)
    stem = "fig_equity" if arm == "nothink" else f"fig_equity_{tag}"
    F.save(fig, stem)

    print(f"\nTABLE A (sec 4.4 within-group SPREAD): SD ratio AI/human per construct ({name}).")
    print("ratio < ~0.9 = AI flattens within-group household-to-household variation.")
    print("%-4s %-22s %s" % ("grp", "construct", "SD ratio [95% CI]"))
    for g in ["MG", "NMG"]:
        for c in CONS:
            h, a = comp(H[H["group"] == g], c), comp(Asp[Asp["group"] == g], c)
            r = np.std(a, ddof=1) / np.std(h, ddof=1)
            lo, hi = F.boot_ratio(a, h, lambda x: np.std(x, ddof=1))
            print("%-4s %-22s %.2f [%.2f, %.2f]" % (g, F.CONSTRUCT_FULL[c].title(), r, lo, hi))

    print(f"\nTABLE B (sec 4.4 within-group STRUCTURE): per-group standardized beta, human / AI ({name}).")
    print("significance: *** p<.001  ** p<.01  * p<.05  (blank = n.s.) -- the 4 sig states are read here, NOT on the plot.")
    print(" #  %-26s %-22s %-22s" % ("path", "MG  H / AI", "NMG  H / AI"))
    for k, lab in PATHS:
        def f(B):
            v = B.get(k, (np.nan, 1))
            return "n/a" if pd.isna(v[0]) else f"{v[0]:+.2f}{star(v[1])}"
        print(" %2d %-26s %-22s %-22s"
              % (NUM[k], lab, f"{f(HB['MG'])} / {f(AB['MG'])}", f"{f(HB['NMG'])} / {f(AB['NMG'])}"))


if __name__ == "__main__":
    main()
