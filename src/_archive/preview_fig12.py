"""Preview build of manuscript Fig 1 (study design) + the advisor's human-vs-AI
person-level scatter (the H1 individual-recovery visual). Anchor = llama3.1:8b.

Matching: profile_id is a WITHIN-GROUP index, so AI households join the human
respondent they were built from on (group, profile_id).
Outputs -> outputs/figs_preview/.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root (config.py)
sys.path.insert(0, "src")
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans"})
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import config
from sem_analysis import build_survey_dataset

OUT = "outputs/figs_preview"; os.makedirs(OUT, exist_ok=True)
CONSTRUCTS = ["SC", "PA", "TP", "CP", "SP"]
CNAME = {"SC": "Social capital", "PA": "Place attachment", "TP": "Threat appraisal",
         "CP": "Coping appraisal", "SP": "Institutional trust"}
HUMAN_INK = "#222222"; MG_C = "#D55E00"; NMG_C = "#0072B2"   # Okabe-Ito


def composite(df, c):
    its = [i for i in config.CONSTRUCT_ITEMS[c] if i in df.columns]
    return df[its].mean(axis=1)


def icc_a1(x, y):
    M = np.column_stack([x, y]); n, k = M.shape
    g = M.mean(); row = M.mean(1); col = M.mean(0)
    SSR = k * ((row - g) ** 2).sum(); SSC = n * ((col - g) ** 2).sum()
    SSE = ((M - g) ** 2).sum() - SSR - SSC
    MSR = SSR / (n - 1); MSC = SSC / (k - 1); MSE = SSE / ((n - 1) * (k - 1))
    return (MSR - MSE) / (MSR + (k - 1) * MSE + k * (MSC - MSE) / n)


def icc_ci(x, y, B=1000, seed=0):
    """Bootstrap 95% CI for ICC(A,1) by resampling households."""
    rng = np.random.default_rng(seed); n = len(x); est = []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        try:
            est.append(icc_a1(x[idx], y[idx]))
        except Exception:
            pass
    lo, hi = np.percentile(est, [2.5, 97.5])
    return lo, hi


def build_matched(ai_csv):
    H = build_survey_dataset(grouping="mgnmg")
    parts = []
    for g in H["group"].unique():
        Hg = H[H["group"] == g].reset_index(drop=True).copy()
        Hg["profile_id"] = np.arange(len(Hg)); Hg["group"] = g
        parts.append(Hg)
    Hk = pd.concat(parts, ignore_index=True)
    A = pd.read_csv(ai_csv)
    rows = {"group": Hk["group"], "profile_id": Hk["profile_id"]}
    for c in CONSTRUCTS:
        rows[c + "_h"] = composite(Hk, c).values
    Hc = pd.DataFrame(rows)
    Ac = pd.DataFrame({"group": A["group"], "profile_id": A["profile_id"],
                       **{c + "_a": composite(A, c).values for c in CONSTRUCTS}})
    return Hc.merge(Ac, on=["group", "profile_id"], how="inner")


# ---------------- FIG 2: person-level human-vs-AI scatter ----------------
def fig2(M, label="llama3.1:8b", fname="fig2_person_scatter_llama"):
    fig, axes = plt.subplots(2, 3, figsize=(9.2, 6.2))
    axes = axes.ravel()
    for ax, c in zip(axes, CONSTRUCTS):
        d = M.dropna(subset=[c + "_h", c + "_a"])
        for g, col in [("NMG", NMG_C), ("MG", MG_C)]:
            s = d[d["group"] == g]
            ax.scatter(s[c + "_h"], s[c + "_a"], s=10, alpha=0.35,
                       c=col, edgecolors="none", label=g)
        ax.plot([1, 5], [1, 5], color=HUMAN_INK, lw=1.0, ls="--", zorder=5)
        xv, yv = d[c + "_h"].values, d[c + "_a"].values
        icc = icc_a1(xv, yv); lo, hi = icc_ci(xv, yv)
        ax.set_title(f"{CNAME[c]}", fontsize=10, pad=3)
        ax.text(0.04, 0.94, f"ICC={icc:+.2f}\n[{lo:+.2f}, {hi:+.2f}]", transform=ax.transAxes,
                va="top", ha="left", fontsize=8.2,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.7", lw=0.5))
        ax.set_xlim(1, 5); ax.set_ylim(1, 5); ax.set_aspect("equal")
        ax.set_xlabel("Human household score", fontsize=8.5)
        ax.set_ylabel("AI household score", fontsize=8.5)
        ax.tick_params(labelsize=7.5)
    # 6th cell = note
    ax = axes[5]; ax.axis("off")
    ax.text(0.0, 0.95,
            "Each point = one household (n=937),\n"
            "matched 1-to-1 by socio-economic profile.\n\n"
            "On the dashed line = AI reproduces that\n"
            "household. A round cloud = right spread,\n"
            "wrong households (ICC near 0).\n\n"
            f"Anchor model: {label}\n"
            "Orange = marginalized (MG, n=148)\n"
            "Blue = non-marginalized (NMG, n=789)",
            transform=ax.transAxes, va="top", ha="left", fontsize=8.6)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/{fname}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved -> {OUT}/{fname}.png/.pdf")
    # also print the numbers
    print("  construct  ICC      95% CI")
    for c in CONSTRUCTS:
        d = M.dropna(subset=[c + "_h", c + "_a"])
        xv, yv = d[c+"_h"].values, d[c+"_a"].values
        lo, hi = icc_ci(xv, yv)
        print("  %-9s %+.3f   [%+.3f, %+.3f]" % (c, icc_a1(xv, yv), lo, hi))


# ---------------- FIG 1: study design schematic ----------------
def box(ax, xy, w, h, text, fc="white", ec=HUMAN_INK, lw=1.2, fs=9, ls="solid", tc="black"):
    x, y = xy
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.03",
                       fc=fc, ec=ec, lw=lw, ls=ls, mutation_aspect=1)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc, zorder=10)


def arrow(ax, p0, p1, ls="solid", color=HUMAN_INK, lw=1.4):
    a = FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=12,
                        lw=lw, color=color, ls=ls, shrinkA=2, shrinkB=2)
    ax.add_patch(a)


def fig1(fname="fig1_study_design"):
    fig, ax = plt.subplots(figsize=(9.6, 4.6)); ax.set_xlim(0, 100); ax.set_ylim(0, 56); ax.axis("off")
    # TOP = HUMAN (dark anchor)
    box(ax, (1, 38), 26, 13,
        "Survey of flood-prone\nhouseholds\nn=937\n(148 marginalized /\n789 non-marginalized)",
        fc="#EDEDED", ec=HUMAN_INK, lw=1.6, fs=8.5)
    box(ax, (34, 38), 28, 13,
        "Human PMT / PADM\nflood-adaptation\ndecision model\n(validated baseline:\nCFI .92, RMSEA .05)",
        fc="#EDEDED", ec=HUMAN_INK, lw=1.6, fs=8.5)
    arrow(ax, (27, 44.5), (34, 44.5))
    ax.text(14, 53.4, "HUMAN  (reference)", fontsize=9.5, weight="bold", color=HUMAN_INK)
    # BOTTOM = AI (instrument, dashed light)
    AIc = "#555555"
    box(ax, (1, 6), 26, 13,
        "Household socio-economic\n& demographic\nPROFILE only",
        fc="white", ec=AIc, lw=1.2, fs=8.5, ls=(0, (4, 2)))
    box(ax, (34, 8.5), 13.5, 9, "LLM\n(instrument\nunder test)", fc="white", ec=AIc, lw=1.2, fs=8, ls=(0, (4, 2)))
    box(ax, (52, 8.5), 14, 9, "AI-generated\nhousehold", fc="white", ec=AIc, lw=1.2, fs=8.5, ls=(0, (4, 2)))
    box(ax, (70, 8.5), 15, 9, "Same elicitation\ninstrument ->\nAI responses", fc="white", ec=AIc, lw=1.2, fs=8, ls=(0, (4, 2)))
    arrow(ax, (27, 12.8), (34, 12.8), ls=(0, (4, 2)), color=AIc)
    arrow(ax, (47.5, 13), (52, 13), ls=(0, (4, 2)), color=AIc)
    arrow(ax, (66, 13), (70, 13), ls=(0, (4, 2)), color=AIc)
    ax.text(14, 20.6, "AI  (instrument under test)", fontsize=9.5, weight="bold", color=AIc)
    # WITHHELD callout
    box(ax, (16, 25.5), 66, 8,
        "WITHHELD from the model:  survey answers  -  marginalization label  -  population distribution",
        fc="#FFF3E0", ec=MG_C, lw=1.3, fs=8.0, tc="#7a3b00")
    arrow(ax, (40.5, 25.5), (40.5, 18.5), color=MG_C, lw=1.2)
    # link profile from survey (top-left) down
    arrow(ax, (14, 38), (14, 19), color=AIc, ls=(0, (4, 2)), lw=1.1)
    # COMPARE box on the right
    box(ax, (88, 20, ) if False else (87.5, 20), 12, 16,
        "Compare\nhuman vs AI\nhouseholds:\n\nH1 distribution\nH2 structure\nH3 group\n(equity)",
        fc="#E8F0FE", ec="#0072B2", lw=1.4, fs=8)
    arrow(ax, (62, 44.5), (93.5, 36), color="#0072B2", lw=1.2)
    arrow(ax, (85, 13), (93.5, 20), color="#0072B2", lw=1.2)
    ax.text(50, 0.6, "Answer-blind reconstruction: any match must be inferred from the profile, not echoed from withheld answers.",
            ha="center", fontsize=8.0, style="italic", color="0.25")
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/{fname}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved -> {OUT}/{fname}.png/.pdf")


if __name__ == "__main__":
    TAG = sys.argv[1] if len(sys.argv) > 1 else "fiwg12b"   # anchor (default gemma4:12b)
    NAME = {"fiwg12b": "gemma4:12b", "fiwllama": "llama3.1:8b", "fiwe4b": "gemma4:e4b",
            "fiwolmo": "olmo2:7b", "fiwq38": "qwen3:8b", "fiwq35": "qwen3.5:4b"}.get(TAG, TAG)
    print("[fig1] study design schematic")
    fig1()
    print(f"[fig2] person-level human-vs-AI scatter (anchor {NAME})")
    M = build_matched(f"outputs/itemwise_full/llm_sem_data_{TAG}_itemwise.csv")
    print("  matched households:", len(M))
    fig2(M, label=NAME, fname=f"fig2_person_scatter_{TAG}")
