"""Paper-ready figure suite (FIGURE_PLAN) for the flood-adaptation x LLM paper.

Households = subject; LLM = instrument. All figures obey src/figstyle.py (§1).
Outputs vector PDF + PNG preview to outputs/paper_figs/.

Run from repo root:
  python src/make_paper_figs.py            # all implemented figures
  python src/make_paper_figs.py --figs 1 3 # selected
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root on sys.path
import os
import argparse
import numpy as np
import pandas as pd
from scipy.stats import norm

import figstyle as F
from figstyle import plt, CONS_ORDER, ccolor, cedge, HUMAN, LLM
import config
from sem_analysis import build_survey_dataset, load_llm_dataset

PREV = "outputs/e4b_full"   # n=937 full sample (was e4b_fullsample_preview at n~518)

# SHOWCASE switched e4b->llama 2026-06-05 (e4b had a Gemma-family SC/SP cap artifact; llama is clean + literature-standard)
SHOWCASE_SEM = "outputs/llm_sem_data_full-llama31-8b.csv"
SHOWCASE_PATHS = "outputs/sem_paths_full-llama31-8b.csv"
SHOWCASE_LABEL = "llama3.1:8b"


def composites(df):
    out = {}
    for c in CONS_ORDER:
        items = [i for i in config.CONSTRUCT_ITEMS[c] if i in df.columns]
        if items:
            out[c] = df[items].mean(axis=1)
    return pd.DataFrame(out)


def ci_from_p(est, p):
    """95% CI of a coefficient from its estimate + two-sided p (recover SE via z)."""
    p = max(min(float(p), 1 - 1e-12), 1e-12)
    z = abs(norm.ppf(p / 2.0))
    se = abs(est) / z if z > 0 else np.nan
    return est - 1.96 * se, est + 1.96 * se


def half_violin(ax, data, pos, side, color, width=0.9, alpha=0.6, show_sd=False):
    """Split-violin half ('left'/'right') at x=pos, with a mean tick (and an
    optional +/-1 SD whisker). Shows a group/source difference in the context of
    its full distribution + spread."""
    data = np.asarray(data, float); data = data[~np.isnan(data)]
    v = ax.violinplot([data], positions=[pos], widths=width, showextrema=False)
    b = v["bodies"][0]
    vx = b.get_paths()[0].vertices[:, 0]
    b.get_paths()[0].vertices[:, 0] = np.minimum(vx, pos) if side == "left" else np.maximum(vx, pos)
    b.set_facecolor(color); b.set_alpha(alpha); b.set_edgecolor("#333"); b.set_linewidth(0.5)
    m = float(data.mean())
    x0, x1 = (pos - width / 2 + 0.03, pos) if side == "left" else (pos, pos + width / 2 - 0.03)
    ax.plot([x0, x1], [m, m], color="#222", lw=1.3, zorder=5)
    if show_sd:
        sd = float(np.std(data, ddof=1))
        xb = pos - 0.18 if side == "left" else pos + 0.18
        ax.plot([xb, xb], [m - sd, m + sd], color="#222", lw=1.0, zorder=6)
        for yy in (m - sd, m + sd):
            ax.plot([xb - 0.04, xb + 0.04], [yy, yy], color="#222", lw=0.8, zorder=6)
    return m


def paired_scores(llm_csv):
    """Replay the elicitation pairing -> {construct: (human_arr, ai_arr)} aligned per household."""
    from run_elicitation import load_survey, build_profiles
    from metrics_l3_ceiling import cscore
    survey = load_survey()
    ai = pd.read_csv(llm_csv)
    rng = np.random.RandomState(42)
    src = {}
    for g in config.GROUPS:
        for p in build_profiles(survey, g, None, rng):
            src[(g, p.profile_id)] = p.source_row
    ai_keys = list(zip(ai["group"], ai["profile_id"].astype(int)))
    out = {}
    for c in CONS_ORDER:
        hsc, asc = cscore(survey, c), cscore(ai, c)
        H, A = [], []
        for j, k in enumerate(ai_keys):
            if k in src:
                hh, vv = hsc.get(src[k]), asc.iloc[j]
                if pd.notna(hh) and pd.notna(vv):
                    H.append(float(hh)); A.append(float(vv))
        out[c] = (np.array(H), np.array(A))
    return out


# ----------------------------------------------------------------------------- Fig 1
def fig1_compression():
    """Fig 2 (headline): split-violin on ONE panel = level (mean tick) + spread
    (kernel width and +/-1 SD whisker). e4b representative; compression replicates
    on phi4 + gemma3:4b. Precise numbers + verdicts (Cohen's d, SD ratio with CI,
    ICC) live in Table 1, not on the figure."""
    import matplotlib.patches as mpatches
    hum = composites(build_survey_dataset(grouping="mgnmg"))
    llm = composites(load_llm_dataset(SHOWCASE_SEM))
    cons = [c for c in CONS_ORDER if c in hum and c in llm]
    wrapped = [F.CONSTRUCT_FULL[c].replace(" ", "\n") for c in cons]
    x = np.arange(len(cons))
    fig, ax = plt.subplots(figsize=(F.W15, 82 * F.MM))
    for xi, c in zip(x, cons):
        half_violin(ax, hum[c], xi, "left", HUMAN["color"], show_sd=True)
        half_violin(ax, llm[c], xi, "right", LLM["color"], show_sd=True)
    ax.set_xticks(x); ax.set_xticklabels(wrapped)
    ax.set_ylabel("construct score (item scale)")
    ax.set_ylim(0.8, 5.2)
    F.legend_above(ax, handles=[
        mpatches.Patch(fc=HUMAN["color"], alpha=0.6, ec="#333", label="human survey (n=937)"),
        mpatches.Patch(fc=LLM["color"], alpha=0.6, ec="#333", label=f"AI-generated household ({SHOWCASE_LABEL})")])
    fig.tight_layout()
    F.save(fig, "fig1_levels_spread")
    plt.close(fig)


# ----------------------------------------------------------------------------- Fig 3
def fig3_equity_levels():
    """SQ3 SI figure — subgroup distributions (DESCRIPTIVE). The Fig-2 human-vs-LLM
    comparison FACETED by subgroup: (a) non-marginalized, (b) marginalized, showing the
    LLM-driven households compress in BOTH groups. No per-construct equity flag on the
    figure (the equity SQ is exploratory and model-contingent); per-construct verdicts
    (incl. the e4b-only coping-appraisal exception) are in Table E, systematic blind-spot
    test null (p=0.34). SQ3 body = SI-B targeting consequence. Left = human, right = LLM."""
    import matplotlib.patches as mpatches
    hdf = build_survey_dataset(grouping="mgnmg")
    hcomp = composites(hdf); hgrp = hdf["group"].values
    ldf = load_llm_dataset(SHOWCASE_SEM)
    lcomp = composites(ldf); lgrp = ldf["group"].values
    cons = [c for c in CONS_ORDER if c in hcomp and c in lcomp]
    x = np.arange(len(cons))
    HC, LC = HUMAN["color"], LLM["color"]
    # Violin is DESCRIPTIVE ONLY: no per-construct equity flag on the figure (the equity SQ
    # is exploratory and model-contingent). Per-construct equity verdicts -- including the
    # e4b-only coping-appraisal exception (delta-gap -0.43, CI [-0.57,-0.27], DIFFERENT in e4b
    # but INCONCLUSIVE in phi4/gemma3:4b) -- live in Table E. Systematic blind-spot test null
    # (p=0.34). CORE: no equity gotcha.
    flag = set()

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(F.W2, 82 * F.MM), sharey=True)
    for ax, g, lab in [(axA, "NMG", "non-marginalized (n=789)"), (axB, "MG", "marginalized (n=148)")]:
        for xi, c in zip(x, cons):
            half_violin(ax, hcomp[c][hgrp == g], xi, "left", HC)
            half_violin(ax, lcomp[c][lgrp == g], xi, "right", LC)
        ax.set_xticks(x); ax.set_xticklabels([F.CONSTRUCT_FULL[c].replace(" ", "\n") for c in cons], fontsize=6.5)
        ax.set_ylim(0.8, 5.2)
        ax.text(0.97, 0.98, lab, transform=ax.transAxes, fontsize=7.5, va="top", ha="right", fontweight="bold")
        for tl, c in zip(ax.get_xticklabels(), cons):   # flag the equity-distorted constructs
            if c in flag:
                tl.set_fontweight("bold"); tl.set_color("#b00000")
    axB.text(0.03, 0.05, "Subgroup distributions (e4b): the AI-generated households compress in BOTH\ngroups. Per-construct equity verdicts in Table E; blind-spot test n.s. (p=0.34).",
             transform=axB.transAxes, fontsize=5.6, va="bottom", color="#555", style="italic")
    axA.set_ylabel("construct score (item scale)")
    F.panel(axA, "a"); F.panel(axB, "b")
    F.legend_above(axA, handles=[mpatches.Patch(fc=HC, alpha=0.6, ec="#333", label="human survey"),
                                 mpatches.Patch(fc=LC, alpha=0.6, ec="#333", label=f"AI-generated household ({SHOWCASE_LABEL})")])
    F.preliminary_flag(axB, "e4b; per-construct equity verdicts in Table E (blind-spot test n.s.)")
    fig.tight_layout()
    F.save(fig, "fig3_equity_levels")
    plt.close(fig)


# ----------------------------------------------------------------------------- Fig 2
def fig2_personlevel():
    from run_elicitation import load_survey, build_profiles
    from metrics_l3_ceiling import icc_a1, cscore
    from cfa_fit import cronbach_alpha
    survey = load_survey()
    ai = pd.read_csv(SHOWCASE_SEM)
    rng = np.random.RandomState(42)
    src = {}
    for g in config.GROUPS:
        for p in build_profiles(survey, g, None, rng):
            src[(g, p.profile_id)] = p.source_row
    ai_keys = list(zip(ai["group"], ai["profile_id"].astype(int)))
    cons = list(CONS_ORDER)
    hsc = {c: cscore(survey, c) for c in cons}   # indexed by survey source_row
    asc = {c: cscore(ai, c) for c in cons}       # indexed by ai row position
    rows = []
    for c in cons:
        hv, av = [], []
        for j, k in enumerate(ai_keys):
            if k in src:
                hh, vv = hsc[c].get(src[k]), asc[c].iloc[j]
                if pd.notna(hh) and pd.notna(vv):
                    hv.append(float(hh)); av.append(float(vv))
        hv, av = np.array(hv), np.array(av)
        if len(hv) < 10:
            continue
        icc = icc_a1(hv, av)
        rb = np.random.RandomState(7); n = len(hv)
        bs = [icc_a1(hv[s], av[s]) for s in (rb.randint(0, n, n) for _ in range(1000))]
        lo, hi = np.nanpercentile(bs, [2.5, 97.5])
        aH = cronbach_alpha(survey, config.CONSTRUCT_ITEMS[c])
        aA = cronbach_alpha(ai, config.CONSTRUCT_ITEMS[c])
        ceil = np.sqrt(max(aH, 0) * max(aA, 0))
        rows.append((c, icc, lo, hi, 100 * icc / ceil if ceil > 0 else np.nan, n, ceil))
    print("[fig2] ICC:", {r[0]: round(r[1], 2) for r in rows})

    fig, ax = plt.subplots(figsize=(112 * F.MM, 72 * F.MM))
    y = np.arange(len(rows))[::-1]
    for yi, (c, icc, lo, hi, pct, n, ceil) in zip(y, rows):
        ax.plot([icc, ceil], [yi, yi], color="#cfcfcf", lw=4, alpha=0.7, zorder=1,
                solid_capstyle="round")            # achieved -> attainable gap
        ax.plot(ceil, yi, marker="|", ms=13, color="#555", mew=1.7, zorder=4)   # reliability ceiling
        ax.errorbar(icc, yi, xerr=[[max(icc - lo, 0)], [max(hi - icc, 0)]], fmt="o",
                    color=ccolor(c), mec="#333", mfc=ccolor(c), ms=6, capsize=2.5, lw=1, zorder=3)
        ax.text(ceil + 0.025, yi, f"{pct:.0f}%", va="center", fontsize=6.8, color="#555")
    ax.axvline(0.5, ls=":", color="#aaa", lw=0.8)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(0, 1.0); ax.set_xlabel("ICC(A,1): household-by-household agreement (human vs LLM)")
    ax.plot([], [], marker="o", ls="none", color="#555", label="achieved ICC (95% CI)")
    ax.plot([], [], marker="|", ls="none", color="#555", mew=1.7, ms=10, label="reliability ceiling")
    F.legend_above(ax, ncol=2)
    fig.tight_layout(); F.save(fig, "fig2_person_level"); plt.close(fig)


# ----------------------------------------------------------------------------- Fig 4
def _struc(path):
    d = pd.read_csv(path)
    d = d[(d["kind"] == "structural") & (d["group"] == "POOLED")].copy()
    return d[~d["path"].str.contains("MG_dummy")]


def fig4_structure():
    h, e = _struc("outputs/sem_paths_survey.csv"), _struc(SHOWCASE_PATHS)
    m = h[["path", "lval", "est_std", "p_value"]].merge(
        e[["path", "est_std", "p_value"]], on="path", suffixes=("_h", "_e")).dropna()
    m["_dist"] = (m["est_std_e"] - m["est_std_h"]).abs()
    m = m.sort_values("_dist").reset_index(drop=True)   # bottom=matches, top=most distorted
    y = np.arange(len(m))

    fig, ax = plt.subplots(figsize=(F.W2, 96 * F.MM))
    for i, r in m.iterrows():
        hb, eb = r["est_std_h"], r["est_std_e"]
        ax.plot([hb, eb], [i, i], color="#cccccc", lw=2.0, zorder=1, solid_capstyle="round")  # neutral connector (only human/LLM carry colour)
        hl, hh = ci_from_p(hb, r["p_value_h"]); el, eh = ci_from_p(eb, r["p_value_e"])
        ax.errorbar(hb, i, xerr=[[hb - hl], [hh - hb]], fmt="o", color=HUMAN["color"],
                    mfc=HUMAN["mfc"], ms=5, capsize=2, lw=0.9, zorder=3)
        ax.errorbar(eb, i, xerr=[[eb - el], [eh - eb]], fmt="o", color=LLM["color"],
                    mfc="white", ms=5, capsize=2, lw=0.9, zorder=3)
        if hb * eb < 0:
            ax.text((hb + eb) / 2, i + 0.24, "reversed", ha="center", fontsize=5.8,
                    color="#b00000", style="italic")
    ax.axvline(0, color="#333", lw=0.8, zorder=1)
    _fl = F.CONSTRUCT_FULL
    plabels = [f"{_fl.get(p.split('~')[1], p.split('~')[1])} → {_fl.get(p.split('~')[0], p.split('~')[0])}" for p in m["path"]]
    ax.set_yticks(y); ax.set_yticklabels(plabels, fontsize=6.5)
    ax.set_xlabel("standardized path coefficient ($\\beta$)")
    ax.plot([], [], color=HUMAN["color"], marker="o", ls="-", label="human (n=937)")
    ax.plot([], [], color=LLM["color"], marker="o", mfc="white", ls="--", label=f"AI-generated household ({SHOWCASE_LABEL})")
    F.legend_above(ax)
    fig.tight_layout()
    fig.text(0.5, -0.01, "e4b representative; no path reaches equivalence in phi4 or gemma3:4b either (which paths distort is model-dependent).",
             ha="center", va="top", fontsize=6, color="#7a7a7a", style="italic")
    F.save(fig, "fig4_structure_PRELIM"); plt.close(fig)


# ----------------------------------------------------------------------------- Fig 5
def fig5_protocol():
    rungs = [("L0", "estimability", "can the elicited data even be fit?", "screen"),
             ("L1", "distribution / variance", "between-household SD ratio", "compressed"),
             ("L2", "measurement invariance", "same scale as people? (CFI / $\\Delta$CFI)", "fails"),
             ("L3", "person level", "ICC vs reliability ceiling", "weak (11-25%)"),
             ("L4", "structure", "path recovery (sign + magnitude)", "distorted")]
    n = len(rungs)
    fig, ax = plt.subplots(figsize=(F.W15, 96 * F.MM)); ax.axis("off")
    for i, (lab, name, metric, verd) in enumerate(rungs):
        yy = n - 1 - i
        ax.add_patch(plt.Rectangle((0.06, yy + 0.12), 0.88, 0.76, fc="#eef2f6", ec="#5a6b80", lw=0.8))
        ax.text(0.10, yy + 0.5, lab, fontsize=12, fontweight="bold", va="center", color="#22364d")
        ax.text(0.22, yy + 0.62, name, fontsize=8.6, fontweight="bold", va="center")
        ax.text(0.22, yy + 0.33, metric, fontsize=7, va="center", color="#444")
        ax.text(0.92, yy + 0.5, verd, fontsize=7.5, va="center", ha="right", color="#b00000", style="italic")
        if i < n - 1:
            ax.annotate("", xy=(0.5, yy + 0.04), xytext=(0.5, yy + 0.12),
                        arrowprops=dict(arrowstyle="-|>", color="#5a6b80", lw=1.0))
    ax.set_xlim(0, 1); ax.set_ylim(-0.05, n + 0.15)
    fig.tight_layout(); F.save(fig, "fig5_protocol"); plt.close(fig)


# ----------------------------------------------------------------------------- SI-1
def siA_reliability():
    r1, r2 = _struc(os.path.join(PREV, "sem_paths_e4b-run1.csv")), _struc(os.path.join(PREV, "sem_paths_e4b-run2.csv"))
    m = r1[["path", "est_std"]].merge(r2[["path", "est_std"]], on="path", suffixes=("_1", "_2")).dropna()
    r = np.corrcoef(m["est_std_1"], m["est_std_2"])[0, 1]
    fig, ax = plt.subplots(figsize=(F.W1, F.W1))
    lim = [m[["est_std_1", "est_std_2"]].min().min() - 0.1, m[["est_std_1", "est_std_2"]].max().max() + 0.1]
    ax.plot(lim, lim, ls="--", color="#999", zorder=1)
    ax.scatter(m["est_std_1"], m["est_std_2"], color=F.OI["sky"], edgecolor="#333", lw=0.4, s=34, zorder=3)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("run 1   standardized $\\beta$"); ax.set_ylabel("run 2   standardized $\\beta$")
    ax.text(0.04, 0.96, f"r = {r:.2f}", transform=ax.transAxes, fontsize=8, fontweight="bold", va="top")
    F.preliminary_flag(ax, "PRELIMINARY  e4b 2-run stability, n=937 (not a $\\geq$5-run reliability distribution)")
    fig.tight_layout(); F.save(fig, "siA_reliability"); plt.close(fig)


# ----------------------------------------------------------------------------- Fig 6 (consequence)
def siB_consequence():
    # SQ3 consequence: LLM-driven targeting recall vs 25% random. The honest SQ3
    # result: the Fig 4 faceted violins show no systematic subgroup distortion under
    # the CI-gated rule; this poor targeting follows from the compression. Cross-ref Table E.
    pairs = paired_scores(SHOWCASE_SEM)
    cons = [c for c in CONS_ORDER if len(pairs[c][0]) > 20]
    def _recall(h, a):
        hf = h <= np.quantile(h, 0.25); af = a <= np.quantile(a, 0.25)   # lowest-quartile = priority
        return 100.0 * (hf & af).sum() / max(hf.sum(), 1)
    rows = []
    for c in cons:
        H, A = pairs[c]
        recall = _recall(H, A)
        rb = np.random.RandomState(7); m = len(H)
        bs = [_recall(H[s], A[s]) for s in (rb.randint(0, m, m) for _ in range(1000))]
        lo, hi = np.nanpercentile(bs, [2.5, 97.5])
        rows.append((c, recall, lo, hi))
    print("[siB] recall%+CI:", {c: (round(r), round(lo), round(hi)) for c, r, lo, hi in rows})

    fig, ax = plt.subplots(figsize=(F.W15, 74 * F.MM))
    x = np.arange(len(rows))
    # single LLM-orange (whole suite: orange = the LLM instrument); the 25%
    # reference line + bar heights carry the message, not per-construct color.
    ax.bar(x, [r[1] for r in rows], color=LLM["color"],
           edgecolor="#9c6500", width=0.62, zorder=2)
    ax.axhline(25, ls="--", color="#555", lw=1, zorder=3)
    ax.text(len(rows) - 0.45, 26.5, "random targeting (25%)", ha="right", fontsize=6.5, color="#555")
    for xi, (c, rc, lo, hi) in zip(x, rows):
        ax.errorbar(xi, rc, yerr=[[rc - lo], [hi - rc]], fmt="none", ecolor="#333", capsize=3, lw=1, zorder=4)
        ax.text(xi, hi + 1.5, f"{rc:.0f}%", ha="center", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels([F.CONSTRUCT_FULL[r[0]].replace(" ", "\n") for r in rows], fontsize=7)
    ax.set_ylim(0, 62)
    ax.set_ylabel("% of priority households the LLM-driven tool reaches")
    fig.tight_layout()
    fig.text(0.5, -0.02, "e4b; poor targeting follows from the between-household compression, which replicates on phi4 and gemma3:4b.",
             ha="center", va="top", fontsize=6, color="#7a7a7a", style="italic")
    F.save(fig, "siB_consequence"); plt.close(fig)


# ----------------------------------------------------------------------------- Fig 1 (study design — domain-first, avoids the "AI paper" label)
def fig0_study_design():
    from matplotlib.patches import FancyBboxPatch
    rows = [
        ("1 · THE QUESTION  (households, not models)",
         "Who acts before the flood? Household protective decisions — threat & coping\nappraisal + social / institutional context (PMT / PADM) — across an equity-stratified\npopulation (marginalized n=148 vs non-marginalized n=789).", "#1b3a5c"),
        ("2 · VALIDATED HUMAN BASELINE  (ground truth)",
         "Passaic River Basin survey (n=937) -> PMT / PADM structural model =\nthe local decision process the field wants to reproduce.", "#1b5c3a"),
        ("3 · THE INSTRUMENT UNDER TEST",
         "Can LLM-driven households substitute for surveyed ones? Build them label-blind\nfrom background circumstances ONLY — survey answers withheld\n(de-circularized; unlike RAG-injected agents).", "#7a4a12"),
        ("4 · LAYERED VALIDITY CHECK",
         "Compare AI vs human, each rung vs a reliability ceiling:\nL0 estimable | L1 variance COMPRESSED | L2 not same scale | L3 person-level WEAK | L4 structure DISTORTED.", "#3a1b5c"),
        ("-> VERDICT",
         "Selective fidelity: reproduces the population-typical, but fails the local,\nthe individual, and the equity signal.", "#7a3b00"),
    ]
    n = len(rows); bh = 0.82; gap = 0.30; top = n * (bh + gap)
    fig, ax = plt.subplots(figsize=(F.W15, 120 * F.MM)); ax.axis("off")
    for i, (head, body, col) in enumerate(rows):
        yc = top - i * (bh + gap) - bh / 2
        fc = "#fff6ea" if head.startswith("->") else "#f4f6f8"
        ax.add_patch(FancyBboxPatch((0.04, yc - bh / 2), 0.92, bh, boxstyle="round,pad=0.015", fc=fc, ec=col, lw=1.3))
        ax.text(0.065, yc + bh / 2 - 0.15, head, fontsize=8.4, fontweight="bold", color=col, va="top")
        ax.text(0.065, yc + bh / 2 - 0.39, body, fontsize=7.0, color="#222", va="top")
        if i < n - 1:
            ax.annotate("", xy=(0.5, yc - bh / 2 - gap + 0.03), xytext=(0.5, yc - bh / 2 - 0.01),
                        arrowprops=dict(arrowstyle="-|>", color="#888", lw=1.5))
    ax.set_xlim(0, 1); ax.set_ylim(0, top + 0.05)
    fig.tight_layout(); F.save(fig, "fig1_study_design"); plt.close(fig)


FIGS = {0: fig0_study_design, 1: fig1_compression, 3: fig3_equity_levels,
        4: fig4_structure, 6: siA_reliability, 7: siB_consequence}  # fig5_protocol dropped -> merged into Fig 1; fig6->siB (SI)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--figs", nargs="*", type=int, default=sorted(FIGS))
    a = ap.parse_args()
    F.apply_style()
    for n in a.figs:
        if n in FIGS:
            FIGS[n]()
        else:
            print(f"(fig {n} not implemented yet)")


if __name__ == "__main__":
    main()
