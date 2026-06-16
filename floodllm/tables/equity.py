"""T4.4 within-group spread and structure table."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
from scipy.stats import norm, ttest_ind

from floodllm import registry
from floodllm.analysis.stats_providers import MODEL_DISPLAY, compute_equity, compute_equity_runs
from floodllm.paths import ROOT




def star(p_value):
    return "***" if p_value < .001 else "**" if p_value < .01 else "*" if p_value < .05 else ""


def _fmt_beta(value, p_value):
    return "n/a" if pd.isna(value) else f"{value:+.2f}{star(p_value)}"


def _se_from_p(beta, p_value):
    """Approximate the standard error of a coefficient from its (two-tailed Wald) p-value:
    z = beta/SE, p = 2(1-Phi(|z|)) -> SE = |beta| / Phi^-1(1 - p/2). Used for the between-group
    beta-difference test (the rigorous version is a within-group bootstrap; flagged in the footer)."""
    if pd.isna(beta) or abs(float(beta)) < 1e-9:   # SE not recoverable from p for a ~zero coefficient
        return np.nan
    z = norm.ppf(1 - max(float(p_value), 1e-16) / 2)
    return abs(float(beta)) / z if z > 0 else np.nan


def _disparity_verdict(gap_h, p_h, gap_a, p_a):
    """Does the LLM reproduce the human MG-NMG difference? gap = MG - NMG on each side.
    A 'real' human disparity needs |gap_h| >= 0.10 AND p_h < .05; manufacture = human ~flat
    but LLM shows a sizable significant gap."""
    if pd.isna(gap_h) or pd.isna(gap_a):           # non-estimable path (e.g. degenerate MG fit)
        return "n/a (non-estimable)"
    human_real = (p_h < .05) and (abs(gap_h) >= 0.10)
    same_sign = (gap_h > 0) == (gap_a > 0)
    if not human_real:
        if (p_a < .05) and (abs(gap_a) >= 0.20):
            return "LLM MANUFACTURES"
        return "no human disparity" if abs(gap_h) < 0.10 else "human n.s. (underpowered)"
    return "reproduced" if (same_sign and p_a < .05) else "distorted"


def between_group_levels(arm="nothink", model="fe"):
    """Per construct, does the LLM reproduce the human MG-vs-NMG LEVEL gap? Welch's two-sample t
    (MG vs NMG), run separately on the human and the LLM side (run-1 per-household values).
    Returns [(construct, label, human_gap, human_p, llm_gap, llm_p, verdict)]; gap = mean(MG)-mean(NMG).
    Shared by the .txt table and the .docx so they cannot drift."""
    eq = compute_equity(arm, model)
    sp = eq[eq["section"] == "spread"]
    by_gc = {(r.group, r.construct): r for r in sp.itertuples(index=False)}
    order = list(dict.fromkeys((r.construct, r.construct_label) for r in sp.itertuples(index=False)))
    rows = []
    for con, clabel in order:
        rMG, rNMG = by_gc.get(("MG", con)), by_gc.get(("NMG", con))
        if rMG is None or rNMG is None:
            continue
        hM, hN = np.asarray(rMG.human_values, float), np.asarray(rNMG.human_values, float)
        aM, aN = np.asarray(rMG.ai_values, float), np.asarray(rNMG.ai_values, float)
        if min(len(hM), len(hN), len(aM), len(aN)) < 3:
            continue
        _, ph = ttest_ind(hM, hN, equal_var=False)
        _, pa = ttest_ind(aM, aN, equal_var=False)
        gh, ga = hM.mean() - hN.mean(), aM.mean() - aN.mean()
        rows.append((con, clabel, gh, ph, ga, pa, _disparity_verdict(gh, ph, ga, pa)))
    return rows


def between_group_structure(arm="nothink", model="fe"):
    """Per path, does the LLM reproduce the human MG-vs-NMG beta gap? z-test on (b_MG - b_NMG),
    SE backed out from each within-group p (rigorous = within-group bootstrap; flagged in captions).
    Returns [(path_num, path_label, human_dbeta, human_p, llm_dbeta, llm_p, verdict)]. LLM beta =
    median of the N runs. Shared by the .txt table and the .docx."""
    stats = compute_equity_runs(arm, model)
    structure = stats[stats["section"] == "structure"]
    ordered = (structure[["path_key", "path_label", "path_num"]]
               .drop_duplicates().sort_values("path_num"))
    by_group = {
        g: {r.path_key: (r.human_beta, r.human_p, r.ai_beta, r.ai_p)
            for r in structure[structure["group"] == g].itertuples(index=False)}
        for g in ["MG", "NMG"]
    }
    rows = []
    for prow in ordered.itertuples(index=False):
        key, label, pnum = prow.path_key, prow.path_label, int(prow.path_num)
        hMb, hMp, aMb, aMp = by_group["MG"].get(key, (np.nan, 1, np.nan, 1))
        hNb, hNp, aNb, aNp = by_group["NMG"].get(key, (np.nan, 1, np.nan, 1))
        dh = hMb - hNb
        zh = dh / np.hypot(_se_from_p(hMb, hMp), _se_from_p(hNb, hNp))
        ph = 2 * (1 - norm.cdf(abs(zh)))
        da = aMb - aNb
        za = da / np.hypot(_se_from_p(aMb, aMp), _se_from_p(aNb, aNp))
        pa = 2 * (1 - norm.cdf(abs(za)))
        rows.append((pnum, label, dh, ph, da, pa, _disparity_verdict(dh, ph, da, pa)))
    return rows


def render(arm="nothink", model="figure3"):
    # LLM side = MEDIAN across the N complete runs (not run-averaged); spread shows the [min,max]
    # run range; per-path structure run range lives in structural_betas_by_group.csv.
    stats = compute_equity_runs(arm, model)
    n_runs = int(stats["n_runs"].iloc[0])
    spread = stats[stats["section"] == "spread"]
    structure = stats[stats["section"] == "structure"]
    ordered = (structure[["path_key", "path_label", "path_num"]]
               .drop_duplicates().sort_values("path_num"))   # 9 (figure3) or 12 (fe)
    by_group = {
        group: {
            row.path_key: (row.human_beta, row.human_p, row.ai_beta, row.ai_p)
            for row in structure[structure["group"] == group].itertuples(index=False)
        }
        for group in ["MG", "NMG"]
    }

    out = io.StringIO()
    print(f"TABLE A (sec 4.4 within-group SPREAD): SD ratio LLM/human per construct; "
          f"LLM = median of {n_runs} runs, [.,.] = min-max across runs (not run-averaged).", file=out)
    print("ratio < ~0.9 = LLM compresses within-group household-to-household variation.", file=out)
    # wide: one row per construct; MG | NMG columns, each = SD ratio [run range]
    print("%-28s %-24s %-24s" % ("", "------ MG (n=148) ------", "----- NMG (n=789) -----"), file=out)
    print("%-28s %-24s %-24s" % ("construct", "SD ratio [run range]", "SD ratio [run range]"), file=out)
    by_gc = {(r.group, r.construct): r for r in spread.itertuples(index=False)}
    order = list(dict.fromkeys((r.construct, r.construct_label) for r in spread.itertuples(index=False)))
    for construct, clabel in order:
        def cell(group, _c=construct):
            r = by_gc.get((group, _c))
            return "—" if r is None else f"{r.sd_ratio:.2f} [{r.sd_ratio_min:.2f}, {r.sd_ratio_max:.2f}]"
        print("%-28s %-24s %-24s" % (f"{clabel} ({construct})", cell("MG"), cell("NMG")), file=out)

    print(f"\nTABLE B (sec 4.4 within-group STRUCTURE): per-group standardized beta, human / LLM "
          f"({MODEL_DISPLAY.get(model, model)} model); LLM = median of {n_runs} runs.", file=out)
    print("significance: *** p<.001  ** p<.01  * p<.05  (blank = n.s.); "
          "per-path run range is in structural_betas_by_group.csv. MG (n=148) is power-limited.", file=out)
    print(" #  %-26s %-22s %-22s" % ("path", "MG  H / LLM", "NMG  H / LLM"), file=out)
    for prow in ordered.itertuples(index=False):
        key, label, path_num = prow.path_key, prow.path_label, int(prow.path_num)

        def pair(group, _key=key):   # _key binds the loop var explicitly (closure-safe)
            human_beta, human_p, ai_beta, ai_p = by_group[group].get(_key, (np.nan, 1, np.nan, 1))
            return f"{_fmt_beta(human_beta, human_p)} / {_fmt_beta(ai_beta, ai_p)}"

        print(" %2d %-26s %-22s %-22s"
              % (path_num, label, pair("MG"), pair("NMG")), file=out)

    # ---- BETWEEN-group difference reproduction (does the LLM reproduce the human MG-NMG gap?) ----
    # Rows come from the shared between_group_* functions, so this .txt and the .docx cannot drift.
    print(f"\nTABLE C (sec 4.4 BETWEEN-group LEVEL difference): does the LLM reproduce the human MG-NMG "
          f"construct-level gap? Welch's t (MG vs NMG), gap = mean(MG) - mean(NMG), run-1 values.", file=out)
    print("CAVEAT: a same-sign gap is partly circular (MG is defined from the demographics fed to the LLM); "
          "read direction + reproduction, not magnitude.", file=out)
    print("%-28s %-20s %-20s %s" % ("construct", "HUMAN gap (p)", "LLM gap (p)", "verdict"), file=out)
    for con, clabel, gh, ph, ga, pa, v in between_group_levels(arm, model):
        print("%-28s %-20s %-20s %s"
              % (f"{clabel} ({con})", f"{gh:+.2f} ({star(ph) or 'n.s.'})",
                 f"{ga:+.2f} ({star(pa) or 'n.s.'})", v), file=out)

    print(f"\nTABLE D (sec 4.4 BETWEEN-group STRUCTURE difference): does the LLM reproduce the human MG-NMG "
          f"path-beta gap? z-test on (b_MG - b_NMG), LLM beta = median of {n_runs} runs.", file=out)
    print("CAVEAT: SE approximated from the within-group p (the rigorous test is a within-group bootstrap); "
          "the human MG (n=148) arm is power-limited, so most human between-group beta gaps are n.s.", file=out)
    print(" #  %-26s %-20s %-20s %s" % ("path", "HUMAN Δβ (p)", "LLM Δβ (p)", "verdict"), file=out)
    for path_num, label, dh, ph, da, pa, v in between_group_structure(arm, model):
        print(" %2d %-26s %-20s %-20s %s"
              % (path_num, label, f"{dh:+.2f} ({star(ph) or 'n.s.'})",
                 f"{da:+.2f} ({star(pa) or 'n.s.'})", v), file=out)
    print("\nverdict key: reproduced = human has a real gap and the LLM matches its sign+significance; "
          "distorted = human gap present but LLM differs; LLM MANUFACTURES = human ~flat but LLM imposes a gap.",
          file=out)
    return out.getvalue()


def main(arm="nothink", model="figure3"):
    text = render(arm, model)
    out = ROOT / registry.out_root(arm) / model / "paper_tables" / "T4.4_equity.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"saved -> {out.relative_to(ROOT).as_posix()}")
    return out


__all__ = ["main", "render", "star", "between_group_levels", "between_group_structure"]
