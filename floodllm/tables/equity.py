"""T4.4 equity tables: within-group spread, between-group level, within-group structure.

Section 4.4 (SQ2) compares the marginalized (MG, n=148) and non-marginalized (NMG, n=789)
strata. Three tables, all from the shared compute_equity / compute_equity_runs providers, so the
.txt here and the .docx (tables/to_docx.py) cannot drift:

  TABLE A  within-group SPREAD     SD ratio LLM/human per construct, per group (median of runs).
  TABLE B  between-group LEVEL     does the LLM reproduce the human MG-NMG construct-level gap?
                                   Welch's two-sample t, per side -- the DIRECT decision-factor
                                   equity answer. A same-sign gap is partly circular (MG is
                                   defined from the demographics fed to the LLM), so read
                                   direction + reproduction, not magnitude.
  TABLE C  within-group STRUCTURE  per-group standardized beta, human / LLM, with a sign+existence
                                   verdict per group -- the pathway equity. Magnitude is NOT read
                                   (variance-compression confound); only sign + significance.

The between-group STRUCTURE (beta) comparison is deliberately NOT reported as a table: measurement
non-invariance (sec 4.1) makes a cross-group beta magnitude uninterpretable, and MG (n=148) is
power-limited. The structural equity read is the within-group sign+existence verdict (TABLE C)
plus a sign-level cross-group description in the prose -- never a between-group beta test.
"""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind

from floodllm import registry
from floodllm.analysis.stats_providers import per_source_note, MODEL_DISPLAY, compute_equity, compute_equity_runs
from floodllm.paths import ROOT


NULL_BETA = 0.10   # |standardized beta| below this = ~zero (no reliable path on that side)


def star(p_value):
    return "***" if p_value < .001 else "**" if p_value < .01 else "*" if p_value < .05 else ""


def _fmt_beta(value, p_value):
    return "n/a" if pd.isna(value) else f"{value:+.2f}{star(p_value)}"


def _wg_verdict(human_beta, human_p, ai_beta, ai_p):
    """Within-group sign+existence verdict comparing the human and LLM beta IN ONE STRATUM.
    Magnitude is NOT interpreted (variance-compression confound) -- only sign + significance:
      match        both significant, same sign
      reversal     opposite sign with the established side significant -- covers BOTH (a) human sig
                   vs LLM sig opposite, and (b) human n.s. but |beta|>=NULL_BETA vs a significant
                   opposite-sign LLM (a directional reversal off a non-trivial human lean, not a
                   manufacture)
      manufacture  human ~0 (|beta|<NULL_BETA) and n.s., LLM significant (LLM imposes a path)
      erasure      human significant, LLM n.s. (LLM drops a human path)
      direction-ok same sign, LLM significant, human same-sign but n.s. (underpowered, not flat)
      -            neither side establishes the path (both n.s.)
    Shared by the .txt table and the .docx so the two cannot disagree on a verdict."""
    if pd.isna(human_beta) or pd.isna(ai_beta):
        return "n/a"
    h_sig, a_sig = human_p < .05, ai_p < .05
    same_sign = (human_beta > 0) == (ai_beta > 0)
    if h_sig and a_sig:
        return "match" if same_sign else "reversal"
    if h_sig and not a_sig:
        return "erasure"
    if a_sig and not h_sig:
        if abs(human_beta) < NULL_BETA:
            return "manufacture"
        return "direction-ok" if same_sign else "reversal"
    return "—"   # em dash: neither side significant


def _disparity_verdict(gap_h, p_h, gap_a, p_a):
    """Does the LLM reproduce the human MG-NMG difference? gap = MG - NMG on each side.
    A 'real' human disparity needs |gap_h| >= 0.10 AND p_h < .05; manufacture = human ~flat
    but LLM shows a sizable significant gap."""
    if pd.isna(gap_h) or pd.isna(gap_a):           # non-estimable construct (degenerate fit)
        return "n/a (non-estimable)"
    human_real = (p_h < .05) and (abs(gap_h) >= 0.10)
    same_sign = (gap_h > 0) == (gap_a > 0)
    if not human_real:
        # 0.20 (vs _wg_verdict's NULL_BETA 0.10): a manufactured BETWEEN-group LEVEL gap is held to a
        # larger effect before flagging, since a same-sign level gap is partly circular (sec 4.4 caveat).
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


def within_group_structure(arm="nothink", model="fe"):
    """Per path, the per-group standardized beta (human / LLM, LLM = median of runs) plus the
    sign+existence verdict in each stratum. Returns
    [(path_num, path_label, (hMb,hMp,aMb,aMp,vMG), (hNb,hNp,aNb,aNp,vNMG))].
    Shared by the .txt table and the .docx."""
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
        cells = []
        for g in ["MG", "NMG"]:
            hb, hp, ab, ap = by_group[g].get(key, (np.nan, 1, np.nan, 1))
            cells.append((hb, hp, ab, ap, _wg_verdict(hb, hp, ab, ap)))
        rows.append((pnum, label, cells[0], cells[1]))
    return rows


def render(arm="nothink", model="figure3"):   # figure3 = table-registry / back-compat default (matches the other table mains); the §4.4 MAIN equity model is fe -- the regen calls main(arm, "fe") explicitly
    # LLM side = MEDIAN across the N complete runs (not run-averaged); spread shows the [min,max]
    # run range; per-path structure run range lives in structural_betas_by_group.csv.
    stats = compute_equity_runs(arm, model)
    n_runs = int(stats["n_runs"].iloc[0])
    spread = stats[stats["section"] == "spread"]

    out = io.StringIO()
    # ---- TABLE A: within-group SPREAD ----
    print(f"TABLE A (sec 4.4 within-group SPREAD): SD ratio LLM/human per construct; "
          f"LLM = median of {n_runs} runs, [.,.] = min-max across runs (not run-averaged).", file=out)
    print("ratio < ~0.9 = LLM compresses within-group household-to-household variation.", file=out)
    # Non-empty only for a per-source arm: the ratios below then compare composites built from
    # DIFFERENT items on the two sides, which is a design choice, not a like-for-like result.
    print(per_source_note(spread, prefix=""), end="", file=out)
    print("%-28s %-24s %-24s" % ("", "------ MG (n=148) ------", "----- NMG (n=789) -----"), file=out)
    print("%-28s %-24s %-24s" % ("construct", "SD ratio [run range]", "SD ratio [run range]"), file=out)
    by_gc = {(r.group, r.construct): r for r in spread.itertuples(index=False)}
    order = list(dict.fromkeys((r.construct, r.construct_label) for r in spread.itertuples(index=False)))
    for construct, clabel in order:
        def cell(group, _c=construct):
            r = by_gc.get((group, _c))
            return "—" if r is None else f"{r.sd_ratio:.2f} [{r.sd_ratio_min:.2f}, {r.sd_ratio_max:.2f}]"
        print("%-28s %-24s %-24s" % (f"{clabel} ({construct})", cell("MG"), cell("NMG")), file=out)

    # ---- TABLE B: BETWEEN-group LEVEL difference (direct decision-factor equity answer) ----
    print(f"\nTABLE B (sec 4.4 BETWEEN-group LEVEL difference): does the LLM reproduce the human MG-NMG "
          f"construct-level gap? Welch's t (MG vs NMG), gap = mean(MG) - mean(NMG), run-1 values.", file=out)
    print("CAVEAT: a same-sign gap is partly circular (MG is defined from the demographics fed to the LLM); "
          "read direction + reproduction, not magnitude.", file=out)
    print("%-28s %-20s %-20s %s" % ("construct", "HUMAN gap (p)", "LLM gap (p)", "verdict"), file=out)
    for con, clabel, gh, ph, ga, pa, v in between_group_levels(arm, model):
        print("%-28s %-20s %-20s %s"
              % (f"{clabel} ({con})", f"{gh:+.2f} ({star(ph) or 'n.s.'})",
                 f"{ga:+.2f} ({star(pa) or 'n.s.'})", v), file=out)

    # ---- TABLE C: WITHIN-group STRUCTURE (per-group beta + sign+existence verdict) ----
    print(f"\nTABLE C (sec 4.4 within-group STRUCTURE): per-group standardized beta, human / LLM "
          f"({MODEL_DISPLAY.get(model, model)} model); LLM = median of {n_runs} runs. "
          f"VERDICT = sign+existence (magnitude NOT read).", file=out)
    print("significance: *** p<.001  ** p<.01  * p<.05  (blank = n.s.); MG (n=148) is power-limited; "
          "per-path run range is in structural_betas_by_group.csv.", file=out)
    print(" #  %-22s %-19s %-13s %-19s %-13s"
          % ("path", "MG  H / LLM", "MG verdict", "NMG  H / LLM", "NMG verdict"), file=out)
    for pnum, label, mg, nmg in within_group_structure(arm, model):
        hMb, hMp, aMb, aMp, vMG = mg
        hNb, hNp, aNb, aNp, vNMG = nmg
        print(" %2d %-22s %-19s %-13s %-19s %-13s"
              % (pnum, label,
                 f"{_fmt_beta(hMb, hMp)} / {_fmt_beta(aMb, aMp)}", vMG,
                 f"{_fmt_beta(hNb, hNp)} / {_fmt_beta(aNb, aNp)}", vNMG), file=out)

    print("\nverdict key: match = both sig, same sign; reversal = opposite sign; "
          "manufacture = human ~0/n.s. but LLM sig; erasure = human sig but LLM n.s.; "
          "direction-ok = same sign, LLM sig, human same-sign n.s.; — = neither side significant.",
          file=out)
    print("NOTE: between-group beta (MG vs NMG) is NOT tested -- measurement non-invariance (sec 4.1) "
          "makes a cross-group beta magnitude uninterpretable and MG is underpowered; the structural "
          "equity read is the within-group sign+existence above + a sign-level cross-group note in prose.",
          file=out)
    return out.getvalue()


def main(arm="nothink", model="figure3"):
    text = render(arm, model)
    out = ROOT / registry.out_root(arm) / model / "paper_tables" / "T4.4_equity.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"saved -> {out.relative_to(ROOT).as_posix()}")
    return out


__all__ = ["main", "render", "star", "between_group_levels", "within_group_structure", "_wg_verdict"]
