"""Fig 12 (Discussion Sec 5.1): profile-information scenario distributions, Gemma 4:12B.

Three prompt scenarios (rows, top -> bottom): Shared Context / Profile without Flood Info /
Full Profile. Each row compares the Human reference (grey, left half) with the corresponding
Gemma scenario (colour, right half).

Labels name what the prompt still CARRIES, not what was removed. "Shared context" strips the
household's whole background-attribute block (age / income / tenure / ... and the flood-information
line), so every household receives the identical basin-resident context; the persona ROLE ("You
are a typical PRB resident") is retained -- it is NOT "no persona". "Profile without FE" keeps the
household profile and drops only the household-specific flood information. "Full Profile" is the
intact protocol. Note the nesting: Shared Context removes the flood information as well because it
removes all household-specific attributes.

CAPTION MUST STATE: household-specific flood information includes BOTH the flood-zone (SFHA)
designation sentence and the flood-history clause, which the no_flood ablation strips together
(personas.py: _sentence_sfha + fe_clause). This information is broader than the single-item FE node
of the SEM path diagrams (config.FE_COL, Q14).
half-violin across the five constructs + FI, pooled over all 937 households. Deliberately
reuses the Fig 7 grammar (floodllm.figures.cross_model_3way.hv / _star): same half-violin,
same mean +/- 1 SD whisker, same Welch-t AI-vs-human stars, so the Discussion figure reads
as the same instrument as the Section 4 results.

The point it makes: the Profile-with-FE row (bottom, the intact main-model protocol; it is the same
arm Fig 7 draws once FAMILY is "fielded") keeps threat perception roughly calibrated and holds the
widest AI spread;
stripping EITHER the household attributes OR the FE cues drives threat perception to the ceiling and
collapses the between-household spread further -- i.e. the compression is not a missing-cue
artefact that a richer prompt removes, it is protocol-level. The intact row sits last as the
reference the two ablations are read against.

Run 1 is used (not median-of-10): across the 10 no-flood runs the pooled construct means move
<= 0.02 on the 1-5 scale (~20-50x smaller than the between-household SD the whisker shows), so
run choice is invisible at this scale. (Structural/path-coefficient ablations WOULD need
median-of-10; this is a levels figure.)

Run:  PYTHONPATH=. python -m floodllm.figures.ablation_levels
"""
import shutil
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.stats import ttest_ind

from floodllm import config
from floodllm.datasets import build_survey_dataset, load_llm_dataset
from floodllm.analysis.stats_providers import CONS, FI, ARMS, compute_levels_spread
from floodllm.analysis.multiplicity import holm_adjust, significance_label
from floodllm.figures import style as F
from floodllm.figures.cross_model_3way import hv, CH, _fi_col  # shared Fig 7 grammar (keep in sync)
from floodllm.paths import ROOT

warnings.filterwarnings("ignore")
F.apply_style()

OUT = ROOT / "outputs" / "ablations" / "figures"
PAPER = ROOT / "paper" / "main" / "figures"

# All three rows are the same model (gemma4:12b) with cues stripped. The model name is kept OFF the
# figure (author preference) -- it lives in the docstring + caption instead.
# top -> bottom: most-stripped first, the intact protocol last as the reference row.
#
# WHICH FAMILY. "24item" is the arms elicited in June/July on the 24 items the HUMAN CFA left
# standing. That is the instrument the paper's own Methods now rejects -- handing the model the
# human's surviving items is the circularity the per-source design removes -- so the Discussion
# would rest on a design Sec 4 argues against. "fielded" is the re-cut: the same three prompts asked
# over all 37 fielded items, so the reference row IS the arm Fig 7 draws and a reader can carry a
# distribution across.
#
# The author authorized the two re-cut arms on 2026-09-12 (~13 h, one run each), so the paper
# figure now uses the survey-faithful family. It remains a constant rather than an existence check:
# a figure that quietly draws
# whichever data happens to be on disk is how the manuscript ended up shipping two "gemma" figures
# built from different arms.
FAMILY = "fielded"

FAMILIES = {
    "24item": ["gemma_noperp_nothink", "gemma_noflood_nothink", "nothink"],
    "fielded": ["gemma_context_only", "gemma_partial_profile", "gemma_survey"],
}
ARMS_ORDER = FAMILIES[FAMILY]

# Keyed by ROW, not by arm name, so switching family does not need two parallel dicts to agree.
# Labels name what the prompt still CARRIES, not what was removed. Stripping every household
# attribute leaves only the basin-resident context that EVERY household shares -> "Shared context";
# the persona ROLE is retained, so the internal arm key "no_persona" is a legacy id. The other two
# keep the household profile and differ only in the flood cues.
ROW_COL = [("#a1d99b", "#2b8a3e"),    # Shared Context             (green)
           ("#fdae6b", "#b8560f"),    # Profile without Flood Info (amber)
           ("#9ecae1", "#1f6fb4")]    # Full Profile               (blue = intact protocol)
ROW_LABEL = ["Shared Context", "Profile without Flood Info", "Full Profile"]


def _fixed_items():
    """The ONE item set all three rows are scored on (author decision 2026-08-20: option A).

    An ablation compares PANELS. Purifying each row on its own responses -- which is what
    stats_providers._arm_item_set does by default for a full-instrument arm, and therefore what
    this figure would silently get if it passed nothing -- gives each panel a different item set,
    so a difference between panels is a cue effect confounded with an item-set effect. Fixing the
    set leaves the cue as the only thing that varies.

    The set is the intact arm's: the measurement model this model produces under the full protocol.
    Not the human's retained set -- that is the circularity the per-source design exists to remove,
    and it is only what the 24-item family is scored on because those arms were never asked
    anything else.

    Whether each row could sustain its OWN measurement model is a separate question and a reportable
    result; see report_own_cfa()."""
    if FAMILY == "24item":
        return config.CONSTRUCT_ITEMS              # the published human set these arms were asked
    from floodllm.analysis.retention import retained_items

    return retained_items("gemma_survey")


def _require_elicited():
    """Refuse to draw before the arms exist, naming what is missing.

    Without this the figure would fail deep inside pandas on a missing CSV, or -- worse, if a
    partial checkpoint were present -- draw a panel from a fraction of the sample and look fine."""
    missing = [a for a in ARMS_ORDER if not (ROOT / ARMS[a]["checkpoint"]).exists()]
    if missing:
        raise FileNotFoundError(
            f"FAMILY={FAMILY!r} needs arms that have not been elicited: {', '.join(missing)}.\n"
            f"    Run them (sequentially, never concurrently), then rebuild:\n"
            + "\n".join(f"      python -m floodllm elicit --arm {a} --model gemma4:12b "
                        f"--runs 1 --resume" for a in missing))

# per-figure type sizes (this is a tall 3-row figure; own tier, not shared -- see cross_model_3way)
FS = dict(tick=14, label=15, title=16, legend=13, annot=12)
FI_GAP = 0.18


def fig_ablation_levels():
    _require_elicited()
    items = _fixed_items()
    hum = build_survey_dataset(grouping="mgnmg")
    h_INS = np.asarray(hum["INS"], float)
    panels = list(CONS) + [FI]
    summary_rows = []
    fe_rows = []

    prepared = []
    comparison_p = []
    fe_p = []
    for k, arm in enumerate(ARMS_ORDER):
        g = compute_levels_spread(arm, ai_items=items)
        gd = {
            r.construct: (np.asarray(r.human_values, float), np.asarray(r.ai_values, float))
            for r in g.itertuples()
        }
        ai_csv = load_llm_dataset(ARMS[arm]["singlerun_csv"])
        ai_INS = _fi_col(ai_csv)
        variables = []
        for c in panels:
            h, a = (h_INS, ai_INS) if c == FI else gd[c]
            p_raw = float(ttest_ind(a, h, equal_var=False, nan_policy="omit").pvalue)
            series = (
                pd.Series(ai_INS, index=ai_csv.index)
                if c == FI
                else ai_csv[items[c]].apply(pd.to_numeric, errors="coerce").mean(axis=1)
            )
            fe = pd.to_numeric(ai_csv["FE"], errors="coerce")
            never = series[fe == 0].dropna().to_numpy(float)
            flooded = series[fe == 1].dropna().to_numpy(float)
            p_fe_raw = float(
                ttest_ind(flooded, never, equal_var=False, nan_policy="omit").pvalue
            )
            variables.append((c, h, a, never, flooded, p_raw, p_fe_raw))
            comparison_p.append(p_raw)
            fe_p.append(p_fe_raw)
        prepared.append((k, arm, ai_csv, variables))

    comparison_adjusted = iter(holm_adjust(comparison_p))
    fe_adjusted = iter(holm_adjust(fe_p))

    fig, axes = plt.subplots(3, 1, figsize=(11, 12.2), sharex=True, sharey=True)
    for ax, (k, arm, ai_csv, variables) in zip(axes, prepared):
        face, edge = ROW_COL[k]

        xpos = []
        for i, (c, h, a, never, flooded, p_raw, p_fe_raw) in enumerate(variables):
            x = i + (FI_GAP if c == FI else 0.0); xpos.append(x)
            output_label = "FI" if c == FI else c
            hv(ax, h, x, "L", CH[0], CH[1], 0.85, 0.17)
            hv(ax, a, x, "R", face, edge, 0.6, 0.18, dashed=True)
            p_adjusted = float(next(comparison_adjusted))
            sig = significance_label(p_adjusted)
            if sig:
                ax.text(x + 0.20, 5.28, sig, color=edge, fontsize=FS["annot"], ha="center", fontweight="bold")
            summary_rows.append({
                "scenario": ROW_LABEL[k], "arm": arm, "variable": output_label,
                "human_n": int(np.isfinite(h).sum()), "generated_n": int(np.isfinite(a).sum()),
                "human_mean": float(np.nanmean(h)), "human_sd": float(np.nanstd(h, ddof=1)),
                "generated_mean": float(np.nanmean(a)), "generated_sd": float(np.nanstd(a, ddof=1)),
                "generated_minus_human": float(np.nanmean(a) - np.nanmean(h)),
                "welch_p_raw": p_raw, "p_adjusted": p_adjusted, "significance": sig,
            })

            # FE stays in the analysis frame even when its prompt cues are removed.  This
            # descriptive contrast therefore shows whether households with different observed FE
            # values still receive different generated scores under each cue condition.  It is not
            # a pathway-equality test and is kept outside the main figure for that reason.
            p_fe_adjusted = float(next(fe_adjusted))
            fe_rows.append({
                "scenario": ROW_LABEL[k], "arm": arm, "variable": output_label,
                "never_flooded_n": len(never), "flooded_n": len(flooded),
                "never_flooded_mean": float(np.mean(never)),
                "flooded_mean": float(np.mean(flooded)),
                "flooded_minus_never": float(np.mean(flooded) - np.mean(never)),
                "welch_p_raw": p_fe_raw,
                "p_adjusted": p_fe_adjusted,
                "significance": significance_label(p_fe_adjusted),
            })

        ax.axvline((xpos[-2] + xpos[-1]) / 2, color="#bbb", ls=":", lw=1)
        ax.set_ylim(0.8, 5.5)
        ax.set_ylabel("Score per household (1–5)", fontsize=FS["label"])
        ax.tick_params(axis="y", labelsize=FS["tick"])
        ax.set_title(f"({chr(97 + k)}) {ROW_LABEL[k]}", fontsize=FS["title"],
                     fontweight="bold", loc="left")   # black (not scenario colour) per author preference
        ax.spines[["top", "right"]].set_visible(False)

    axes[-1].set_xticks(xpos)
    axes[-1].set_xticklabels(list(CONS) + ["FI"], fontsize=FS["tick"])

    LEG = [Patch(fc=CH[0], ec=CH[1], label="Human (reference)")]
    LEG += [Patch(fc=ROW_COL[k][0], ec=ROW_COL[k][1], ls="--", label=ROW_LABEL[k])
            for k in range(len(ARMS_ORDER))]
    fig.legend(handles=LEG, loc="upper center", ncol=4, frameon=False,
               fontsize=FS["legend"], bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=[0, 0, 1, 0.97])

    OUT.mkdir(parents=True, exist_ok=True); PAPER.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary_rows).to_csv(OUT / "fig_ablation_levels_data.csv", index=False)
    pd.DataFrame(fe_rows).to_csv(OUT / "fig_ablation_fe_contrasts.csv", index=False)
    fig.savefig(OUT / "fig_ablation_levels.png", dpi=200, bbox_inches="tight")
    shutil.copy(OUT / "fig_ablation_levels.png", PAPER / "fig_ablation_levels.png")
    plt.close(fig)
    print(f"WROTE {PAPER / 'fig_ablation_levels.png'} plus numeric companion CSVs "
          f"(Fig 11, Discussion 5.1); "
          f"family={FAMILY}, arms={', '.join(ARMS_ORDER)}, "
          f"scored on {'the published human set' if FAMILY == '24item' else str(sum(len(v) for v in items.values())) + ' items retained by gemma_survey'}")


def report_own_cfa(min_loading=None):
    """Can each row sustain its OWN measurement model? Prints one line per row.

    The figure deliberately scores all three rows on one fixed item set (see _fixed_items), which
    answers "what does removing the cue do to the answers" and says nothing about whether the
    answers still support a factor structure. That second question has its own answer, and on the
    24-item family it is a striking one: the Shared-context arm fails outright -- 6 of its 24 items
    took a single value across all 937 households, and its CFA dies on "Eigenvalues did not
    converge". Strip the household attributes and the generated responses carry too little variance
    to estimate a measurement model at all.

    Reported rather than drawn: a row that cannot be purified has no item set to plot, so this
    belongs in the Sec 5.1 prose, not in the panel."""
    from floodllm.analysis.purify import purify, LOADING_MIN
    from floodllm import config

    _require_elicited()
    asked = (config.CONSTRUCT_ITEMS if FAMILY == "24item" else config.CONSTRUCT_ITEMS_FULL)
    n_asked = sum(len(v) for v in asked.values())
    print(f"own-CFA check, family={FAMILY}, {n_asked} items asked, "
          f"loading floor {min_loading or LOADING_MIN}")
    rows = []
    for k, arm in enumerate(ARMS_ORDER):
        df = load_llm_dataset(ARMS[arm]["singlerun_csv"])
        flat = [i for v in asked.values() for i in v]
        const = sum(1 for i in flat if i in df.columns and df[i].nunique(dropna=True) <= 1)
        try:
            r = purify(df, asked, **({"loading_min": min_loading} if min_loading else {}))
            kept = sum(len(v) for v in r.retained.values())
            verdict = f"converges, keeps {kept}/{n_asked}"
            converged, error = True, ""
        except Exception as e:
            verdict = f"DOES NOT CONVERGE ({type(e).__name__})"
            converged, kept, error = False, None, f"{type(e).__name__}: {e}"
        print(f"  {ROW_LABEL[k]:22} {verdict};  {const}/{n_asked} items took a single value")
        rows.append({
            "scenario": ROW_LABEL[k], "arm": arm, "items_asked": n_asked,
            "converged": converged, "items_retained": kept,
            "constant_items": const, "loading_threshold": min_loading or LOADING_MIN,
            "error": error,
        })
    out = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "fig_ablation_own_cfa.csv", index=False)
    return out


def main():
    fig_ablation_levels()


if __name__ == "__main__":
    main()
