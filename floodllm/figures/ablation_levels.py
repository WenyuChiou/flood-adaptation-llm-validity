"""Fig 11 (Discussion Sec 5.1): cue-ablation pooled distributions, gemma4:12b.

Three prompt scenarios (rows, top -> bottom): Shared context / Profile without FE / Profile with
FE -- each drawn as a Human (grey anchor, left half) vs that-scenario (colour, right half)

Labels name what the prompt still CARRIES, not what was removed. "Shared context" strips the
household's whole background-attribute block (age / income / tenure / ... and the flood-experience
line), so every household receives the identical basin-resident context; the persona ROLE ("You
are a typical PRB resident") is retained -- it is NOT "no persona". "Profile without FE" keeps the
household profile and drops only the flood cues. "Profile with FE" is the intact protocol.
Note the nesting: Shared context removes the FE cues as well (it removes everything).

CAPTION MUST STATE: "FE" here is a row-local shorthand for the household's BOTH flood cues --
the flood-zone (SFHA) designation sentence AND the flood-experience clause -- which the no_flood
ablation strips together (personas.py: _sentence_sfha + fe_clause). It is broader than the
single-item FE node of the SEM path diagrams (config.FE_COL, Q14). Without that sentence a reader
who learned "FE" from Fig 3 would wrongly assume the SFHA line survives in "Profile without FE".
half-violin across the five constructs + FI, pooled over all 937 households. Deliberately
reuses the Fig 7 grammar (floodllm.figures.cross_model_3way.hv / _star): same half-violin,
same mean +/- 1 SD whisker, same Welch-t AI-vs-human stars, so the Discussion figure reads
as the same instrument as the Section 4 results.

The point it makes: the Profile-with-FE row (bottom, the intact main-model protocol, = the gemma
row of Fig 7) keeps threat perception roughly calibrated and holds the widest AI spread;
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

from floodllm.datasets import build_survey_dataset
from floodllm.analysis.stats_providers import CONS, FI, ARMS, compute_levels_spread
from floodllm.figures import style as F
from floodllm.figures.cross_model_3way import hv, _star, CH  # shared Fig 7 grammar (keep in sync)
from floodllm.paths import ROOT

warnings.filterwarnings("ignore")
F.apply_style()

OUT = ROOT / "outputs" / "ablations" / "figures"
PAPER = ROOT / "paper" / "main" / "figures"

# all three rows are the same model (gemma4:12b), cues stripped. The model name is kept OFF the
# figure (author preference) -- it lives in the docstring + caption instead.
# top -> bottom: most-stripped first, the intact protocol last as the reference row
#
# THE REFERENCE ROW IS NOT FIG 7'S ARM, and stopped being it on 2026-08-20. All three rows here are
# the 24-item "nothink" family, so the contrast this figure makes -- what changes when a cue is
# removed -- holds every other thing fixed, which is the whole point of an ablation. Fig 7 moved to
# gemma_full37, which asks all 37 items as fielded; re-eliciting the two stripped arms on that
# instrument would cost ~5 days of GPU time and would not sharpen the within-family contrast at all.
# So the two figures deliberately report different arms, and the caption has to say so rather than
# let a reader carry a distribution across from Fig 7 and find it moved.
ARMS_ORDER = ["gemma_noperp_nothink", "gemma_noflood_nothink", "nothink"]
ARM_COL = {
    "gemma_noperp_nothink":  ("#a1d99b", "#2b8a3e"),   # Shared context      (green)
    "gemma_noflood_nothink": ("#fdae6b", "#b8560f"),   # Profile without FE  (amber)
    "nothink":               ("#9ecae1", "#1f6fb4"),   # Profile with FE     (this family's reference)
}
ARM_LABEL = {   # Labels name what the prompt still CARRIES, not what was removed. Stripping every
                # household attribute leaves only the basin-resident context that EVERY household
                # shares -> "Shared context". The other two keep the household profile and differ
                # only in the flood-experience (FE) block. (The internal arm key "no_persona" is a
                # legacy id -- the persona role is retained in all three rows.)
    "gemma_noperp_nothink":  "Shared context",
    "gemma_noflood_nothink": "Profile without FE",
    "nothink":               "Profile with FE",
}

# per-figure type sizes (this is a tall 3-row figure; own tier, not shared -- see cross_model_3way)
FS = dict(tick=14, label=15, title=16, legend=13, annot=12)
FI_GAP = 0.18


def fig_ablation_levels():
    hum = build_survey_dataset(grouping="mgnmg")
    h_INS = np.asarray(hum["INS"], float)
    panels = list(CONS) + [FI]

    fig, axes = plt.subplots(3, 1, figsize=(11, 12.2), sharex=True, sharey=True)
    for k, (ax, arm) in enumerate(zip(axes, ARMS_ORDER)):
        face, edge = ARM_COL[arm]
        g = compute_levels_spread(arm)
        gd = {r.construct: (np.asarray(r.human_values, float), np.asarray(r.ai_values, float))
              for r in g.itertuples()}
        ai_csv = pd.read_csv(ARMS[arm]["singlerun_csv"])
        ai_INS = np.asarray(ai_csv["action_insurance"], float)

        xpos = []
        for i, c in enumerate(panels):
            x = i + (FI_GAP if c == FI else 0.0); xpos.append(x)
            h, a = (h_INS, ai_INS) if c == FI else gd[c]
            hv(ax, h, x, "L", CH[0], CH[1], 0.85, 0.17)
            hv(ax, a, x, "R", face, edge, 0.6, 0.18, dashed=True)
            sig = _star(a, h)   # scenario vs human (Welch's t), pooled
            if sig:
                ax.text(x + 0.20, 5.28, sig, color=edge, fontsize=FS["annot"], ha="center", fontweight="bold")

        ax.axvline((xpos[-2] + xpos[-1]) / 2, color="#bbb", ls=":", lw=1)
        ax.set_ylim(0.8, 5.5)
        ax.set_ylabel("Score per household (1–5)", fontsize=FS["label"])
        ax.tick_params(axis="y", labelsize=FS["tick"])
        ax.set_title(f"({chr(97 + k)}) {ARM_LABEL[arm]}", fontsize=FS["title"],
                     fontweight="bold", loc="left")   # black (not scenario colour) per author preference
        ax.spines[["top", "right"]].set_visible(False)

    axes[-1].set_xticks(xpos)
    axes[-1].set_xticklabels(list(CONS) + ["FI"], fontsize=FS["tick"])

    LEG = [Patch(fc=CH[0], ec=CH[1], label="Human (reference)")]
    LEG += [Patch(fc=ARM_COL[a][0], ec=ARM_COL[a][1], ls="--", label=ARM_LABEL[a]) for a in ARMS_ORDER]
    fig.legend(handles=LEG, loc="upper center", ncol=4, frameon=False,
               fontsize=FS["legend"], bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=[0, 0, 1, 0.97])

    OUT.mkdir(parents=True, exist_ok=True); PAPER.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig_ablation_levels.png", dpi=200, bbox_inches="tight")
    shutil.copy(OUT / "fig_ablation_levels.png", PAPER / "fig_ablation_levels.png")
    plt.close(fig)
    print(f"WROTE {PAPER / 'fig_ablation_levels.png'} (Fig 11, Discussion 5.1)")


def main():
    fig_ablation_levels()


if __name__ == "__main__":
    main()
