"""SQ1 companion: the one thing the manuscript's group figure cannot show.

Fig 5 and Fig 6 already carry SQ1. They are path diagrams with each construct's mean and SD in the
node and the standardized coefficient on the arrow, and they are better than a coefficient plot
because they show the model structure at the same time. Every number in them was checked against
the current analysis on 2026-08-25 and matches exactly, so they do not need rebuilding.

What Fig 6 cannot show is whether the two groups DIFFER. It sets two diagrams side by side, and a
reader comparing 2.920 against 2.845 across two panels has no way to tell a real gap from a
coincidence. That judgement is the one SQ3 depends on: the claim that the generated households
manufacture a disadvantage only means something against a surveyed reference in which the groups do
not differ on threat, coping or trust.

So this module draws that comparison and nothing else. Means with confidence intervals, and the
verdict printed for every construct including the non-differences -- "these two intervals overlap"
is evidence in a way that "these two numbers are close" is not.

  Surveyed groups DIFFER on   social capital (-0.35) and place attachment (-0.28)
  Surveyed groups DO NOT on   threat, coping, stakeholder trust, insurance willingness

The second line is the null. Everything SQ3 says is read against it.

Run:  PYTHONPATH=. python -m floodllm.figures.human_reference
Writes to outputs/human_vs_gemma/figures/.
"""
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import ttest_ind

from floodllm import config
from floodllm.analysis.stats_providers import CONS, FI
from floodllm.analysis.multiplicity import holm_adjust, significance_label
from floodllm.datasets import build_survey_dataset
from floodllm.figures import style as F
from floodllm.paths import ROOT

warnings.filterwarnings("ignore")
F.apply_style()

OUT = ROOT / "outputs" / "human_vs_gemma" / "figures"
ARM = "gemma_full37"   # only to reach the provider; every value drawn here is the HUMAN column
ITEMS = config.CONSTRUCT_ITEMS
FS = dict(tick=13, label=14, title=15, legend=12, annot=11)

MG_C, NMG_C = ("#7b5aa6", "#4a2d73"), ("#8a8a8a", "#3d3d3d")
CONSTRUCT_FULL = {"SC": "Social capital", "PA": "Place attachment", "TP": "Threat perception",
                  "CP": "Coping perception", "SP": "Stakeholder perception",
                  FI: "Flood insurance willingness"}


def _save(fig, stem):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{stem}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {stem}.png")
    return OUT / f"{stem}.png"


def _se_from(est, p):
    """Standard error implied by an estimate and its two-sided p.

    semopy reports the coefficient and the p, not the interval. The repo already inverts one from
    the other (analysis.fidelity.se_from); doing the same here keeps the bar on this figure and any
    interval quoted elsewhere on the same footing. p = 0 (below printing precision) gives no usable
    z, so the bar is omitted rather than drawn at an invented width."""
    from scipy.stats import norm

    if not np.isfinite(est) or not np.isfinite(p) or p <= 0 or p >= 1:
        return np.nan
    z = norm.isf(p / 2)
    return abs(est) / z if z > 0 else np.nan


# --------------------------------------------------------------------- H2: MG vs NMG levels
def _composite(df, con):
    if con == FI:
        return pd.to_numeric(df["INS"], errors="coerce")
    return pd.Series(np.nanmean(df[list(ITEMS[con])].values, axis=1), index=df.index)


def fig_human_groups():
    d = build_survey_dataset(grouping="mgnmg")
    panels = list(CONS) + [FI]
    rows = []
    for con in panels:
        v = _composite(d, con)
        mg = v[np.asarray(d.group == "MG")].dropna()
        nm = v[np.asarray(d.group == "NMG")].dropna()
        p = ttest_ind(mg, nm, equal_var=False)[1]
        rows.append((con, mg.mean(), 1.96 * mg.std(ddof=1) / np.sqrt(len(mg)),
                     nm.mean(), 1.96 * nm.std(ddof=1) / np.sqrt(len(nm)), p, len(mg), len(nm)))
    adjusted = holm_adjust([row[5] for row in rows])

    fig, ax = plt.subplots(figsize=(180 * F.MM, 118 * F.MM))
    for i, ((con, m1, e1, m2, e2, p, n1, n2), p_adjusted) in enumerate(zip(rows, adjusted)):
        y = i
        ax.hlines(y - 0.16, m1 - e1, m1 + e1, color=MG_C[1], lw=1.7)
        ax.plot(m1, y - 0.16, "o", ms=9, mfc=MG_C[0], mec=MG_C[1], mew=1.6, zorder=3)
        ax.hlines(y + 0.16, m2 - e2, m2 + e2, color=NMG_C[1], lw=1.7)
        ax.plot(m2, y + 0.16, "s", ms=8.5, mfc=NMG_C[0], mec=NMG_C[1], mew=1.6, zorder=3)
        mark = significance_label(p_adjusted)
        # The non-differences are the load-bearing half of this figure, so "n.s." is printed in the
        # same weight as a star rather than left blank. A blank reads as "not tested".
        ax.text(4.26, y, mark, fontsize=FS["annot"], va="center", ha="center",
                fontweight="bold", color="#222" if mark == "*" else "#777")
    ax.axvspan(4.12, 4.40, color="#f2f2f2", zorder=0)

    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([CONSTRUCT_FULL[r[0]] for r in rows], fontsize=FS["tick"])
    ax.invert_yaxis()
    ax.set_xlim(2.25, 4.40); ax.set_xticks([2.5, 3.0, 3.5, 4.0])
    ax.set_xlabel("Construct score (1–5), mean and 95% CI", fontsize=FS["label"])
    ax.tick_params(axis="x", labelsize=FS["tick"])
    ax.spines[["top", "right", "left"]].set_visible(False)
    mg = plt.Line2D([], [], marker="o", ls="none", ms=9, mfc=MG_C[0], mec=MG_C[1], mew=1.6,
                    label=f"Marginalized (n = {rows[0][6]})")
    nmg = plt.Line2D([], [], marker="s", ls="none", ms=8.5, mfc=NMG_C[0], mec=NMG_C[1], mew=1.6,
                     label=f"Non-marginalized (n = {rows[0][7]})")
    # Legend BELOW the axes. Inside, it sat on the bottom row and covered that row's verdict --
    # and the covered one was an "n.s.", which is the half of this figure that has to be readable.
    fig.legend(handles=[mg, nmg], loc="lower center", bbox_to_anchor=(0.5, -0.03), ncol=2,
               frameon=False, fontsize=FS["legend"])
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    return _save(fig, "H2_human_groups")


def summary():
    d = build_survey_dataset(grouping="mgnmg")
    rows = []
    for con in list(CONS) + [FI]:
        v = _composite(d, con)
        mg = v[np.asarray(d.group == "MG")].dropna(); nm = v[np.asarray(d.group == "NMG")].dropna()
        p = float(ttest_ind(mg, nm, equal_var=False)[1])
        rows.append((con, mg.mean() - nm.mean(), p))
    adjusted = holm_adjust([row[2] for row in rows])
    diff, same = [], []
    for (con, delta, p), p_adjusted in zip(rows, adjusted):
        target = diff if p_adjusted < .05 else same
        target.append(f"{con} ({delta:+.2f}, raw p={p:.3f}, adjusted p={p_adjusted:.3f})")
    print(f"  surveyed groups DIFFER on : {', '.join(diff)}")
    print(f"  surveyed groups DO NOT on : {', '.join(same)}")
    print("  the second line is the null every SQ3 manufacture claim is read against")


def main():
    fig_human_groups()
    summary()


if __name__ == "__main__":
    main()
