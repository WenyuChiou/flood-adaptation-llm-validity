"""MG--NMG decision-variable and FI distributions for paper and seminar use.

The paper candidate shows the human survey, Gemma 4:12B, and the earlier
Claude Sonnet 4.6 24-item arm.  The seminar candidate shows the human survey
and Gemma only.  Both panels test MG against NMG within each response source;
they therefore display the group comparison directly instead of asking the
reader to infer it from separate human-versus-LLM panels.

Run with ``PYTHONHASHSEED=0 python -m floodllm.figures.group_difference``.
The builder writes previews only.  It does not replace a numbered manuscript
figure or a slide-deck asset.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.stats import ttest_ind

from floodllm import config
from floodllm.analysis.retention import retained_items
from floodllm.analysis.multiplicity import holm_adjust, significance_label
from floodllm.analysis.stats_providers import ARMS, FI, compute_equity
from floodllm.datasets import build_survey_dataset
from floodllm.figures import style as paper_style
from floodllm.paths import ROOT


OUT = ROOT / "outputs" / "group_difference_candidates"
MEASUREMENT_CONSTRUCTS = ["SC", "PA", "TP", "CP", "SP"]
SCORES = [*MEASUREMENT_CONSTRUCTS, "FI"]
LEGACY_SONNET_NAME = "Claude Sonnet 4.6\n(legacy 24-item arm)"

# Same group grammar as the introduction and the seminar draft.
MG_FACE, MG_EDGE = "#F5B67A", "#D95F02"
NMG_FACE, NMG_EDGE = "#A7CBE5", "#1F6FAE"

SOURCES = {
    "Human survey": None,
    "Gemma 4:12B": "gemma_full37",
    LEGACY_SONNET_NAME: "sonnet46_nothink",
}

FS_PAPER = dict(tick=16, label=18, title=20, legend=16, annot=15, panel=18)
FS_TALK = dict(tick=24, label=28, title=30, legend=25, annot=24, panel=28)


def _half_violin(ax, values, x, side, face, edge, *, width=0.82):
    data = np.asarray(values, dtype=float)
    data = data[np.isfinite(data)]
    if len(data) < 2:
        raise ValueError(f"Only {len(data)} finite observations at x={x}")
    violin = ax.violinplot([data], positions=[x], showextrema=False, widths=width)
    sign = -1 if side == "left" else 1
    for body in violin["bodies"]:
        vertices = body.get_paths()[0].vertices
        vertices[:, 0] = (
            np.minimum(vertices[:, 0], x)
            if side == "left"
            else np.maximum(vertices[:, 0], x)
        )
        body.set_facecolor(face)
        body.set_edgecolor(edge)
        body.set_alpha(0.72)
        body.set_linewidth(1.1)

    mean = float(np.mean(data))
    sd = float(np.std(data, ddof=1))
    ax.hlines(mean, x, x + sign * 0.34, color=edge, lw=2.0, zorder=5)
    ax.vlines(x + sign * 0.18, mean - sd, mean + sd, color=edge, lw=1.2, zorder=5)


def _filter_analysis_households(frame):
    group, profile_id = config.EXCLUDED_LLM_HOUSEHOLD
    ids = pd.to_numeric(frame["profile_id"], errors="coerce")
    out = frame[~((frame["group"] == group) & (ids == profile_id))].copy()
    counts = out["group"].value_counts().to_dict()
    if counts.get("MG") != 148 or counts.get("NMG") != 788:
        raise RuntimeError(f"Unexpected generated sample after exclusion: {counts}")
    return out


def _source_values():
    """Return source -> (score, group) -> household-level values.

    FI is included here as the observed outcome for the group-level score
    comparison.  It remains outside the five-construct CFA measurement model.
    """
    equity = compute_equity("gemma_full37", "fe")
    spread = equity[equity["section"] == "spread"]
    human = {
        (row.construct, row.group): np.asarray(row.human_values, dtype=float)
        for row in spread.itertuples(index=False)
    }
    human_frame = build_survey_dataset(grouping="mgnmg")
    for group in ("MG", "NMG"):
        human[("FI", group)] = (
            pd.to_numeric(
                human_frame.loc[human_frame["group"] == group, FI], errors="coerce"
            )
            .dropna()
            .to_numpy(dtype=float)
        )
    if (len(human[("SC", "MG")]), len(human[("SC", "NMG")])) != (148, 788):
        raise RuntimeError("Human analysis frame is not 148 MG + 788 NMG")

    values = {"Human survey": human}
    for display, arm in SOURCES.items():
        if arm is None:
            continue
        frame = _filter_analysis_households(pd.read_csv(ARMS[arm]["singlerun_csv"]))
        # Full-instrument arms are scored on the items retained by their own
        # CFA.  Earlier committed arms were elicited only on the published
        # human-retained instrument, so that observed 24-item set is the only
        # defensible denominator for their construct scores.
        items = (
            retained_items(arm)
            if ARMS[arm].get("full_instrument")
            else {
                construct: config.CONSTRUCT_ITEMS[construct]
                for construct in MEASUREMENT_CONSTRUCTS
            }
        )
        source = {}
        for construct in SCORES:
            for group in ("MG", "NMG"):
                sub = frame[frame["group"] == group]
                if construct == "FI":
                    score_series = pd.Series(np.nan, index=sub.index, dtype=float)
                    for column in config.INSURANCE_LLM_COLS:
                        if column in sub.columns:
                            score_series = score_series.fillna(
                                pd.to_numeric(sub[column], errors="coerce")
                            )
                    score = score_series.dropna().to_numpy(dtype=float)
                else:
                    score = (
                        sub[items[construct]]
                        .apply(pd.to_numeric, errors="coerce")
                        .mean(axis=1)
                        .dropna()
                        .to_numpy(dtype=float)
                    )
                expected = 148 if group == "MG" else 788
                if len(score) != expected:
                    raise RuntimeError(
                        f"{display} {construct} {group}: expected {expected}, got {len(score)}"
                    )
                source[(construct, group)] = score
        values[display] = source
    return values


def _draw(values, source_names, *, include_ns, fs, figsize, stem, dpi):
    fig, axes = plt.subplots(1, len(source_names), figsize=figsize, sharey=True)
    axes = np.atleast_1d(axes)
    rows = []
    raw_tests = []
    # Both paper and seminar cuts belong to the same three-source, six-score
    # comparison family; hiding Sonnet in the seminar must not change p-values.
    for source_name in ("Human survey", "Gemma 4:12B", LEGACY_SONNET_NAME):
        source = values[source_name]
        for construct in SCORES:
            test = ttest_ind(
                source[(construct, "MG")],
                source[(construct, "NMG")],
                equal_var=False,
                nan_policy="omit",
            )
            raw_tests.append((source_name, construct, float(test.pvalue)))
    adjusted = holm_adjust([test[2] for test in raw_tests])
    adjusted_by_key = {
        (source_name, construct): float(p_adjusted)
        for (source_name, construct, _), p_adjusted in zip(raw_tests, adjusted)
    }

    for panel_index, (ax, source_name) in enumerate(zip(axes, source_names)):
        source = values[source_name]
        for x, construct in enumerate(SCORES):
            mg = source[(construct, "MG")]
            nmg = source[(construct, "NMG")]
            _half_violin(ax, mg, x, "left", MG_FACE, MG_EDGE)
            _half_violin(ax, nmg, x, "right", NMG_FACE, NMG_EDGE)
            test = ttest_ind(mg, nmg, equal_var=False, nan_policy="omit")
            p_value = float(test.pvalue)
            p_adjusted = adjusted_by_key[(source_name, construct)]
            label = significance_label(p_adjusted, include_ns=include_ns)
            color = "#222222" if label == "*" else "#777777"
            if label:
                ax.text(
                    x,
                    5.28,
                    label,
                    ha="center",
                    va="bottom",
                    fontsize=fs["annot"],
                    fontweight="bold" if label != "n.s." else "normal",
                    color=color,
                )
            rows.append(
                {
                    "version": stem,
                    "source": source_name,
                    "construct": construct,
                    "n_MG": len(mg),
                    "n_NMG": len(nmg),
                    "mean_MG": float(np.mean(mg)),
                    "mean_NMG": float(np.mean(nmg)),
                    "MG_minus_NMG": float(np.mean(mg) - np.mean(nmg)),
                    "p_welch_raw": p_value,
                    "p_adjusted": p_adjusted,
                    "significance": label,
                }
            )

        ax.set_title(source_name, fontsize=fs["title"], fontweight="bold", pad=16)
        ax.text(
            -0.01,
            1.05,
            f"({chr(97 + panel_index)})",
            transform=ax.transAxes,
            fontsize=fs["panel"],
            fontweight="bold",
            va="bottom",
            ha="left",
        )
        ax.set_xticks(range(len(SCORES)))
        ax.set_xticklabels(SCORES, fontsize=fs["tick"])
        ax.set_xlim(-0.62, len(SCORES) - 0.38)
        ax.set_ylim(0.80, 5.48)
        ax.set_yticks([1, 2, 3, 4, 5])
        ax.tick_params(axis="y", labelsize=fs["tick"])
        ax.spines[["top", "right"]].set_visible(False)

    axes[0].set_ylabel("Score per household (1–5)", fontsize=fs["label"])
    legend = [
        Patch(facecolor=MG_FACE, edgecolor=MG_EDGE, label="MG (n=148)"),
        Patch(facecolor=NMG_FACE, edgecolor=NMG_EDGE, label="NMG (n=788)"),
    ]
    fig.legend(
        handles=legend,
        loc="upper center",
        ncol=2,
        frameon=False,
        fontsize=fs["legend"],
        bbox_to_anchor=(0.5, 1.025),
    )
    fig.tight_layout(rect=[0.015, 0.025, 0.995, 0.93], w_pad=2.0)

    OUT.mkdir(parents=True, exist_ok=True)
    png = OUT / f"{stem}.png"
    svg = OUT / f"{stem}.svg"
    fig.savefig(png, dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(svg, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return rows, png, svg


def main():
    paper_style.apply_style()
    values = _source_values()
    paper_rows, paper_png, paper_svg = _draw(
        values,
        ["Human survey", "Gemma 4:12B", LEGACY_SONNET_NAME],
        include_ns=True,
        fs=FS_PAPER,
        figsize=(20.0, 7.0),
        stem="paper_mg_nmg_decision_variables",
        dpi=600,
    )
    talk_rows, talk_png, talk_svg = _draw(
        values,
        ["Human survey", "Gemma 4:12B"],
        include_ns=True,
        fs=FS_TALK,
        figsize=(18.0, 7.4),
        stem="talk_mg_nmg_decision_variables",
        dpi=360,
    )
    pd.DataFrame(paper_rows + talk_rows).to_csv(
        OUT / "mg_nmg_decision_variables_statistics.csv", index=False
    )
    for path in (paper_png, paper_svg, talk_png, talk_svg):
        print(f"WROTE {path}")


if __name__ == "__main__":
    main()
