"""Standalone CFA measurement-quality comparison for paper and seminar use.

The paper candidate includes Human, Gemma 4:12B, and the existing Claude
Sonnet 4.6 arm. The seminar candidate includes Human and Gemma only. Values
are read from the current supplementary-table data.
"""

from __future__ import annotations

import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd

from floodllm import config
from floodllm.analysis.retention import retained_items
from floodllm.figures import style as paper_style
from floodllm.paths import ROOT


OUT = ROOT / "outputs" / "measurement_structure_candidates"
LEGACY_SONNET_NAME = "Claude Sonnet 4.6\n(legacy 24-item arm)"

SOURCE_COLORS = {
    "Human": ("#BDBDBD", "#555555", "solid"),
    "Gemma 4:12B": ("#BFD7E7", "#2C7FB8", "dashed"),
    LEGACY_SONNET_NAME: ("#F3C5B8", "#D95F4A", "dashed"),
}

FS_PAPER = dict(panel=18, title=18, legend=13, tick=14, axis=15,
                threshold=13, value=13, row=13, subrow=10, item=9,
                construct=13)
FS_TALK = dict(panel=24, title=24, legend=18, tick=20, axis=21,
               threshold=18, value=18, row=18, subrow=14, item=13,
               construct=17)

CONSTRUCTS = ["SC", "PA", "TP", "CP", "SP"]


def _first_number(value):
    match = re.search(r"[-+]?\d*\.?\d+", str(value))
    if match is None:
        raise ValueError(f"No numeric value in {value!r}")
    return float(match.group())


def _fit_values():
    human_path = ROOT / "paper" / "SM" / "tables" / "_data" / "SI_modelfit_human.csv"
    llm_path = ROOT / "paper" / "SM" / "tables" / "_data" / "SI_modelfit_LLM.csv"
    human = pd.read_csv(human_path)
    llm = pd.read_csv(llm_path)

    h = human[(human["Model"] == "Measurement (CFA)") & human["Group"].str.startswith("Overall")]
    if len(h) != 1:
        raise RuntimeError(f"Expected one pooled human CFA row, found {len(h)}")
    result = {
        "Human": {metric: float(h.iloc[0][metric]) for metric in ("CFI", "TLI", "RMSEA")}
    }
    for table_name, display in (("Gemma 4:12B", "Gemma 4:12B"),
                                ("Sonnet 4.6", LEGACY_SONNET_NAME)):
        row = llm[(llm["LLM"] == table_name) & (llm["Model"] == "CFA") &
                  (llm["Group"] == "Overall")]
        if len(row) != 1:
            raise RuntimeError(f"Expected one pooled {table_name} CFA row, found {len(row)}")
        result[display] = {
            metric: _first_number(row.iloc[0][metric]) for metric in ("CFI", "TLI", "RMSEA")
        }
    return result


def _item_sets():
    full = {construct: list(config.CONSTRUCT_ITEMS_FULL[construct]) for construct in CONSTRUCTS}
    human = {construct: list(config.CONSTRUCT_ITEMS[construct]) for construct in CONSTRUCTS}
    gemma = retained_items("gemma_full37")
    sonnet = {construct: list(config.CONSTRUCT_ITEMS[construct]) for construct in CONSTRUCTS}
    if sum(map(len, human.values())) != 24:
        raise RuntimeError("Human retained set is not 24 survey questions")
    if sum(map(len, gemma.values())) != 23:
        raise RuntimeError("Gemma retained set is not 23 survey questions")
    return full, {
        "Human": human,
        "Gemma 4:12B": gemma,
        LEGACY_SONNET_NAME: sonnet,
    }


def _draw_items(ax, source_names, *, fs):
    full, included = _item_sets()
    gap = 0.70
    cell_w = 0.78
    cell_h = 0.62
    x_by_item = {}
    construct_bounds = {}
    x = 0.0
    for construct in CONSTRUCTS:
        start = x
        for item in full[construct]:
            x_by_item[item] = x
            x += 1.0
        construct_bounds[construct] = (start, x - 1.0)
        x += gap

    y_positions = np.arange(len(source_names))[::-1] * 1.28
    for row_index, (source, y) in enumerate(zip(source_names, y_positions)):
        selected = {
            item
            for construct in CONSTRUCTS
            for item in included[source][construct]
        }
        for construct in CONSTRUCTS:
            for item in full[construct]:
                xx = x_by_item[item]
                is_included = item in selected
                ax.add_patch(
                    Rectangle(
                        (xx - cell_w / 2, y - cell_h / 2),
                        cell_w,
                        cell_h,
                        facecolor="#5B5B5B" if is_included else "white",
                        edgecolor="#777777",
                        linewidth=1.0,
                    )
                )
                if row_index == len(source_names) - 1:
                    ax.text(
                        xx,
                        y - 0.52,
                        item,
                        rotation=58,
                        ha="right",
                        va="top",
                        fontsize=fs["item"],
                        color="#222222",
                    )

        detail = f"{len(selected)} retained questions"
        if source == LEGACY_SONNET_NAME:
            detail = f"{len(selected)} fielded questions"
        ax.text(-1.20, y + 0.08, source, ha="right", va="center",
                fontsize=fs["row"], fontweight="bold")
        ax.text(-1.20, y - 0.30, detail, ha="right", va="center",
                fontsize=fs["subrow"], color="#555555")

    heading_y = y_positions[0] + 0.72
    for construct in CONSTRUCTS:
        start, end = construct_bounds[construct]
        width = end - start + 0.86
        ax.add_patch(
            Rectangle(
                (start - 0.43, heading_y - 0.25),
                width,
                0.50,
                facecolor="#F0F0F0",
                edgecolor="none",
            )
        )
        ax.text((start + end) / 2, heading_y, construct, ha="center", va="center",
                fontsize=fs["construct"], fontweight="bold")

    ax.legend(
        handles=[
            Patch(facecolor="#5B5B5B", edgecolor="#777777", label="Retained"),
            Patch(facecolor="white", edgecolor="#777777", label="Removed"),
        ],
        loc="upper right",
        frameon=False,
        fontsize=fs["legend"],
        ncol=2,
        bbox_to_anchor=(1.0, 1.19),
    )
    ax.set_xlim(-5.0, x - gap + 0.55)
    ax.set_ylim(y_positions[-1] - 1.00, heading_y + 0.55)
    ax.axis("off")
    ax.text(-0.015, 1.10, "(a)", transform=ax.transAxes,
            fontsize=fs["panel"], fontweight="bold", va="top")
    ax.text(0.03, 1.10, "Survey Questions Retained", transform=ax.transAxes,
            fontsize=fs["title"], fontweight="bold", va="top")


def _draw(source_names, *, fs, figsize, stem, dpi):
    paper_style.apply_style()
    fit = _fit_values()
    fig = plt.figure(figsize=figsize)
    outer = GridSpec(2, 1, figure=fig, height_ratios=[1.08, 1.0], hspace=0.42)
    ax_items = fig.add_subplot(outer[0, 0])
    _draw_items(ax_items, source_names, fs=fs)
    lower = GridSpecFromSubplotSpec(
        1,
        2,
        subplot_spec=outer[1, 0],
        width_ratios=[2.35, 1.0],
        wspace=0.20,
    )
    ax_fit = fig.add_subplot(lower[0, 0])
    ax_rmsea = fig.add_subplot(lower[0, 1])

    width = min(0.28, 0.78 / len(source_names))
    offsets = (np.arange(len(source_names)) - (len(source_names) - 1) / 2) * width
    metrics = ["CFI", "TLI"]
    x = np.arange(len(metrics), dtype=float)

    for offset, source in zip(offsets, source_names):
        face, edge, linestyle = SOURCE_COLORS[source]
        values = [fit[source][metric] for metric in metrics]
        bars = ax_fit.bar(x + offset, values, width=width, color=face,
                          edgecolor=edge, linewidth=1.2, linestyle=linestyle)
        for bar, value in zip(bars, values):
            ax_fit.text(bar.get_x() + bar.get_width() / 2, value + 0.018,
                        f"{value:.3f}", ha="center", va="bottom",
                        fontsize=fs["value"], color=edge, fontweight="bold")

    ax_fit.axhline(0.90, color="#888888", linestyle=(0, (4, 3)), linewidth=1.2)
    ax_fit.text(0.50, 0.925, "Threshold ≥ 0.90",
                transform=ax_fit.get_yaxis_transform(), ha="center", va="bottom",
                fontsize=fs["threshold"], color="#555555", fontweight="bold")
    ax_fit.set_ylim(0.0, 1.08)
    ax_fit.set_xticks(x, metrics, fontsize=fs["tick"])
    ax_fit.tick_params(axis="y", labelsize=fs["tick"])
    ax_fit.set_ylabel("Fit index", fontsize=fs["axis"])
    ax_fit.spines[["top", "right"]].set_visible(False)

    for offset, source in zip(offsets, source_names):
        face, edge, linestyle = SOURCE_COLORS[source]
        value = fit[source]["RMSEA"]
        bars = ax_rmsea.bar([offset], [value], width=width, color=face,
                            edgecolor=edge, linewidth=1.2, linestyle=linestyle)
        bar = bars[0]
        ax_rmsea.text(bar.get_x() + bar.get_width() / 2, value + 0.005,
                      f"{value:.3f}", ha="center", va="bottom",
                      fontsize=fs["value"], color=edge, fontweight="bold")

    ax_rmsea.axhline(0.08, color="#888888", linestyle=(0, (4, 3)), linewidth=1.2)
    ax_rmsea.text(0.50, 0.162, "Threshold ≤ 0.08",
                  transform=ax_rmsea.get_yaxis_transform(), ha="center", va="bottom",
                  fontsize=fs["threshold"], color="#555555", fontweight="bold")
    ax_rmsea.set_ylim(0.0, 0.18)
    ax_rmsea.set_xticks([0], ["RMSEA"], fontsize=fs["tick"])
    ax_rmsea.tick_params(axis="y", labelsize=fs["tick"])
    ax_rmsea.spines[["top", "right"]].set_visible(False)

    ax_fit.text(-0.12, 1.18, "(b)", transform=ax_fit.transAxes,
                fontsize=fs["panel"], fontweight="bold", va="top")
    ax_fit.text(-0.055, 1.18, "Survey Measurement Quality (CFA)",
                transform=ax_fit.transAxes, fontsize=fs["title"],
                fontweight="bold", va="top")
    handles = [Patch(facecolor=SOURCE_COLORS[source][0],
                     edgecolor=SOURCE_COLORS[source][1],
                     linestyle=SOURCE_COLORS[source][2], label=source)
               for source in source_names]
    ax_rmsea.legend(handles=handles, loc="upper right", frameon=False,
                    fontsize=fs["legend"], ncol=len(source_names),
                    bbox_to_anchor=(1.0, 1.24))

    fig.subplots_adjust(left=0.065, right=0.985, top=0.93, bottom=0.08)
    OUT.mkdir(parents=True, exist_ok=True)
    png = OUT / f"{stem}.png"
    svg = OUT / f"{stem}.svg"
    fig.savefig(png, dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(svg, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return png, svg


def main():
    paper = _draw(
        ["Human", "Gemma 4:12B", LEGACY_SONNET_NAME],
        fs=FS_PAPER,
        figsize=(18.0, 9.0),
        stem="paper_measurement_structure",
        dpi=600,
    )
    talk = _draw(
        ["Human", "Gemma 4:12B"],
        fs=FS_TALK,
        figsize=(16.5, 9.2),
        stem="talk_measurement_structure",
        dpi=360,
    )
    for path in (*paper, *talk):
        print(f"WROTE {path}")


if __name__ == "__main__":
    main()
