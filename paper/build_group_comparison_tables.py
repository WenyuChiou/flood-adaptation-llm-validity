"""Build Tables S21 and S22 from persisted analysis evidence.

Table S21 reports MG--NMG level contrasts within each response source.  Table
S22 packages the formal human multigroup SEM tests already produced by the R
analysis in ``analysis/mg_nmg_multigroup``.  This module performs no model
elicitation and does not refit the multigroup SEM.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd

from floodllm import config
from floodllm.analysis.retention import retained_items
from floodllm.analysis.stats_providers import ARMS, CONS, FI
from floodllm.analysis.multiplicity import holm_adjust
from floodllm.datasets import build_survey_dataset, load_llm_dataset
from floodllm.paths import ROOT
from paper.build_table_docx import make_table
from paper.comparison_statistics import hedges_g, welch_mean_difference
from paper.si_numbering import csv as si_csv
from paper.si_numbering import docx, label


SOURCE_SPECS = (
    ("Human survey", None, False),
    ("Gemma 4:12B", "gemma_survey", False),
    ("Claude Sonnet 4.6 (legacy 24-question arm)", "sonnet46_nothink", True),
)
VARIABLE_LABELS = {
    "SC": "Social capital (SC)",
    "PA": "Place attachment (PA)",
    "TP": "Threat perception (TP)",
    "CP": "Coping perception (CP)",
    "SP": "Stakeholder perception (SP)",
    FI: "Flood insurance willingness (FI)",
}


def _analysis_llm_frame(arm: str) -> pd.DataFrame:
    frame = load_llm_dataset(ARMS[arm]["singlerun_csv"])
    if {"group", "profile_id"}.issubset(frame.columns):
        excluded_group, excluded_profile = config.EXCLUDED_LLM_HOUSEHOLD
        ids = pd.to_numeric(frame["profile_id"], errors="coerce")
        frame = frame[~((frame["group"] == excluded_group) & (ids == excluded_profile))].copy()
    counts = frame["group"].value_counts().to_dict()
    if counts.get("MG") != 148 or counts.get("NMG") != 788:
        raise RuntimeError(f"{arm}: expected 148 MG and 788 NMG, got {counts}")
    return frame


def _items_for_source(arm: str | None):
    if arm is None or not ARMS[arm].get("full_instrument"):
        return {construct: config.CONSTRUCT_ITEMS[construct] for construct in CONS}
    return retained_items(arm)


def _values(frame: pd.DataFrame, group: str, variable: str, items) -> np.ndarray:
    subset = frame[frame["group"] == group]
    if variable == FI:
        values = pd.to_numeric(subset[FI], errors="coerce")
    else:
        values = subset[items[variable]].apply(pd.to_numeric, errors="coerce").mean(axis=1)
    return values.dropna().to_numpy(dtype=float)


def group_contrast_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for source_name, arm, legacy in SOURCE_SPECS:
        frame = build_survey_dataset(grouping="mgnmg") if arm is None else _analysis_llm_frame(arm)
        items = _items_for_source(arm)
        for variable in CONS + [FI]:
            mg = _values(frame, "MG", variable, items)
            nmg = _values(frame, "NMG", variable, items)
            result = welch_mean_difference(mg, nmg)
            rows.append(
                {
                    "source": source_name,
                    "legacy": legacy,
                    "variable": variable,
                    "n_mg": result["n_first"],
                    "mean_mg": result["mean_first"],
                    "sd_mg": result["sd_first"],
                    "n_nmg": result["n_second"],
                    "mean_nmg": result["mean_second"],
                    "sd_nmg": result["sd_second"],
                    "mg_minus_nmg": result["mean_difference"],
                    "ci_low": result["ci_low"],
                    "ci_high": result["ci_high"],
                    "hedges_g": hedges_g(mg, nmg),
                    "welch_df": result["welch_df"],
                    "welch_p": result["welch_p"],
                }
            )
    adjusted = holm_adjust([row["welch_p"] for row in rows])
    for row, p_adjusted in zip(rows, adjusted):
        row["p_adjusted"] = float(p_adjusted)
    return rows


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_group_contrasts() -> Path:
    rows = group_contrast_rows()
    fields = list(rows[0])
    data_path = si_csv("group_level_contrasts")
    _write_csv(data_path, fields, rows)

    display_rows = []
    for row in rows:
        display_rows.append(
            [
                row["source"],
                VARIABLE_LABELS[str(row["variable"])],
                f'{row["n_mg"]}, {row["mean_mg"]:.2f} ({row["sd_mg"]:.2f})',
                f'{row["n_nmg"]}, {row["mean_nmg"]:.2f} ({row["sd_nmg"]:.2f})',
                f'{row["mg_minus_nmg"]:+.2f} [{row["ci_low"]:+.2f}, {row["ci_high"]:+.2f}]',
                f'{row["hedges_g"]:+.2f}',
                f'{row["p_adjusted"]:.3f}' if row["p_adjusted"] >= 0.001 else "<0.001",
            ]
        )

    display_path = data_path.with_name(data_path.stem + "_display.csv")
    with display_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Source", "Variable", "MG", "NMG", "Difference", "Hedges g", "Adjusted p"])
        writer.writerows(display_rows)
    make_table(
        display_path,
        docx("group_level_contrasts"),
        label("group_level_contrasts"),
        "MG-NMG contrasts in decision-variable scores and flood insurance willingness within each response source.",
        "Notes: MG = marginalized group; NMG = non-marginalized group. MG and NMG cells report n, mean (SD). Difference is MG minus NMG with a Welch 95% confidence interval. Hedges g uses the same direction. The final column reports the family-adjusted p value used for the binary significance labels in Fig. 10. The Sonnet results are provisional because they come from the legacy 24-question arm.",
        decimals=None,
    )
    display_path.unlink()
    return docx("group_level_contrasts")


def build_human_mga() -> Path:
    source_dir = ROOT / "outputs" / "human_mg_nmg_multigroup"
    nested = pd.read_csv(source_dir / "nested_model_tests.csv")
    paths = pd.read_csv(source_dir / "path_difference_tests.csv")

    rows: list[dict[str, object]] = []
    for record in nested.to_dict("records"):
        rows.append(
            {
                "test_type": "Nested model",
                "comparison": record["comparison"].replace("_", " "),
                "path": "All paths",
                "delta_chisq": record["chisq_diff"],
                "delta_df": int(record["df_diff"]),
                "p_raw": record["p_value"],
                "p_fdr_bh": "",
                "p_holm": "",
            }
        )
    for record in paths.to_dict("records"):
        rows.append(
            {
                "test_type": "Path-specific",
                "comparison": f'P{int(record["path_num"])}',
                "path": str(record["path"]).replace("INS", "FI"),
                "delta_chisq": record["chisq_diff"],
                "delta_df": int(record["df_diff"]),
                "p_raw": record["p_difference"],
                "p_fdr_bh": record["p_fdr_bh"],
                "p_holm": record["p_holm"],
            }
        )

    fields = list(rows[0])
    data_path = si_csv("human_mga")
    _write_csv(data_path, fields, rows)

    def p_cell(value) -> str:
        if value == "" or pd.isna(value):
            return "-"
        return "<0.001" if float(value) < 0.001 else f"{float(value):.3f}"

    display_path = data_path.with_name(data_path.stem + "_display.csv")
    with display_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Test", "Comparison", "Path", "Delta chi-square", "Delta df", "p", "BH p", "Holm p"])
        for row in rows:
            writer.writerow(
                [
                    row["test_type"],
                    row["comparison"],
                    row["path"],
                    f'{float(row["delta_chisq"]):.3f}',
                    row["delta_df"],
                    p_cell(row["p_raw"]),
                    p_cell(row["p_fdr_bh"]),
                    p_cell(row["p_holm"]),
                ]
            )
    make_table(
        display_path,
        docx("human_mga"),
        label("human_mga"),
        "Formal multigroup SEM tests of MG-NMG differences in the human survey pathways.",
        "Notes: The primary test compares the metric model with the model constraining all twelve structural paths to equality. Path-specific likelihood-ratio tests free one path at a time. BH and Holm columns report Benjamini-Hochberg and Holm corrections across the twelve path-specific tests. No path-specific difference remained significant after either correction.",
        decimals=None,
    )
    display_path.unlink()
    return docx("human_mga")


def main() -> None:
    for path in (build_group_contrasts(), build_human_mga()):
        print(f"WROTE {path}")


if __name__ == "__main__":
    main()
