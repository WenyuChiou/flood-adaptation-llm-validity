# =============================================================
# sem_analysis.py
# Back-compat CLI + import shim for the floodllm package split.
# =============================================================

import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root on sys.path
import argparse
import os

import numpy as np
import pandas as pd
from semopy import Model

from floodllm import config
from floodllm.constructs import _construct_composite, _used_item_columns
from floodllm.datasets import build_survey_dataset, load_llm_dataset
from floodllm.sem import (
    GROUP_MEAN_CONSTRUCTS,
    GROUP_PATHS,
    GROUP_PREDICTOR,
    HYPOTHESES,
    INSURANCE,
    LATENTS,
    PATH_LABELS,
    PATH_ORDER,
    _endogenous,
    _group_mean_rows,
    _guard_degeneracy,
    _save,
    _standardized_paths,
    build_desc,
    build_measurement_desc,
    build_structural_desc,
    fit_sem,
)

__all__ = [
    "argparse",
    "os",
    "np",
    "pd",
    "Model",
    "config",
    "GROUP_PREDICTOR",
    "INSURANCE",
    "HYPOTHESES",
    "LATENTS",
    "PATH_ORDER",
    "PATH_LABELS",
    "GROUP_PATHS",
    "GROUP_MEAN_CONSTRUCTS",
    "_endogenous",
    "build_measurement_desc",
    "build_structural_desc",
    "build_desc",
    "_construct_composite",
    "_used_item_columns",
    "build_survey_dataset",
    "load_llm_dataset",
    "_guard_degeneracy",
    "_standardized_paths",
    "_group_mean_rows",
    "fit_sem",
    "_save",
    "main",
]


def main():
    ap = argparse.ArgumentParser(description="Fit the (multi-group) SEM")
    ap.add_argument("--survey", action="store_true",
                    help="fit SEM on the empirical survey data")
    ap.add_argument("--data", default=None,
                    help="fit SEM on an LLM sem-data CSV")
    ap.add_argument("--label", default=None,
                    help="label/tag for outputs (e.g. gemma3-4b)")
    ap.add_argument("--grouping", choices=["mgnmg", "tenure"], default="mgnmg",
                    help="multi-group split: mgnmg (default, Indicators_Satisfied) "
                         "or tenure (RENTER/OWNER from Q5). tenure is a PARALLEL "
                         "analysis and does not change the MG/NMG default.")
    ap.add_argument("--out-dir", default=config.OUTPUT_DIR,
                    help="output directory (default: config.OUTPUT_DIR)")
    args = ap.parse_args()
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)
    # tenure parallel uses RENTER/OWNER; default keeps config.GROUPS (MG/NMG).
    groups = config.TENURE_GROUPS if args.grouping == "tenure" else config.GROUPS

    if args.survey:
        print(f"[survey] building empirical dataset (grouping={args.grouping})")
        df = build_survey_dataset(grouping=args.grouping)
        counts = ", ".join(f"{g}={(df['group']==g).sum()}" for g in groups)
        print(f"[survey] n={len(df)} ({counts})")
        paths = fit_sem(df, "survey", groups=groups)
        _save(paths, os.path.join(out_dir, "sem_paths_survey.csv"))

    if args.data:
        label = args.label or os.path.splitext(os.path.basename(args.data))[0]
        print(f"[llm] fitting SEM on {args.data} (label={label})")
        df = load_llm_dataset(args.data)
        paths = fit_sem(df, label, groups=groups)
        _save(paths, os.path.join(out_dir, f"sem_paths_{label}.csv"))

    if not (args.survey or args.data):
        ap.print_help()


if __name__ == "__main__":
    main()
