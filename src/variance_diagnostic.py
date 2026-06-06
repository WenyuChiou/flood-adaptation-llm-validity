# =============================================================
# variance_diagnostic.py
# Evidence for the variance-compression finding: compare the
# between-profile spread (composite SD) of each construct in the
# empirical survey vs one or more LLM datasets, and list any
# zero-variance items (which make the latent SEM degenerate).
#
# Usage:
#   python variance_diagnostic.py \
#       --llm "gemma3-4b (brief)=outputs/llm_sem_data_gemma3-4b.csv" \
#       --llm "gemma3-4b (full)=outputs/llm_sem_data_gemma3-4b-fulltest.csv"
# =============================================================

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root on sys.path (config / run_elicitation live there)
import os
import argparse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
from sem_analysis import build_survey_dataset, LATENTS

ZERO_VAR_THRESHOLD = 0.05


def _composite_sds(df):
    out = {}
    for con in LATENTS:
        cols = [c for c in config.CONSTRUCT_ITEMS[con] if c in df.columns]
        out[con] = float(df[cols].mean(axis=1).std(ddof=0))
    return out


def _zero_var_items(df):
    allcols = [c for con in LATENTS for c in config.CONSTRUCT_ITEMS[con]
               if c in df.columns]
    return [c for c in allcols if df[c].std(ddof=0) < ZERO_VAR_THRESHOLD]


def run(llm_specs):
    survey = build_survey_dataset()
    datasets = [("survey", survey)]
    for label, path in llm_specs:
        datasets.append((label, pd.read_csv(path)))

    # Table of composite SDs
    rows = []
    for label, df in datasets:
        sds = _composite_sds(df)
        zv = _zero_var_items(df)
        for con in LATENTS:
            rows.append({"source": label, "construct": con,
                         "composite_sd": round(sds[con], 3), "n": len(df)})
        print(f"[{label}] n={len(df)}  zero-variance items: {zv or 'none'}")
    table = pd.DataFrame(rows)

    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    csv_path = os.path.join(config.OUTPUT_DIR, "variance_compression.csv")
    pivot = table.pivot(index="construct", columns="source",
                        values="composite_sd").reindex(LATENTS)
    pivot.to_csv(csv_path)
    print(f"\nComposite SD (between-profile spread):\n{pivot.to_string()}")
    print(f"  saved -> {csv_path}")

    # Grouped bar figure
    sources = [lbl for lbl, _ in datasets]
    x = np.arange(len(LATENTS))
    w = 0.8 / len(sources)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for i, src in enumerate(sources):
        vals = [pivot.loc[con, src] for con in LATENTS]
        ax.bar(x + i * w, vals, w, label=src)
    ax.set_xticks(x + w * (len(sources) - 1) / 2)
    ax.set_xticklabels(LATENTS)
    ax.set_ylabel("Between-profile composite SD")
    ax.set_title("Variance compression: survey vs LLM\n"
                 "(low LLM SD on TP/CP/SP => degenerate appraisal pathways)")
    ax.legend(fontsize=8)
    ax.axhline(0, color="k", lw=0.5)
    fig.tight_layout()
    fig_path = os.path.join(config.OUTPUT_DIR, "fig_variance_compression.png")
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(f"  saved -> {fig_path}")


def main():
    ap = argparse.ArgumentParser(description="Variance-compression diagnostic")
    ap.add_argument("--llm", action="append", default=[], metavar="LABEL=PATH",
                    help="LLM dataset as 'label=path.csv' (repeatable)")
    args = ap.parse_args()
    specs = []
    for item in args.llm:
        label, path = item.split("=", 1)
        specs.append((label.strip(), path.strip()))
    if not specs:
        ap.error("provide at least one --llm 'label=path.csv'")
    run(specs)


if __name__ == "__main__":
    main()
