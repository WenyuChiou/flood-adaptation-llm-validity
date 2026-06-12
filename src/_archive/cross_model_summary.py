# =============================================================
# cross_model_summary.py
# Assemble a single cross-model comparison table (+ figure) from the
# per-model artifacts: variance (composite SD on TP/CP/SP), SEM
# estimability, and the Section 3.4 metrics where available.
# =============================================================

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root on sys.path (config / run_elicitation live there)
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
from sem_analysis import LATENTS, build_survey_dataset

OUT = config.OUTPUT_DIR

# (display name, sem-data csv, Section-3.4 metric label or None, n note, cost note)
MODELS = [
    ("survey (ground truth)", None,                                 None,                "937", "-"),
    ("gemma3:4b",             "llm_sem_data_gemma3-4b.csv",         "gemma3-4b",         "297", "local"),
    ("claude-haiku-4-5",      "llm_sem_data_claude-haiku.csv",      None,                "30*", "$0.23*"),
    ("claude-sonnet-4-6",     "llm_sem_data_claude-sonnet-4-6.csv", "claude-sonnet-4-6", "300", "$6.56"),
]


def _sd(df, con):
    cols = [c for c in config.CONSTRUCT_ITEMS[con] if c in df.columns]
    return float(df[cols].mean(axis=1).std(ddof=0)) if cols else np.nan


def _zero_var(df):
    cols = [c for con in LATENTS for c in config.CONSTRUCT_ITEMS[con] if c in df.columns]
    return [c for c in cols if df[c].std(ddof=0) < 0.05]


def _metric(label):
    """Return dict of Sec-3.4 summary metrics if the files exist, else {}."""
    p = os.path.join(OUT, f"plac_{label}.csv")
    if not os.path.exists(p):
        return {}
    plac = pd.read_csv(p)
    gda = pd.read_csv(os.path.join(OUT, f"gda_{label}.csv"))
    ebs = pd.read_csv(os.path.join(OUT, f"ebs_{label}.csv"))
    bas = pd.read_csv(os.path.join(OUT, f"bas_{label}.csv")).set_index("scope")
    return {
        "PLAC_mean": round(plac["PLAC"].mean(skipna=True), 3),
        "GDA_mean": round(gda["GDA"].mean(skipna=True), 3),
        "EBS_%": round(100 * ebs["blind_spot"].mean(skipna=True), 1),
        "BAS_full": round(bas.loc["full", "BAS_pearson_r"], 3),
        "BAS_MG": round(bas.loc["MG", "BAS_pearson_r"], 3),
        "BAS_NMG": round(bas.loc["NMG", "BAS_pearson_r"], 3),
    }


def build():
    rows = []
    for name, sem_csv, label, n_note, cost in MODELS:
        df = build_survey_dataset() if sem_csv is None else pd.read_csv(os.path.join(OUT, sem_csv))
        zv = [] if sem_csv is None else _zero_var(df)
        if sem_csv is None:
            estimable = "(reference)"
        elif name.startswith("claude-haiku"):
            estimable = "n/a (n=30 diag)"      # SEM never fit at this size
        elif zv:
            estimable = "No (degenerate)"
        else:
            estimable = "Yes"
        row = {
            "model": name, "n": n_note,
            "SD_SC": round(_sd(df, "SC"), 2), "SD_PA": round(_sd(df, "PA"), 2),
            "SD_TP": round(_sd(df, "TP"), 2), "SD_CP": round(_sd(df, "CP"), 2),
            "SD_SP": round(_sd(df, "SP"), 2),
            "zero_var_items": ",".join(zv) if zv else "none",
            "SEM_estimable": estimable, "cost": cost,
        }
        row.update(_metric(label) if label else {})
        rows.append(row)

    cols = ["model", "n", "SD_SC", "SD_PA", "SD_TP", "SD_CP", "SD_SP",
            "zero_var_items", "SEM_estimable",
            "PLAC_mean", "GDA_mean", "EBS_%", "BAS_full", "BAS_MG", "BAS_NMG",
            "cost"]
    df = pd.DataFrame(rows).reindex(columns=cols)
    csv_path = os.path.join(OUT, "cross_model_summary.csv")
    df.to_csv(csv_path, index=False)
    print(f"saved -> {csv_path}")
    print(df.to_string(index=False))
    _figure(df)
    return df


def _figure(df):
    show = df.copy()
    for c in show.columns:
        show[c] = show[c].apply(lambda v: "" if pd.isna(v) else v)
    fig, ax = plt.subplots(figsize=(15, 2.4))
    ax.axis("off")
    tbl = ax.table(cellText=show.values, colLabels=show.columns,
                   cellLoc="center", loc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    tbl.scale(1, 1.5)
    # Header styling + shade the survey reference row.
    for (r, c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_facecolor("#34495e"); cell.set_text_props(color="white", weight="bold")
        elif show.iloc[r - 1, 0].startswith("survey"):
            cell.set_facecolor("#eaf2f8")
    ax.set_title("Cross-model comparison: variance, SEM estimability, and "
                 "Section 3.4 alignment metrics", pad=14, fontsize=11)
    fig.tight_layout()
    out = os.path.join(OUT, "fig_cross_model_summary.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved -> {out}")


if __name__ == "__main__":
    build()
