"""MECHANISM figure (Discussion / sec 5): predicted-vs-actual scatter of each construct
on the SUPPLIED profile attributes, surveyed vs AI -- the visual existence proof of the
determinism contrast (R^2 ~ 0.7 for the AI, ~ 0 for humans). Same OLS / 5-fold CV as
determinism_si.py (Hu & Collier 2024 variance-explained lens, extended to the AI side).

2x2: rows = construct (Threat, Coping), cols = source (Human, AI). Each panel plots the
out-of-fold predicted construct (x) against the actual construct (y) with the y=x line;
the AI points hug the diagonal (attribute-determined), the human points form a vertical
band near the mean (attributes do not predict the appraisal). R^2 annotated per panel.

Usage:  python src/fig_determinism.py [TAG]   (default arm = nothink, tag fiwg12bD3nt, single-run)
"""
import sys
import numpy as np, pandas as pd
from floodllm.analysis import attributes as FC
from floodllm import personas as RE
from floodllm.datasets import build_survey_dataset
from floodllm.figures import style as F
from floodllm.paths import ARMS
F.apply_style()
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import r2_score

CONS = [("TP", "Threat"), ("CP", "Coping")]


def _ensure_utf8_stdout():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def _ai_csv(arm):
    return ARMS[arm]["singlerun_csv"]


def main(arm="nothink", model="figure3"):
    _ensure_utf8_stdout()
    cfg = ARMS[arm]
    tag = cfg["singlerun_tag"]
    raw = RE.load_survey().reset_index(drop=True)
    surv = build_survey_dataset(grouping="mgnmg").reset_index(drop=True)
    raw["group"] = surv["group"].values
    raw["profile_id"] = raw.groupby("group").cumcount()
    A = pd.read_csv(_ai_csv(arm))
    A["profile_id"] = pd.to_numeric(A["profile_id"], errors="coerce").astype(int)
    demo = [c for c in FC.DEMO_COLS if c != "Q12"]
    X = FC.design(raw, FC.STRUCT_COLS + demo)

    def ai_y(c):
        A2 = A[["group", "profile_id"]].copy(); A2["v"] = FC.composite(A, c).values
        return raw[["group", "profile_id"]].merge(A2, on=["group", "profile_id"], how="left")["v"].values

    fig, axes = plt.subplots(2, 2, figsize=(120 * F.MM, 122 * F.MM))
    for i, (c, lab) in enumerate(CONS):
        ys = {"Human": FC.composite(raw, c).values, "AI": ai_y(c)}
        for j, src in enumerate(["Human", "AI"]):
            ax = axes[i][j]
            y = ys[src]
            m = ~pd.isna(y)
            pred = cross_val_predict(LinearRegression(), X[m.values if hasattr(m, "values") else m], y[m], cv=5)
            r2 = r2_score(y[m], pred)
            col = F.HUMAN["color"] if src == "Human" else F.LLM["color"]
            ax.plot([1, 5], [1, 5], ls="--", color="#888", lw=1.0, zorder=1)
            ax.scatter(pred, y[m], s=6, color=col, alpha=0.22, edgecolors="none", zorder=2)
            ax.set_xlim(1, 5); ax.set_ylim(1, 5); ax.set_aspect("equal")
            ax.set_xticks([1, 2, 3, 4, 5]); ax.set_yticks([1, 2, 3, 4, 5])
            ax.text(0.05, 0.90, "$R^2$=%.2f" % r2, transform=ax.transAxes,
                    fontsize=8.5, fontweight="bold")
            if i == 0:
                ax.set_title(src, fontsize=9.5)
            if j == 0:
                ax.set_ylabel(f"{lab}: actual score")
            if i == len(CONS) - 1:
                ax.set_xlabel("predicted from attributes")
            else:
                plt.setp(ax.get_xticklabels(), visible=False)
            if j == 1:
                plt.setp(ax.get_yticklabels(), visible=False)
            print(f"  {lab}/{src}: R2={r2:.3f}")
    fig.tight_layout()
    F.save(fig, f"fig_determinism_{tag}", model)


if __name__ == "__main__":
    main()
