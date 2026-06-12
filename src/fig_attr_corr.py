"""MECHANISM figure (sec 5, layer 2): how strongly each SUPPLIED attribute relates to the
AI vs the surveyed appraisal -- the "which attributes" detail behind the determinism R².
Attributes are the PMT/PADM-implied antecedents, selected a priori (exposure for threat,
resources/cost for coping; Rogers 1975; Lindell & Perry 2012; Bubeck 2012; Hudson 2020).

Dumbbell plot: per attribute, a grey dot (Human) and an orange dot (AI) joined by a line,
faceted by construct (Threat, Coping). The AI dots sit far from zero (the AI over-reads the
attribute into the appraisal); the human dots cluster near zero.

Usage:  python src/fig_attr_corr.py [TAG]   (default fiwg12bD3, single-run AI)
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, "src")
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import numpy as np, pandas as pd
import figstyle as F
F.apply_style()
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import config
import run_elicitation as RE
from sem_analysis import build_survey_dataset
import feature_ceiling as FC

TAG = sys.argv[1] if len(sys.argv) > 1 else "fiwg12bD3"
CONS = [("TP", "Perceived flood threat"), ("CP", "Coping appraisal")]
# PMT/PADM antecedents, a priori: exposure (threat) then resources/cost (coping)
ATTRS = [("in flood zone", lambda d: (pd.to_numeric(d["Q7"], errors="coerce") == 1).astype(float)),
         ("flood experience", lambda d: (pd.to_numeric(d["Q14"], errors="coerce") == 2).astype(float)),
         ("income", lambda d: pd.to_numeric(d["Q43"], errors="coerce")),
         ("renter", lambda d: (pd.to_numeric(d["Q5"], errors="coerce") == 1).astype(float)),
         ("housing-cost burden", lambda d: (pd.to_numeric(d["Q41"], errors="coerce") == 1).astype(float))]


def _ai_csv(tag):
    for p in (f"outputs/itemwise_full/llm_sem_data_{tag}_itemwise.csv",
              f"outputs/llm_sem_data_{tag}_itemwise.csv"):
        if os.path.exists(p):
            return p
    raise FileNotFoundError(tag)


def main():
    raw = RE.load_survey().reset_index(drop=True)
    model = build_survey_dataset(grouping="mgnmg").reset_index(drop=True)
    raw["group"] = model["group"].values
    raw["profile_id"] = raw.groupby("group").cumcount()
    A = pd.read_csv(_ai_csv(TAG))
    A["profile_id"] = pd.to_numeric(A["profile_id"], errors="coerce").astype(int)
    attvals = {name: fn(raw) for name, fn in ATTRS}

    def ai_comp(c):
        A2 = A[["group", "profile_id"]].copy(); A2["v"] = FC.composite(A, c).values
        return raw[["group", "profile_id"]].merge(A2, on=["group", "profile_id"], how="left")["v"]

    fig, axes = plt.subplots(1, 2, figsize=(168 * F.MM, 66 * F.MM), sharey=True)
    y = np.arange(len(ATTRS))[::-1]                       # first attribute at top
    for k, (c, title) in enumerate(CONS):
        ax = axes[k]
        yh = FC.composite(raw, c); ya = ai_comp(c)
        for i, (name, _) in enumerate(ATTRS):
            x = attvals[name]
            mh = pd.concat([x, yh], axis=1).dropna()
            ma = pd.concat([x, ya], axis=1).dropna()
            rh = np.corrcoef(mh.iloc[:, 0], mh.iloc[:, 1])[0, 1]
            ra = np.corrcoef(ma.iloc[:, 0], ma.iloc[:, 1])[0, 1]
            ax.plot([rh, ra], [y[i], y[i]], color="#bbbbbb", lw=1.2, zorder=1)
            ax.scatter(rh, y[i], s=34, color=F.HUMAN["color"], zorder=3)
            ax.scatter(ra, y[i], s=34, color=F.LLM["color"], zorder=3)
        ax.axvline(0, color="#cccccc", lw=0.8, zorder=0)
        ax.set_xlim(-0.85, 0.85); ax.set_ylim(-0.6, len(ATTRS) - 0.4)
        ax.set_yticks(y)
        if k == 0:                                        # labels once; sharey carries the ticks
            ax.set_yticklabels([n for n, _ in ATTRS])
        else:
            ax.tick_params(labelleft=False)               # hide on right WITHOUT blanking the shared locator
        ax.set_xlabel("correlation with the appraisal")
        ax.set_title(title, fontsize=9.5)
    axes[0].legend(handles=[Line2D([], [], marker="o", ls="none", color=F.HUMAN["color"], label="Human"),
                            Line2D([], [], marker="o", ls="none", color=F.LLM["color"], label="AI")],
                   loc="lower left", fontsize=7.5, frameon=False, handletextpad=0.3)
    fig.tight_layout()
    F.save(fig, f"fig_attr_corr_{TAG}")


if __name__ == "__main__":
    main()
