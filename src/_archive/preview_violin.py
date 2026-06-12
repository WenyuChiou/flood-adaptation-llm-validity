"""Preview the H1 level+spread main result as a split violin (human vs AI, anchor
llama3.1:8b). Left half = human (dark anchor), right half = AI (accent, open).
Mean tick on each half; SD-ratio annotated; CP/SP flagged as not cohering for the AI.
Outputs -> outputs/figs_preview/fig_levels_spread_violin_llama.png
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, "src")
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans"})
import matplotlib.pyplot as plt
import config
from sem_analysis import build_survey_dataset

OUT = "outputs/figs_preview"; os.makedirs(OUT, exist_ok=True)
CONS = ["SC", "PA", "TP", "CP", "SP"]
CNAME = {"SC": "Social\ncapital", "PA": "Place\nattachment", "TP": "Threat\nappraisal",
         "CP": "Coping\nappraisal", "SP": "Institutional\ntrust"}
HUMAN_INK = "#222222"; AI_C = "#0072B2"
TAG = sys.argv[1] if len(sys.argv) > 1 else "fiwg12b"   # anchor (default gemma4:12b)
NAME = {"fiwg12b": "gemma4:12b", "fiwllama": "llama3.1:8b", "fiwe4b": "gemma4:e4b",
        "fiwolmo": "olmo2:7b", "fiwq38": "qwen3:8b", "fiwq35": "qwen3.5:4b"}.get(TAG, TAG)
INCOHERENT = set()   # filled in main() from AI alpha < 0.60


def comp(df, c):
    its = [i for i in config.CONSTRUCT_ITEMS[c] if i in df.columns]
    return df[its].mean(axis=1).dropna().values


def cron(df, c):
    its = [i for i in config.CONSTRUCT_ITEMS[c] if i in df.columns]
    X = df[its].dropna(); k = X.shape[1]
    iv = X.var(0, ddof=1).sum(); tv = X.sum(1).var(ddof=1)
    return (k / (k - 1)) * (1 - iv / tv) if tv else float("nan")


def half(ax, data, pos, side, fc, ec, hatch=None):
    vp = ax.violinplot([data], positions=[pos], showextrema=False, widths=1.5)
    for b in vp["bodies"]:
        v = b.get_paths()[0].vertices
        if side == "left":
            v[:, 0] = np.clip(v[:, 0], -np.inf, pos)
        else:
            v[:, 0] = np.clip(v[:, 0], pos, np.inf)
        b.set_facecolor(fc); b.set_edgecolor(ec); b.set_alpha(0.85); b.set_lw(1.1)
        if hatch:
            b.set_hatch(hatch)
    m = np.mean(data); sd = np.std(data, ddof=1)
    x0, x1 = (pos - 0.55, pos) if side == "left" else (pos, pos + 0.55)
    ax.hlines(m, x0, x1, color=ec, lw=2.2, zorder=6)                 # mean tick
    xw = pos - 0.30 if side == "left" else pos + 0.30               # +-1 SD whisker
    ax.vlines(xw, m - sd, m + sd, color=ec, lw=1.5, zorder=6)
    ax.hlines([m - sd, m + sd], xw - 0.07, xw + 0.07, color=ec, lw=1.3, zorder=6)
    return m


def cohens_d(a, h):
    sp = np.sqrt((a.std(ddof=1) ** 2 + h.std(ddof=1) ** 2) / 2)
    return (a.mean() - h.mean()) / sp if sp else float("nan")


def main():
    global INCOHERENT
    H = build_survey_dataset(grouping="mgnmg")
    A = pd.read_csv(f"outputs/itemwise_full/llm_sem_data_{TAG}_itemwise.csv")
    INCOHERENT = {c for c in CONS if cron(A, c) < 0.60}
    print("anchor=%s | flagged incoherent (alpha<.60): %s" % (NAME, sorted(INCOHERENT)))
    # ---- LOCKED cheap-metric set: alpha (coherence) + mean/Cohen's d (level) + SD ratio (spread) ----
    print("con | a_h  a_AI | mean_h mean_AI  Cohen_d | SDratio | coherent?")
    rows = {}
    for c in CONS:
        h, a = comp(H, c), comp(A, c)
        sr = a.std(ddof=1) / h.std(ddof=1); d = cohens_d(a, h)
        ah, aa = cron(H, c), cron(A, c)
        rows[c] = (h, a, sr, ah, aa, d)
        print("%-3s | %.2f %+.2f | %.2f   %.2f   %+.2f  | %.2f | %s"
              % (c, ah, aa, h.mean(), a.mean(), d, sr,
                 "NO (flag)" if c in INCOHERENT else "yes"))
    # ---- figure ----
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    for i, c in enumerate(CONS):
        h, a, sr, ah, aa, d = rows[c]
        half(ax, h, i, "left", "#BBBBBB", HUMAN_INK)
        half(ax, a, i, "right", "#BFD9EC" if c not in INCOHERENT else "#E9E9E9",
             AI_C, hatch=None if c not in INCOHERENT else "////")
        # locked cheap metrics under each construct: alpha, Cohen's d, SD ratio
        aa_txt = f"{aa:+.2f}" if c not in INCOHERENT else f"{aa:+.2f}!"
        ax.text(i, 0.86, f"$\\alpha$ {ah:.2f}|{aa_txt}", ha="center", fontsize=7.5, color="0.15")
        ax.text(i, 0.62, f"d {d:+.2f}   SDr {sr:.2f}", ha="center", fontsize=7.5, color="0.30")
        if c in INCOHERENT:
            ax.text(i + 0.0, 5.55, "AI: no\ncoherent\nfactor", ha="center", va="bottom",
                    fontsize=7, color="#B00000")
    ax.set_xticks(range(len(CONS)))
    ax.set_xticklabels([CNAME[c] for c in CONS], fontsize=9)
    ax.set_ylim(0.4, 5.9); ax.set_ylabel("Construct score (1-5)", fontsize=9.5)
    ax.tick_params(labelsize=8.5)
    # legend (outside)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(fc="#BBBBBB", ec=HUMAN_INK, label="Human (reference)"),
                       Patch(fc="#BFD9EC", ec=AI_C, label=f"AI household ({NAME})")],
              loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=8.5)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/fig_levels_spread_violin_{TAG}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("  saved ->", f"{OUT}/fig_levels_spread_violin_{TAG}.png")


if __name__ == "__main__":
    main()
