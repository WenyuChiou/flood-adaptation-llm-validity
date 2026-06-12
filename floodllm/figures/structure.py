"""Sec 4.3 figure: structural-path comparison, human survey vs AI-generated household
(score-only), FULL theoretical model (Fig 3, 9 paths, all five constructs retained --
every construct passes alpha and the standardized betas are in range). Pooled fit.
Per path: standardized beta, human (dark) vs AI (open). Numbers -> companion table.

Run:  python src/fig_structure_full.py
"""
import numpy as np, pandas as pd
from floodllm import config
from floodllm.datasets import build_survey_dataset, load_llm_dataset
from floodllm.figures import style as F
from floodllm.paths import ARMS
from floodllm.sem import INSURANCE
F.apply_style()
import matplotlib.pyplot as plt
from semopy import Model

AI_CSV = ARMS["nothink"]["runavg_csv"]
FI = INSURANCE
M = {c: config.CONSTRUCT_ITEMS[c] for c in ["SC", "PA", "TP", "CP", "SP"]}
DESC = "\n".join(f"{c} =~ {' + '.join(M[c])}" for c in M) + f"""
TP ~ SC + PA
CP ~ SC + PA
SP ~ SC + PA
{FI} ~ TP + CP + SP"""
# (IV, DV, display) grouped by outcome
PATHS = [("SC", "TP"), ("PA", "TP"), ("SC", "CP"), ("PA", "CP"),
         ("SC", "SP"), ("PA", "SP"), ("TP", FI), ("CP", FI), ("SP", FI)]
LAB = {FI: "FI"}
# P-numbers match the human theoretical model (figures_source/Figure3_human_model.png) P1-P9
PNUM = {("SC", "TP"): 1, ("PA", "TP"): 2, ("SC", "CP"): 3, ("PA", "CP"): 4,
        ("SC", "SP"): 5, ("PA", "SP"): 6, ("TP", FI): 7, ("CP", FI): 8, ("SP", FI): 9}


def fit_betas(df):
    items = sum(M.values(), []) + [FI]
    sub = df.dropna(subset=[c for c in items if c in df.columns])
    m = Model(DESC)
    m.fit(sub[[c for c in items if c in df.columns]], options={"ftol": 1e-12, "maxiter": 20000})
    ins = m.inspect(std_est=True)
    sc = next(c for c in ["Est. Std", "Estimate Std", "est_std"] if c in ins.columns)
    ins["_std"] = pd.to_numeric(ins[sc], errors="coerce")
    out = {}
    for iv, dv in PATHS:
        r = ins[(ins["op"] == "~") & (ins["lval"] == dv) & (ins["rval"] == iv)]
        out[(iv, dv)] = float(r["_std"].iloc[0]) if len(r) else np.nan
    return out, len(sub)


def main(arm="nothink"):
    cfg = ARMS[arm]
    H = build_survey_dataset(grouping="mgnmg")
    ai_csv = cfg["runavg_csv"]
    A = load_llm_dataset(ai_csv)
    hb, hn = fit_betas(H)
    ab, an = fit_betas(A)

    lim = (-0.80, 1.0)
    COL = {"TP": F.ccolor("TP"), "CP": F.ccolor("CP"), "SP": F.ccolor("SP"), FI: "#555555"}
    OFF = {("SC", "TP"): (-11, 21), ("SC", "CP"): (-11, -21), ("PA", "TP"): (11, 1),
           ("PA", "CP"): (11, -3), ("SC", "SP"): (-9, 10), ("PA", "SP"): (10, -8),
           ("TP", FI): (12, -3), ("CP", FI): (11, -9), ("SP", FI): (-11, 10)}

    fig, ax = plt.subplots(figsize=(116 * F.MM, 108 * F.MM))
    ax.plot(lim, lim, ls="--", color="#bbb", lw=0.8, zorder=0)              # AI = human (concordance)
    ax.axhline(0, color="#eeeeee", lw=0.8, zorder=0)
    ax.axvline(0, color="#eeeeee", lw=0.8, zorder=0)
    for iv, dv in PATHS:
        h, a = hb[(iv, dv)], ab[(iv, dv)]
        ax.plot(h, a, "o", ms=8.5, color=COL.get(dv, "#555"), mec="#222", mew=0.6, zorder=3)
        dx, dy = OFF[(iv, dv)]
        lead = (iv, dv) in {("SC", "TP"), ("SC", "CP")}
        ax.annotate(f"P{PNUM[(iv, dv)]}", (h, a), textcoords="offset points",
                    xytext=(dx, dy), fontsize=7, fontweight="bold",
                    ha="left" if dx >= 0 else "right", va="center", color="#222",
                    arrowprops=dict(arrowstyle="-", lw=0.5, color="#999") if lead else None)
    ax.text(0.66, 0.74, "AI = human", rotation=45, color="#b0b0b0", fontsize=6.5,
            style="italic", ha="center", va="center", rotation_mode="anchor")
    ax.text(-0.40, 0.92, "AI inflates\n(above line)", color="#888", fontsize=6, style="italic", ha="center")
    ax.text(0.42, -0.70, "AI reverses sign", color="#b00000", fontsize=6.2, style="italic", ha="center")

    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
    ax.set_xlabel("Human standardized β", fontsize=8.5)
    ax.set_ylabel("AI (score-only) standardized β", fontsize=8.5)
    handles = [plt.Line2D([], [], marker="o", ls="none", ms=7, color=COL[k], mec="#222",
                          mew=0.6, label=lab) for k, lab in
               [("TP", "→ threat"), ("CP", "→ coping"),
                ("SP", "→ stakeholder"), (FI, "→ insurance")]]
    leg = ax.legend(handles=handles, loc="lower right", fontsize=5.8, frameon=True,
                    handletextpad=0.25, labelspacing=0.2, borderaxespad=0.15, borderpad=0.3)
    leg.get_frame().set_facecolor("white"); leg.get_frame().set_edgecolor("none")
    leg.get_frame().set_alpha(0.9)
    fig.tight_layout()
    stem = "fig_structure_full" if arm == "nothink" else f"fig_structure_full_{cfg['singlerun_tag']}"
    F.save(fig, stem)

    print(f"\nTable: structural betas, human (n={hn}) vs AI score-only (n={an}); FULL 9-path model")
    print("%-10s %10s %10s %10s" % ("path", "human b", "AI b", "gap"))
    for iv, dv in PATHS:
        h, a = hb[(iv, dv)], ab[(iv, dv)]
        print("%-10s %+10.2f %+10.2f %+10.2f" % (f"{iv}->{LAB.get(dv, dv)}", h, a, a - h))


if __name__ == "__main__":
    main()
