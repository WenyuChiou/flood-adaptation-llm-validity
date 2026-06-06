"""Tenure (renter/owner) SEM figures for the advisor report.

Reads structural + level-effect coefficients live from
outputs/tenure/sem_paths_survey.csv. CFA fit / alpha (from
cfa_fit_tenure.txt), the cross-group Wald difference p-values (from
path_hypothesis_check_tenure.txt), and the cross-model SD-ratios (from the
elicitation logs) are stable constants annotated inline.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root on sys.path (config / run_elicitation live there)
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root (parent of src/) — outputs/ lives there
CSV = os.path.join(ROOT, "outputs", "tenure", "sem_paths_survey.csv")
OUT = os.path.join(ROOT, "outputs", "tenure", "figs")
os.makedirs(OUT, exist_ok=True)

df = pd.read_csv(CSV)
struct = df[df["kind"] == "structural"].copy()


def beta(group, path):
    r = struct[(struct["group"] == group) & (struct["path"] == path)]
    if not len(r):
        return (np.nan, np.nan)
    return (float(r["est_std"].iloc[0]), float(r["p_value"].iloc[0]))


# ============ Fig 1: structural paths, Renter vs Owner ============
paths = [
    ("TP~SC", "TP ← SC"), ("TP~PA", "TP ← PA"), ("TP~FE", "TP ← FE"),
    ("CP~SC", "CP ← SC"), ("CP~PA", "CP ← PA"), ("CP~FE", "CP ← FE"),
    ("SP~FE", "SP ← FE"),
    ("INS~TP", "INS ← TP"), ("INS~CP", "INS ← CP"), ("INS~SP", "INS ← SP"),
]
wald_p = {  # cross-group Wald difference p (path_hypothesis_check_tenure.txt)
    "TP~SC": 0.735, "CP~SC": 0.315, "TP~PA": 0.433, "CP~PA": 0.564,
    "TP~FE": 0.349, "CP~FE": 0.630, "SP~FE": 0.594, "INS~TP": 0.234,
    "INS~CP": 0.359, "INS~SP": 0.990,
}
labels = [lbl for _, lbl in paths]
y = np.arange(len(paths))
r_b = [beta("RENTER", p)[0] for p, _ in paths]
o_b = [beta("OWNER", p)[0] for p, _ in paths]
r_p = [beta("RENTER", p)[1] for p, _ in paths]
o_p = [beta("OWNER", p)[1] for p, _ in paths]

fig, ax = plt.subplots(figsize=(9.2, 6.6))
h = 0.38
ax.barh(y + h / 2, r_b, height=h, color="#2c7fb8", label="Renter (n=354)")
ax.barh(y - h / 2, o_b, height=h, color="#d95f0e", label="Owner (n=557)")
for i, (p, _) in enumerate(paths):
    for b, pv, yy, col in [(r_b[i], r_p[i], y[i] + h / 2, "#1a4f72"),
                           (o_b[i], o_p[i], y[i] - h / 2, "#8a3d09")]:
        if pv < 0.05:
            off = 0.012 if b >= 0 else -0.012
            ax.text(b + off, yy, "*", va="center",
                    ha="left" if b >= 0 else "right",
                    color=col, fontweight="bold", fontsize=12)
    ax.text(0.50, y[i], f"Δ p={wald_p[p]:.2f}", va="center",
            ha="left", fontsize=8, color="dimgray")
ax.set_yticks(y)
ax.set_yticklabels(labels)
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("Standardized coefficient (β)")
ax.set_xlim(-0.45, 0.62)
ax.invert_yaxis()
ax.legend(loc="lower right")
ax.set_title("Structural model is invariant across tenure\n"
             "every cross-group Wald difference n.s. (Δp ≥ 0.23)   "
             "* = path significant p<.05")
plt.tight_layout()
fig.savefig(os.path.join(OUT, "fig1_tenure_structural.png"), dpi=150)
plt.close(fig)

# ============ Fig 2: level gaps + CFA reliability ============
fig, (axL, axR) = plt.subplots(1, 2, figsize=(11, 4.8))
lvl = [("SC~MG_dummy", "SC\n(social capital)"),
       ("PA~MG_dummy", "PA\n(place attach.)"),
       ("FE~MG_dummy", "FE\n(flood exp.)")]
lvl_b = [beta("POOLED", p)[0] for p, _ in lvl]
lvl_p = [beta("POOLED", p)[1] for p, _ in lvl]
xpos = np.arange(len(lvl))
colors = ["#2c7fb8" if pv < 0.05 else "#bdbdbd" for pv in lvl_p]
axL.bar(xpos, lvl_b, color=colors, width=0.55)
for i, b in enumerate(lvl_b):
    mark = f"{b:+.2f}" + ("*" if lvl_p[i] < 0.05 else " n.s.")
    axL.text(xpos[i], b - 0.006, mark, ha="center", va="top", fontsize=9)
axL.axhline(0, color="black", lw=0.8)
axL.set_xticks(xpos)
axL.set_xticklabels([l for _, l in lvl])
axL.set_ylabel("Renter − Owner  (standardized)")
axL.set_title("Level differences: renters start lower on\n"
              "social capital & place attachment")
axL.set_ylim(-0.16, 0.04)

cons = ["SC", "PA", "TP", "CP", "SP"]
alpha_r = [0.891, 0.903, 0.890, 0.803, 0.824]
alpha_o = [0.878, 0.891, 0.881, 0.727, 0.791]
xc = np.arange(len(cons))
w = 0.38
axR.bar(xc - w / 2, alpha_r, w, color="#2c7fb8", label="Renter")
axR.bar(xc + w / 2, alpha_o, w, color="#d95f0e", label="Owner")
axR.axhline(0.7, color="green", ls="--", lw=1, label="α = .70")
axR.set_xticks(xc)
axR.set_xticklabels(cons)
axR.set_ylim(0.5, 1.0)
axR.set_ylabel("Cronbach's α")
axR.set_title("Reliable in both groups\n(CFI: R .945 / O .917;  RMSEA: R .056 / O .064)")
axR.legend(loc="lower right", fontsize=8)
plt.tight_layout()
fig.savefig(os.path.join(OUT, "fig2_tenure_levels_cfa.png"), dpi=150)
plt.close(fig)

# ============ Fig 3: cross-model SD-ratio (LLM performance) ============
models = ["qwen2.5:7b", "gemma3:4b", "gemma3:12b", "gemma4:e2b", "gemma4:e4b"]
sd = {
    "qwen2.5:7b": [0.55, 0.52, 0.56, 0.43, 0.25],
    "gemma3:4b":  [0.50, 0.46, 0.26, 0.29, 0.40],
    "gemma3:12b": [0.44, 0.42, 0.68, 0.70, 0.36],
    "gemma4:e2b": [0.40, 0.51, 0.59, 0.35, 0.52],
    "gemma4:e4b": [0.87, 0.45, 0.72, 0.52, 0.36],
}
xc = np.arange(len(cons))
w = 0.15
fig, ax = plt.subplots(figsize=(10, 5.4))
palette = ["#7fcdbb", "#41b6c4", "#1d91c0", "#225ea8", "#e31a1c"]
for j, m in enumerate(models):
    ax.bar(xc + (j - 2) * w, sd[m], w, label=m, color=palette[j])
ax.axhspan(0.6, 0.8, color="green", alpha=0.10)
ax.axhline(1.0, color="black", ls="--", lw=1)
ax.text(4.30, 1.0, " human = 1.0", va="center", fontsize=8)
ax.text(4.30, 0.70, " target\n 0.6–0.8", va="center", fontsize=8, color="green")
ax.set_xticks(xc)
ax.set_xticklabels(cons)
ax.set_ylabel("SD ratio  (LLM SD / survey SD)")
ax.set_ylim(0, 1.06)
ax.set_title("Between-household variance recovery by model (higher = less compression)\n"
             "gemma4:e4b recovers the most, esp. social capital (SC=0.87); all models still compress")
ax.legend(ncol=5, loc="upper center", fontsize=8, bbox_to_anchor=(0.5, -0.09))
plt.tight_layout()
fig.savefig(os.path.join(OUT, "fig3_model_sd.png"), dpi=150)
plt.close(fig)

print("saved 3 figures to", OUT)
