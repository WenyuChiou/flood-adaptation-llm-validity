# =============================================================
# alignment_metrics.py
# Section 3.4 — Behavioral Alignment Metrics.
#
# Operates on the K structural path coefficients (H1..H13) produced by
# sem_analysis.py and written to outputs/sem_paths_<label>.csv. Computes:
#   3.4.1 PLAC — Path-Level Alignment Coefficient  (per path; Figure 3)
#   3.4.2 GDA  — Group-Differentiation Alignment   (per path; Figure 4)
#   3.4.3 EBS  — Equity Blind Spot Score           (+ Wilcoxon; Figure 5)
#   3.4.4 BAS  — Behavioral Alignment Score        (full / MG / NMG; Table 2)
#
# Usage:
#   python alignment_metrics.py --survey outputs/sem_paths_survey.csv \
#                               --llm    outputs/sem_paths_gemma3-4b.csv \
#                               --label  gemma3-4b
#   # optional: --raw to use raw (unstandardized) betas; --no-figures
# =============================================================

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root on sys.path (config / run_elicitation live there)
import os
import argparse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                      # headless / file output
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon, pearsonr

import config
from sem_analysis import PATH_ORDER, PATH_LABELS

SIG = 0.05                                  # significance threshold for PLAC
EPS = 1e-9


# =============================================================
# Coefficient access
# =============================================================
def load_betas(paths_csv, beta_col="est_std"):
    """
    Return nested dict: {group: {path: {"beta": float, "p": float}}} for the
    structural paths only. group in {POOLED, MG, NMG}.
    """
    df = pd.read_csv(paths_csv)
    if "kind" in df.columns:
        df = df[df["kind"] == "structural"]
    out = {}
    for _, r in df.iterrows():
        out.setdefault(r["group"], {})[r["path"]] = {
            "beta": float(r[beta_col]) if pd.notna(r[beta_col]) else np.nan,
            "p": float(r["p_value"]) if pd.notna(r["p_value"]) else np.nan,
        }
    return out


def _vec(betas, group, field="beta"):
    """Ordered K-vector for a group, aligned to PATH_ORDER (NaN if missing)."""
    g = betas.get(group, {})
    return np.array([g.get(p, {}).get(field, np.nan) for p in PATH_ORDER])


def _check_paths(betas, source_name):
    missing = {}
    for group in ("POOLED", "MG", "NMG"):
        g = betas.get(group, {})
        miss = [p for p in PATH_ORDER if p not in g]
        if miss:
            missing[group] = miss
    if missing:
        print(f"  [warn] {source_name}: paths absent from fitted model "
              f"(will be NaN): {missing}")


# =============================================================
# 3.4.1  PLAC — Path-Level Alignment Coefficient (full sample)
# =============================================================
def compute_plac(survey, llm):
    bS, pS = _vec(survey, "POOLED"), _vec(survey, "POOLED", "p")
    bL, pL = _vec(llm, "POOLED"), _vec(llm, "POOLED", "p")
    rows = []
    for k, path in enumerate(PATH_ORDER):
        s, l = bS[k], bL[k]
        both_nonsig = (pS[k] > SIG) and (pL[k] > SIG) \
            if (np.isfinite(pS[k]) and np.isfinite(pL[k])) else False

        if both_nonsig:
            c_k = 1                                   # forced per 3.4.1
        else:
            c_k = int(np.sign(s) == np.sign(l))

        # magnitude = ratio of smaller to larger |beta|, in [0, 1]
        if not (np.isfinite(s) and np.isfinite(l)):
            mag = np.nan
        elif abs(s) < EPS and abs(l) < EPS:
            mag = 1.0                                 # both ~0 -> ratio -> 1
        elif abs(s) < EPS or abs(l) < EPS:
            mag = 0.0
        else:
            r = abs(l) / abs(s)
            mag = min(r, 1.0 / r)

        plac = c_k * mag if np.isfinite(mag) else np.nan
        rows.append({
            "H": PATH_LABELS[path], "path": path,
            "beta_survey": s, "beta_llm": l,
            "p_survey": pS[k], "p_llm": pL[k],
            "C_k": c_k, "magnitude": mag, "PLAC": plac,
        })
    return pd.DataFrame(rows)


# =============================================================
# 3.4.2  GDA — Group-Differentiation Alignment
# =============================================================
def compute_gda(survey, llm):
    sMG, sNMG = _vec(survey, "MG"), _vec(survey, "NMG")
    lMG, lNMG = _vec(llm, "MG"), _vec(llm, "NMG")
    rows = []
    for k, path in enumerate(PATH_ORDER):
        s_diff = sNMG[k] - sMG[k]
        l_diff = lNMG[k] - lMG[k]
        if np.isfinite(s_diff) and np.isfinite(l_diff):
            gda = int(np.sign(l_diff) == np.sign(s_diff))
        else:
            gda = np.nan
        rows.append({
            "H": PATH_LABELS[path], "path": path,
            "survey_diff_NMG_minus_MG": s_diff,
            "llm_diff_NMG_minus_MG": l_diff,
            "GDA": gda,
        })
    df = pd.DataFrame(rows)
    gda_mean = df["GDA"].mean(skipna=True)
    return df, gda_mean


# =============================================================
# 3.4.3  EBS — Equity Blind Spot Score
# =============================================================
def compute_ebs(survey, llm):
    sMG, sNMG = _vec(survey, "MG"), _vec(survey, "NMG")
    lMG = _vec(llm, "MG")
    rows = []
    for k, path in enumerate(PATH_ORDER):
        d_correct = abs(lMG[k] - sMG[k])
        d_blind = abs(lMG[k] - sNMG[k])
        if np.isfinite(d_correct) and np.isfinite(d_blind):
            blind = int(d_blind < d_correct)
        else:
            blind = np.nan
        rows.append({
            "H": PATH_LABELS[path], "path": path,
            "beta_llm_MG": lMG[k], "beta_survey_MG": sMG[k],
            "beta_survey_NMG": sNMG[k],
            "d_correct": d_correct, "d_blind": d_blind,
            "blind_spot": blind,
        })
    df = pd.DataFrame(rows)
    valid = df.dropna(subset=["blind_spot"])
    ebs_pct = 100.0 * valid["blind_spot"].mean() if len(valid) else np.nan

    # Wilcoxon signed-rank on (d_correct - d_blind); H0: equidistant.
    diffs = (valid["d_correct"] - valid["d_blind"]).to_numpy()
    nonzero = diffs[np.abs(diffs) > EPS]
    if len(nonzero) >= 1:
        try:
            stat, pval = wilcoxon(nonzero)
        except ValueError:
            stat, pval = np.nan, np.nan
    else:
        stat, pval = np.nan, np.nan
    return df, ebs_pct, stat, pval


# =============================================================
# 3.4.4  BAS — Behavioral Alignment Score
# =============================================================
def _pearson(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 2 or np.std(a[m]) < EPS or np.std(b[m]) < EPS:
        return np.nan, np.nan, int(m.sum())
    r, p = pearsonr(a[m], b[m])
    return r, p, int(m.sum())


def compute_bas(survey, llm, label):
    rows = []
    for group, gname in [("POOLED", "full"), ("MG", "MG"), ("NMG", "NMG")]:
        r, p, n = _pearson(_vec(survey, group), _vec(llm, group))
        rows.append({"label": label, "scope": gname,
                     "BAS_pearson_r": r, "p_value": p, "n_paths": n})
    return pd.DataFrame(rows)


# =============================================================
# FIGURES
# =============================================================
def _heatmap(values, labels, title, cbar_label, out_path,
             vmin, vmax, cmap, fmt="{:.2f}"):
    n = len(values)
    fig, ax = plt.subplots(figsize=(3.2, max(3.5, 0.42 * n)))
    arr = np.array(values, dtype=float).reshape(-1, 1)
    im = ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_yticks(range(n))
    ax.set_yticks(range(n))
    ax.set_yticklabels(labels)
    ax.set_xticks([])
    ax.set_title(title)
    for i, v in enumerate(values):
        txt = "n/a" if not np.isfinite(v) else fmt.format(v)
        ax.text(0, i, txt, ha="center", va="center",
                color="black", fontsize=8)
    fig.colorbar(im, ax=ax, label=cbar_label, fraction=0.08, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  saved -> {out_path}")


def figure_plac(plac_df, label, out_dir):
    rowlabels = [f"{h}: {p}" for h, p in zip(plac_df["H"], plac_df["path"])]
    _heatmap(plac_df["PLAC"].tolist(), rowlabels,
             f"PLAC (full sample) — {label}", "PLAC",
             os.path.join(out_dir, f"fig3_plac_{label}.png"),
             vmin=0, vmax=1, cmap="RdYlGn")


def figure_gda(gda_df, gda_mean, label, out_dir):
    rowlabels = [f"{h}: {p}" for h, p in zip(gda_df["H"], gda_df["path"])]
    _heatmap(gda_df["GDA"].tolist(), rowlabels,
             f"GDA (mean={gda_mean:.2f}) — {label}", "GDA (0/1)",
             os.path.join(out_dir, f"fig4_gda_{label}.png"),
             vmin=0, vmax=1, cmap="RdYlGn", fmt="{:.0f}")


def figure_ebs(ebs_df, ebs_pct, label, out_dir):
    fig, ax = plt.subplots(figsize=(5.2, 5.0))
    x_mg = ebs_df["beta_survey_MG"].to_numpy()
    x_nmg = ebs_df["beta_survey_NMG"].to_numpy()
    y = ebs_df["beta_llm_MG"].to_numpy()

    ax.scatter(x_mg, y, c="#2c7fb8", label="vs survey-MG (target)",
               s=45, edgecolor="k", linewidth=0.4, zorder=3)
    ax.scatter(x_nmg, y, c="#d95f0e", label="vs survey-NMG (blind)",
               s=45, marker="^", edgecolor="k", linewidth=0.4, zorder=3)
    for k in range(len(ebs_df)):                # connect the paired points
        ax.plot([x_mg[k], x_nmg[k]], [y[k], y[k]], color="gray",
                lw=0.6, alpha=0.6, zorder=1)

    allv = np.concatenate([x_mg, x_nmg, y])
    allv = allv[np.isfinite(allv)]
    lo, hi = (allv.min(), allv.max()) if len(allv) else (-1, 1)
    pad = 0.1 * (hi - lo + EPS)
    lims = [lo - pad, hi + pad]
    ax.plot(lims, lims, "k--", lw=1, label="45° (LLM-MG = survey)", zorder=2)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Survey path coefficient (MG / NMG)")
    ax.set_ylabel("LLM-MG path coefficient")
    ax.set_title(f"Equity Blind Spot — {label}\nEBS = {ebs_pct:.0f}% "
                 f"of paths closer to survey-NMG")
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    out_path = os.path.join(out_dir, f"fig5_ebs_{label}.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  saved -> {out_path}")


# =============================================================
# CLI
# =============================================================
def run(survey_csv, llm_csv, label, beta_col="est_std", make_figs=True):
    out_dir = config.OUTPUT_DIR
    os.makedirs(out_dir, exist_ok=True)

    survey = load_betas(survey_csv, beta_col)
    llm = load_betas(llm_csv, beta_col)
    _check_paths(survey, "survey")
    _check_paths(llm, "llm")

    # 3.4.1 PLAC
    plac_df = compute_plac(survey, llm)
    plac_df.to_csv(os.path.join(out_dir, f"plac_{label}.csv"), index=False)

    # 3.4.2 GDA
    gda_df, gda_mean = compute_gda(survey, llm)
    gda_df.to_csv(os.path.join(out_dir, f"gda_{label}.csv"), index=False)

    # 3.4.3 EBS
    ebs_df, ebs_pct, w_stat, w_p = compute_ebs(survey, llm)
    ebs_df.to_csv(os.path.join(out_dir, f"ebs_{label}.csv"), index=False)

    # 3.4.4 BAS
    bas_df = compute_bas(survey, llm, label)
    bas_df.to_csv(os.path.join(out_dir, f"bas_{label}.csv"), index=False)

    # Figures 3-5
    if make_figs:
        figure_plac(plac_df, label, out_dir)
        figure_gda(gda_df, gda_mean, label, out_dir)
        figure_ebs(ebs_df, ebs_pct, label, out_dir)

    # Console summary
    print(f"\n===== Section 3.4 Alignment Metrics - {label} "
          f"(K={len(PATH_ORDER)} paths, beta={beta_col}) =====")
    print("\n[3.4.1] PLAC (full sample):")
    print(plac_df[["H", "path", "C_k", "magnitude", "PLAC"]]
          .to_string(index=False))
    print(f"    PLAC mean = {plac_df['PLAC'].mean(skipna=True):.3f}")
    print("\n[3.4.2] GDA:")
    print(gda_df[["H", "path", "survey_diff_NMG_minus_MG",
                  "llm_diff_NMG_minus_MG", "GDA"]].to_string(index=False))
    print(f"    GDA_mean = {gda_mean:.3f}")
    print(f"\n[3.4.3] EBS = {ebs_pct:.1f}%  "
          f"(>50% => systematic equity blind spot)")
    print(f"    Wilcoxon signed-rank on (d_correct - d_blind): "
          f"stat={w_stat}, p={w_p}")
    print("\n[3.4.4] BAS (Pearson r of LLM vs survey path vectors):")
    print(bas_df.to_string(index=False))

    return {"plac": plac_df, "gda": (gda_df, gda_mean),
            "ebs": (ebs_df, ebs_pct, w_stat, w_p), "bas": bas_df}


def main():
    ap = argparse.ArgumentParser(description="Section 3.4 alignment metrics")
    ap.add_argument("--survey", required=True, help="sem_paths_survey.csv")
    ap.add_argument("--llm", required=True, help="sem_paths_<model>.csv")
    ap.add_argument("--label", default="llm", help="output tag (e.g. gemma3-4b)")
    ap.add_argument("--raw", action="store_true",
                    help="use raw (unstandardized) betas instead of standardized")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()
    run(args.survey, args.llm, args.label,
        beta_col="est_raw" if args.raw else "est_std",
        make_figs=not args.no_figures)


if __name__ == "__main__":
    main()
