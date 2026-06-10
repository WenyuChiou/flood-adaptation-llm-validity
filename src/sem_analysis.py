# =============================================================
# sem_analysis.py
# Module 3.4 support: fit the (multi-group) SEM on either the
# empirical survey data or an LLM-generated dataset, export
# standardized path coefficients, and compute LLM-vs-survey
# alignment metrics.
#
# Backend: semopy (lavaan-style syntax). Multi-group is handled by
# fitting the model on each group subset (MG, NMG) plus a POOLED fit,
# which is the cleanest way to compare path coefficients across groups
# and across data sources.
#
# Typical workflow:
#   # 1. survey baseline (empirical path coefficients)
#   python sem_analysis.py --survey
#   # 2. one LLM dataset
#   python sem_analysis.py --data outputs/llm_sem_data_gemma3-4b.csv --label gemma3-4b
#   # 3. alignment of the two coefficient tables
#   python sem_analysis.py --align outputs/sem_paths_survey.csv \
#                                  outputs/sem_paths_gemma3-4b.csv --label gemma3-4b
# =============================================================

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root on sys.path (config / run_elicitation live there)
import os
import argparse

import numpy as np
import pandas as pd
from semopy import Model

import config


# =============================================================
# HYPOTHESIZED STRUCTURAL MODEL (H1–H13, from Hypothesis.docx)
# =============================================================
# A SINGLE source of truth: the ordered list of K=13 hypothesized paths,
# driving BOTH the SEM specification and the Section-3.4 metric vectors.
#
# Each entry: ("H#", endogenous_LHS, predictor_RHS).
#   H1–H3  : Group (MG_dummy) -> SC / PA / FE   [group main effect]
#   H4–H10 : SC / PA / FE -> TP / CP / SP        [appraisal antecedents]
#   H11–H13: TP / CP / SP -> INS (flood insurance) [behavioural outcome]
#
# GROUP_PREDICTOR paths (rval == MG_dummy) are special: they are estimable
# only in the POOLED model. In the per-group MG/NMG fits they are instead
# represented by each construct's standardized group mean (see fit_sem),
# per the "multigroup + latent means" decision.
GROUP_PREDICTOR = "MG_dummy"
INSURANCE = "INS"          # observed outcome (survey Q27 / LLM action_insurance)

HYPOTHESES = [
    ("H1",  "SC", GROUP_PREDICTOR),
    ("H2",  "PA", GROUP_PREDICTOR),
    ("H3",  "FE", GROUP_PREDICTOR),
    ("H4",  "TP", "SC"),
    ("H5",  "CP", "SC"),
    ("H6",  "TP", "PA"),
    ("H7",  "CP", "PA"),
    ("H8",  "TP", "FE"),
    ("H9",  "CP", "FE"),
    ("H10", "SP", "FE"),
    ("H11", INSURANCE, "TP"),
    ("H12", INSURANCE, "CP"),
    ("H13", INSURANCE, "SP"),
]

# Latent constructs that need a measurement model (have items in config).
LATENTS = ["SC", "PA", "TP", "CP", "SP"]

# Ordered K paths ("SC~MG_dummy", ...) and a path -> "H#" label map.
PATH_ORDER = [f"{lhs}~{rhs}" for _h, lhs, rhs in HYPOTHESES]
PATH_LABELS = {f"{lhs}~{rhs}": h for h, lhs, rhs in HYPOTHESES}

# Paths whose predictor is the group dummy (estimable in POOLED only).
GROUP_PATHS = [f"{lhs}~{rhs}" for _h, lhs, rhs in HYPOTHESES
               if rhs == GROUP_PREDICTOR]
# Constructs whose group mean stands in for the H1–H3 coefficient per group.
GROUP_MEAN_CONSTRUCTS = {lhs: f"{lhs}~{rhs}" for _h, lhs, rhs in HYPOTHESES
                         if rhs == GROUP_PREDICTOR}


def _endogenous():
    """LHS names of the hypothesized structural paths."""
    return {lhs for _h, lhs, _rhs in HYPOTHESES}


def build_measurement_desc():
    lines = []
    for lat in LATENTS:
        items = " + ".join(config.CONSTRUCT_ITEMS[lat])
        lines.append(f"{lat} =~ {items}")
    return "\n".join(lines)


def build_structural_desc(include_group_paths=True):
    """
    Group hypotheses by LHS into 'TP ~ SC + PA + ...' lines.
    When include_group_paths=False (per-group MG/NMG fits), drop the
    MG_dummy -> X paths, which are not estimable within a single group.
    """
    by_lhs = {}
    for _h, lhs, rhs in HYPOTHESES:
        if not include_group_paths and rhs == GROUP_PREDICTOR:
            continue
        by_lhs.setdefault(lhs, []).append(rhs)
    return "\n".join(f"{lhs} ~ {' + '.join(rhs)}" for lhs, rhs in by_lhs.items())


def build_desc(include_group_paths=True):
    return (build_measurement_desc() + "\n"
            + build_structural_desc(include_group_paths))


def _construct_composite(df, construct):
    """Row-wise mean of a construct's items (or the FE/INS column itself)."""
    if construct in config.CONSTRUCT_ITEMS:
        cols = [c for c in config.CONSTRUCT_ITEMS[construct] if c in df.columns]
        return df[cols].mean(axis=1)
    return df[construct]            # FE / INS already single columns


# =============================================================
# DATA LOADERS
# =============================================================
def _used_item_columns():
    cols = []
    for lat in LATENTS:
        cols += config.CONSTRUCT_ITEMS[lat]
    return cols


def build_survey_dataset(path=config.SURVEY_CSV, grouping="mgnmg"):
    """
    Build the empirical SEM dataset from the raw survey CSV: numeric item
    columns + FE (1=experienced, 0=not) + INS (Q27 insurance intention) +
    group + MG_dummy.

    grouping:
      "mgnmg"  (default) — group = MG/NMG from config.GROUP_COLUMN; MG_dummy
                 = (group=="MG").  Byte-for-byte identical to the original.
      "tenure" — PARALLEL analysis. group = RENTER/OWNER from Q5
                 (config.tenure_group: 1->RENTER, {2,3}->OWNER, 4/NaN dropped),
                 and the H1-H3 group dummy column (still named GROUP_PREDICTOR
                 == "MG_dummy" so the model spec + downstream readers are
                 unchanged) is REPOINTED to a RENTER indicator (renter=1).
                 Leaving the dummy constant collapses the POOLED fit.
    """
    df = pd.read_csv(path, dtype=str).iloc[1:].reset_index(drop=True)
    cols = _used_item_columns()
    out = df[cols].apply(pd.to_numeric, errors="coerce")
    # FE: survey Q14 coded 2=Yes(flooded), 1=No -> 1 / 0. VERIFIED against the
    # published SM + skip-logic (only Q14==2 answered the flood follow-ups);
    # the old (fe == YESNO_YES==1) coding was INVERTED. Use config.FE_YES.
    fe = pd.to_numeric(df[config.FE_COLUMN], errors="coerce")
    out["FE"] = (fe == config.FE_YES).astype(float)
    # INS: H11-H13 outcome = survey Q27 purchase intention (1-5)
    out[INSURANCE] = pd.to_numeric(df[config.INSURANCE_SURVEY_COL], errors="coerce")
    if grouping == "tenure":
        # RENTER/OWNER from Q5; drop 4 ("other") + NaN. The H1-H3 dummy
        # (GROUP_PREDICTOR column) is repointed to renter=1 (CRITICAL: a
        # constant dummy makes the POOLED fit singular).
        out["group"] = config.tenure_group(df[config.TENURE_COLUMN]).values
        # Drop non-{RENTER,OWNER} rows (Q5==4 / blanks) FIRST so the dummy is
        # computed only on retained rows (avoids an NA->int cast on dropped rows).
        out = out[out["group"].isin(config.TENURE_GROUPS)].reset_index(drop=True)
        out[GROUP_PREDICTOR] = (out["group"] == config.TENURE_DUMMY_GROUP).astype(int)
    else:
        grp = pd.to_numeric(df[config.GROUP_COLUMN], errors="coerce")
        out["group"] = np.where(grp == config.MG_VALUE, "MG", "NMG")
        out["MG_dummy"] = (out["group"] == "MG").astype(int)
    return out.dropna(subset=cols + ["FE", INSURANCE]).reset_index(drop=True)


def load_llm_dataset(path):
    """LLM SEM dataset; map the action_insurance intention to INS."""
    df = pd.read_csv(path)
    if INSURANCE not in df.columns and config.INSURANCE_LLM_COL in df.columns:
        df[INSURANCE] = df[config.INSURANCE_LLM_COL]
    return df


# =============================================================
# SEM FITTING
# =============================================================
def _guard_degeneracy(rows, label, group):
    """Warn on out-of-bounds / Heywood signals so they cannot ship silently:
    a structural |std beta| > 1 (collinearity/suppression -> interpret SIGN only),
    a loading ~ 1.0, or a residual variance <= 0 (near-single-indicator factor /
    improper solution). These passed silently before (e.g. AI NMG Q25_9~SP loading
    0.99999, CP~SC std +1.02), contaminating any path on that construct."""
    flags = []
    for r in rows:
        es, raw = r["est_std"], r["est_raw"]
        if r["kind"] == "structural" and pd.notna(es) and abs(es) > 1.0:
            flags.append(f"|std b|>1 {r['path']}={es:+.2f} (collinearity/suppression; SIGN only)")
        elif r["kind"] == "loading" and pd.notna(es) and abs(es) > 0.99:
            flags.append(f"loading~1 {r['path']}={es:.3f} (near-single-indicator factor)")
        elif r["kind"] == "variance" and r["lval"] == r["rval"] and pd.notna(raw) and raw <= 1e-6:
            flags.append(f"resid var<=0 {r['path']}={raw:.1e} (Heywood/improper)")
    if flags:
        print(f"  [HEYWOOD/OOB] {label}/{group}: " + " | ".join(flags))


def _standardized_paths(model, label, group, n):
    """Extract standardized structural regressions (op '~') as tidy rows."""
    ins = model.inspect(std_est=True)
    # semopy column names vary slightly by version; locate the std column.
    std_col = next((c for c in ins.columns
                    if c.lower().startswith("est. std") or c.lower() == "est_std"),
                   None)
    p_col = next((c for c in ins.columns if c.lower().startswith("p-value")), None)

    def _num(val):
        v = pd.to_numeric(val, errors="coerce")   # '-' / '' -> NaN
        return float(v) if pd.notna(v) else np.nan

    endo = _endogenous()
    rows = []
    for _, r in ins[ins["op"] == "~"].iterrows():
        # semopy reports both structural regressions and measurement
        # loadings with op '~'; classify by whether the LHS is an
        # endogenous construct (structural) or an item (loading).
        kind = "structural" if r["lval"] in endo else "loading"
        rows.append({
            "label": label,
            "group": group,
            "kind": kind,
            "lval": r["lval"],
            "rval": r["rval"],
            "path": f"{r['lval']}~{r['rval']}",
            "est_std": _num(r[std_col]) if std_col else np.nan,
            "est_raw": _num(r["Estimate"]),
            "p_value": _num(r[p_col]) if p_col else np.nan,
            "n": n,
        })
    # variances (op '~~') exported as kind="variance" so a near-zero / negative residual
    # variance (Heywood) is auditable. Downstream filters on structural/loading ignore these.
    for _, r in ins[ins["op"] == "~~"].iterrows():
        rows.append({
            "label": label, "group": group, "kind": "variance",
            "lval": r["lval"], "rval": r["rval"], "path": f"{r['lval']}~~{r['rval']}",
            "est_std": _num(r[std_col]) if std_col else np.nan,
            "est_raw": _num(r["Estimate"]),
            "p_value": _num(r[p_col]) if p_col else np.nan, "n": n,
        })
    _guard_degeneracy(rows, label, group)
    return rows


def _group_mean_rows(df, full_df, label, group, n):
    """
    H1-H3 stand-ins for a single group: each construct's group mean on a
    scale standardized over the POOLED sample, so these values sit on the
    same footing as the standardized path coefficients (decision:
    "multigroup + latent means").
    """
    rows = []
    for construct, path in GROUP_MEAN_CONSTRUCTS.items():
        comp_full = _construct_composite(full_df, construct)
        mu, sd = comp_full.mean(), comp_full.std(ddof=0)
        comp_grp = _construct_composite(df, construct)
        z_mean = float(((comp_grp - mu) / sd).mean()) if sd > 1e-9 else np.nan
        rows.append({
            "label": label, "group": group, "kind": "structural",
            "lval": construct, "rval": GROUP_PREDICTOR, "path": path,
            "est_std": z_mean, "est_raw": float(comp_grp.mean()),
            "p_value": np.nan, "n": n,
        })
    return rows


def fit_sem(df, label, groups=None):
    """
    Multi-group SEM:
      - POOLED : full 13-path model incl. MG_dummy -> SC/PA/FE (H1-H3).
      - MG/NMG : H4-H13 estimated per group; H1-H3 represented by each
                 construct's standardized group mean.
    Returns a tidy DataFrame of standardized structural path coefficients.

    groups: the per-group subset labels to fit (default config.GROUPS, i.e.
    ["MG","NMG"]). Pass ["RENTER","OWNER"] for the tenure parallel. The
    POOLED fit is always added first and uses GROUP_PREDICTOR (the H1-H3
    dummy) regardless of grouping.
    """
    if groups is None:
        groups = config.GROUPS
    item_cols = _used_item_columns() + ["FE", INSURANCE]
    present = [c for c in item_cols if c in df.columns]

    # Data-quality guard: near-constant items make the covariance matrix
    # singular and silently collapse latent regressions to 0 (NaN SEs).
    near_const = [c for c in present if df[c].std(ddof=0) < 1e-6]
    if near_const:
        print(f"  [warn] {label}: zero-variance items {near_const} -> the SEM "
              f"will be degenerate. The LLM gave identical ratings across all "
              f"profiles for these items (insufficient between-profile variance).")

    all_rows = []
    subsets = [("POOLED", df)] + [(g, df[df["group"] == g]) for g in groups]

    for gname, sub in subsets:
        is_pooled = (gname == "POOLED")
        fit_cols = present + ([GROUP_PREDICTOR] if is_pooled else [])
        sub = sub.dropna(subset=present)
        if len(sub) < 30:
            print(f"  [skip] {label}/{gname}: only {len(sub)} rows (<30)")
            continue

        desc = build_desc(include_group_paths=is_pooled)
        model = Model(desc)
        try:
            model.fit(sub[fit_cols])
        except Exception as e:                       # noqa: BLE001 - report & continue
            print(f"  [error] {label}/{gname} fit failed: {e}")
            continue
        rows = _standardized_paths(model, label, gname, len(sub))
        # All-NaN guard: a fit that "succeeds" but returns all-NaN structural
        # std estimates (near-singular covariance) must not be written as data
        # (would read downstream as missing rows, not a broken fit).
        _sstd = [r["est_std"] for r in rows if r["kind"] == "structural"]
        if _sstd and all(v != v for v in _sstd):            # v != v is True only for NaN
            print(f"  [error] {label}/{gname}: all structural std estimates NaN "
                  f"-> skipping (not trustworthy).")
            continue
        # Degeneracy check: structural estimates exactly 0 with no SEs.
        struct = [r for r in rows if r["kind"] == "structural"
                  and r["rval"] != GROUP_PREDICTOR]
        n_zero = sum(1 for r in struct if abs(r["est_raw"]) < 1e-9)
        if struct and n_zero >= max(1, len(struct) // 2):
            print(f"  [warn] {label}/{gname}: {n_zero}/{len(struct)} structural "
                  f"paths collapsed to 0 -> degenerate fit; coefficients are "
                  f"NOT trustworthy (likely low latent variance).")
        # For MG/NMG, append the H1-H3 group-mean stand-ins.
        if not is_pooled:
            rows += _group_mean_rows(sub, df, label, gname, len(sub))
        all_rows.extend(rows)
        n_struct = sum(1 for r in rows if r["kind"] == "structural")
        print(f"  [fit] {label}/{gname}: n={len(sub)}, "
              f"{n_struct} structural paths")

    return pd.DataFrame(all_rows)


# =============================================================
# CLI  (SEM fitting only; Section-3.4 metrics live in
#       alignment_metrics.py, which consumes the sem_paths_*.csv files)
# =============================================================
def _save(df, path):
    df.to_csv(path, index=False)
    print(f"  saved -> {path}")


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
