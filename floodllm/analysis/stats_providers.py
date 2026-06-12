"""Shared statistics for paper figures and text tables.

The functions in this module are extracted from the figure scripts. Keep the
SEM specifications, path order, bootstrap seed, and formatting inputs aligned
with those figures: reproducibility tests pin the resulting numbers.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from floodllm import config
from floodllm.datasets import build_survey_dataset, load_llm_dataset
from floodllm.paths import ARMS
from floodllm.reliability import alpha_for_construct
from floodllm.sem import INSURANCE


CONS = ["SC", "PA", "TP", "CP", "SP"]
CONSTRUCT_FULL = {
    "SC": "social capital",
    "PA": "place attachment",
    "TP": "threat perception",
    "CP": "coping perception",
    "SP": "stakeholder perception",
    "INS": "insurance intention",
    "FE": "flood experience",
}
LEVEL_NAME_MAP = {
    "fiwg12b": "gemma4:12b",
    "fiwg12bD3": "gemma4:12b",
    "fiwllama": "llama3.1:8b",
    "fiwe4b": "gemma4:e4b",
    "fiwolmo": "olmo2:7b",
    "fiwq38": "qwen3:8b",
    "fiwq35": "qwen3.5:4b",
    "fiwg12bD3nt": "gemma4:12b, score-only",
}
EQUITY_NAME_MAP = {
    "fiwg12bD3nt": "gemma4:12b, score-only",
    "fiwg12bD3": "gemma4:12b",
}
INCOH_THRESH = 0.60

FI = INSURANCE
STRUCTURE_ITEMS = {c: config.CONSTRUCT_ITEMS[c] for c in CONS}
STRUCTURE_DESC = "\n".join(f"{c} =~ {' + '.join(STRUCTURE_ITEMS[c])}" for c in CONS) + f"""
TP ~ SC + PA
CP ~ SC + PA
SP ~ SC + PA
{FI} ~ TP + CP + SP"""
STRUCTURE_PATHS = [
    ("SC", "TP"),
    ("PA", "TP"),
    ("SC", "CP"),
    ("PA", "CP"),
    ("SC", "SP"),
    ("PA", "SP"),
    ("TP", FI),
    ("CP", FI),
    ("SP", FI),
]
STRUCTURE_PNUM = {path: i + 1 for i, path in enumerate(STRUCTURE_PATHS)}
STRUCTURE_LAB = {FI: "FI"}

EQUITY_PATHS = [
    ("TP~SC", "social capital -> TP"),
    ("TP~PA", "place attachment -> TP"),
    ("CP~SC", "social capital -> CP"),
    ("CP~PA", "place attachment -> CP"),
    ("SP~SC", "social capital -> SP"),
    ("SP~PA", "place attachment -> SP"),
    (f"{FI}~TP", "TP -> FI"),
    (f"{FI}~CP", "CP -> FI"),
    (f"{FI}~SP", "SP -> FI"),
]
EQUITY_NUM = {k: i + 1 for i, (k, _label) in enumerate(EQUITY_PATHS)}


def _boot_ratio(num_vals, den_vals, fn, nboot=2000, seed=0, lo=2.5, hi=97.5):
    """Match figures.style.boot_ratio without importing matplotlib."""
    a = np.asarray(num_vals, float)
    a = a[~np.isnan(a)]
    b = np.asarray(den_vals, float)
    b = b[~np.isnan(b)]
    rng = np.random.RandomState(seed)
    na, nb = len(a), len(b)
    out = [fn(a[rng.randint(0, na, na)]) / fn(b[rng.randint(0, nb, nb)]) for _ in range(nboot)]
    return np.nanpercentile(out, [lo, hi])


def _levels_comp(df, construct):
    items = [i for i in config.CONSTRUCT_ITEMS[construct] if i in df.columns]
    return df[items].mean(axis=1).dropna().values


def _equity_comp(df, construct):
    items = [i for i in STRUCTURE_ITEMS[construct] if i in df.columns]
    return df[items].apply(pd.to_numeric, errors="coerce").mean(axis=1).dropna().values


def _cohens_d(ai_values, human_values):
    sp = np.sqrt((np.std(ai_values, ddof=1) ** 2 + np.std(human_values, ddof=1) ** 2) / 2)
    return (np.mean(ai_values) - np.mean(human_values)) / sp if sp else float("nan")


def _std_ratio(ai_values, human_values):
    return np.std(ai_values, ddof=1) / np.std(human_values, ddof=1)


def compute_levels_spread(arm):
    """Return construct-level human/AI level and spread statistics."""
    cfg = ARMS[arm]
    tag = cfg["singlerun_tag"]
    human = build_survey_dataset(grouping="mgnmg")
    ai = pd.read_csv(cfg["singlerun_csv"])
    incoherent = {c for c in CONS if alpha_for_construct(ai, c) < INCOH_THRESH}

    rows = []
    for construct in CONS:
        human_values = _levels_comp(human, construct)
        ai_values = _levels_comp(ai, construct)
        lo, hi = _boot_ratio(ai_values, human_values, lambda x: np.std(x, ddof=1))
        rows.append({
            "construct": construct,
            "construct_label": CONSTRUCT_FULL[construct],
            "model_name": LEVEL_NAME_MAP.get(tag, tag),
            "tag": tag,
            "human_n": len(human),
            "ai_n": len(ai),
            "human_values": human_values,
            "ai_values": ai_values,
            "human_mean": np.mean(human_values),
            "human_sd": np.std(human_values, ddof=1),
            "ai_mean": np.mean(ai_values),
            "ai_sd": np.std(ai_values, ddof=1),
            "cohen_d": _cohens_d(ai_values, human_values),
            "sd_ratio": _std_ratio(ai_values, human_values),
            "sd_ratio_ci_low": lo,
            "sd_ratio_ci_high": hi,
            "coheres": construct not in incoherent,
        })
    return pd.DataFrame(rows)


def fit_structure_betas(df):
    """Fit the full 9-path model used by the structure figure."""
    from semopy import Model

    items = sum(STRUCTURE_ITEMS.values(), []) + [FI]
    sub = df.dropna(subset=[c for c in items if c in df.columns])
    model = Model(STRUCTURE_DESC)
    model.fit(sub[[c for c in items if c in df.columns]], options={"ftol": 1e-12, "maxiter": 20000})
    inspected = model.inspect(std_est=True)
    std_col = next(c for c in ["Est. Std", "Estimate Std", "est_std"] if c in inspected.columns)
    inspected["_std"] = pd.to_numeric(inspected[std_col], errors="coerce")
    inspected["_p"] = pd.to_numeric(inspected.get("p-value", np.nan), errors="coerce")
    out, pvals = {}, {}
    for iv, dv in STRUCTURE_PATHS:
        row = inspected[(inspected["op"] == "~") & (inspected["lval"] == dv) & (inspected["rval"] == iv)]
        if len(row):
            out[(iv, dv)] = float(row["_std"].iloc[0])
            pv = row["_p"].iloc[0]
            pvals[(iv, dv)] = 1.0 if pd.isna(pv) else float(pv)
        else:
            out[(iv, dv)] = np.nan
            pvals[(iv, dv)] = 1.0
    return out, pvals, len(sub)


def compute_structure(arm):
    """Return full 9-path human and AI standardized betas."""
    cfg = ARMS[arm]
    human = build_survey_dataset(grouping="mgnmg")
    ai = load_llm_dataset(cfg["runavg_csv"])
    human_betas, human_pvals, human_n = fit_structure_betas(human)
    ai_betas, ai_pvals, ai_n = fit_structure_betas(ai)

    rows = []
    for iv, dv in STRUCTURE_PATHS:
        human_beta = human_betas[(iv, dv)]
        ai_beta = ai_betas[(iv, dv)]
        rows.append({
            "path_num": STRUCTURE_PNUM[(iv, dv)],
            "iv": iv,
            "dv": dv,
            "path": f"{iv}->{STRUCTURE_LAB.get(dv, dv)}",
            "human_beta": human_beta,
            "human_p": human_pvals[(iv, dv)],
            "ai_beta": ai_beta,
            "ai_p": ai_pvals[(iv, dv)],
            "gap": ai_beta - human_beta,
            "human_n": human_n,
            "ai_n": ai_n,
        })
    return pd.DataFrame(rows)


def fit_equity_betas(df, group):
    """Fit the per-group 9-path model used by the equity figure."""
    from semopy import Model

    sub = df if group == "POOLED" else df[df["group"] == group]
    items = sum(STRUCTURE_ITEMS.values(), []) + [FI]
    sub = sub.dropna(subset=[c for c in items if c in df.columns])
    out = {}
    try:
        model = Model(STRUCTURE_DESC)
        model.fit(sub[[c for c in items if c in df.columns]])
        inspected = model.inspect(std_est=True)
    except Exception as exc:  # noqa: BLE001
        print(f"  [warn] {group} fit failed: {exc}")
        return out, len(sub)
    std_col = next((c for c in ["Est. Std", "Estimate Std", "est_std"] if c in inspected.columns), None)
    inspected["_std"] = pd.to_numeric(inspected[std_col], errors="coerce")
    inspected["_p"] = pd.to_numeric(inspected.get("p-value", np.nan), errors="coerce")
    for key, _label in EQUITY_PATHS:
        dv, iv = key.split("~")
        row = inspected[(inspected["op"] == "~") & (inspected["lval"] == dv) & (inspected["rval"] == iv)]
        if len(row):
            beta = float(row["_std"].iloc[0])
            p_value = row["_p"].iloc[0]
            out[key] = (beta, 1.0 if pd.isna(p_value) else float(p_value))
    return out, len(sub)


def compute_equity(arm):
    """Return within-group spread and structure rows for the equity figure/table."""
    cfg = ARMS[arm]
    tag = cfg["singlerun_tag"]
    human = build_survey_dataset(grouping="mgnmg")
    ai_spread = pd.read_csv(cfg["singlerun_csv"])
    ai_sem = load_llm_dataset(cfg["runavg_csv"])
    model_name = EQUITY_NAME_MAP.get(tag, tag)

    rows = []
    for group in ["MG", "NMG"]:
        human_group = human[human["group"] == group]
        ai_group = ai_spread[ai_spread["group"] == group]
        for construct in CONS:
            human_values = _equity_comp(human_group, construct)
            ai_values = _equity_comp(ai_group, construct)
            lo, hi = _boot_ratio(ai_values, human_values, lambda x: np.std(x, ddof=1))
            rows.append({
                "section": "spread",
                "group": group,
                "construct": construct,
                "construct_label": CONSTRUCT_FULL[construct],
                "model_name": model_name,
                "tag": tag,
                "human_n": len(human_group),
                "ai_n": len(ai_group),
                "human_values": human_values,
                "ai_values": ai_values,
                "sd_ratio": _std_ratio(ai_values, human_values),
                "sd_ratio_ci_low": lo,
                "sd_ratio_ci_high": hi,
            })

    human_betas = {}
    ai_betas = {}
    human_n = {}
    ai_n = {}
    for group in ["MG", "NMG"]:
        human_betas[group], human_n[group] = fit_equity_betas(human, group)
        ai_betas[group], ai_n[group] = fit_equity_betas(ai_sem, group)
        for key, label in EQUITY_PATHS:
            hb, hp = human_betas[group].get(key, (np.nan, 1))
            ab, ap = ai_betas[group].get(key, (np.nan, 1))
            rows.append({
                "section": "structure",
                "group": group,
                "path_key": key,
                "path_label": label,
                "path_num": EQUITY_NUM[key],
                "model_name": model_name,
                "tag": tag,
                "human_beta": hb,
                "human_p": hp,
                "ai_beta": ab,
                "ai_p": ap,
                "human_n": human_n[group],
                "ai_n": ai_n[group],
            })
    return pd.DataFrame(rows)


__all__ = [
    "CONSTRUCT_FULL",
    "CONS",
    "EQUITY_NAME_MAP",
    "EQUITY_NUM",
    "EQUITY_PATHS",
    "FI",
    "INCOH_THRESH",
    "LEVEL_NAME_MAP",
    "STRUCTURE_DESC",
    "STRUCTURE_ITEMS",
    "STRUCTURE_LAB",
    "STRUCTURE_PATHS",
    "STRUCTURE_PNUM",
    "compute_equity",
    "compute_levels_spread",
    "compute_structure",
    "fit_equity_betas",
    "fit_structure_betas",
]
