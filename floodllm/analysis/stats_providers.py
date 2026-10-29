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
from floodllm.paths import ARMS, ROOT
from floodllm.reliability import ITEMS as reliability_ITEMS, alpha_for_construct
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
    "llama31nt": "llama3.1:8b, score-only",
    "mistral7nt": "mistral:7b, score-only",
    "sonnet46nt": "claude-sonnet-4-6, score-only",
    # Survey-faithful arm. The label says "own items" because its construct scores are built
    # from the model's OWN retained set, not the human's -- the two sides of its violin are
    # not the same measurement, and the name is one of the few strings a reader actually sees.
    ARMS["gemma_survey"]["singlerun_tag"]: "gemma4:12b, full instrument, own items",
    ARMS["sonnet_survey"]["singlerun_tag"]: "claude-sonnet, full instrument, own items",
}
EQUITY_NAME_MAP = {
    "fiwg12bD3nt": "gemma4:12b, score-only",
    "fiwg12bD3": "gemma4:12b",
    "llama31nt": "llama3.1:8b, score-only",
    "mistral7nt": "mistral:7b, score-only",
    "sonnet46nt": "claude-sonnet-4-6, score-only",
    ARMS["gemma_survey"]["singlerun_tag"]: "gemma4:12b, full instrument, own items",
    ARMS["sonnet_survey"]["singlerun_tag"]: "claude-sonnet, full instrument, own items",
}
INCOH_THRESH = 0.60

FI = INSURANCE
STRUCTURE_ITEMS = {c: config.CONSTRUCT_ITEMS[c] for c in CONS}
STRUCTURE_LAB = {FI: "FI"}
_MEASUREMENT_DESC = "\n".join(f"{c} =~ {' + '.join(STRUCTURE_ITEMS[c])}" for c in CONS)
_DV_ORDER = ["TP", "CP", "SP", FI]

# Two structural models on the ONE clean lineage (advisor comparison): the main Figure3 model and
# the FE-augmented variant. figure3 keeps its own P1-P9. The fe model uses its OWN numbering per the
# revised human diagram (figures_source/Figure3_human_model_2.png): grouped by DESTINATION
# (->TP, ->CP, ->SP, then ->FI) with source order SC, PA, FE within each group -- so FE enters as
# P3/P6/P9 and the perception->FI paths are P10/P11/P12. The two models therefore number shared paths
# DIFFERENTLY (e.g. TP->FI is P7 in figure3 but P10 in fe); the SEM fit is identical (path ORDER does
# not affect the spec, which groups by DV in _build_desc), only the displayed P# differ. FE is an
# OBSERVED antecedent (no measurement model).
_FIGURE3_PATHS = [
    ("SC", "TP"), ("PA", "TP"), ("SC", "CP"), ("PA", "CP"),
    ("SC", "SP"), ("PA", "SP"), ("TP", FI), ("CP", FI), ("SP", FI),
]
_FE_PATHS = [
    ("SC", "TP"), ("PA", "TP"), ("FE", "TP"),     # P1, P2, P3  -> TP
    ("SC", "CP"), ("PA", "CP"), ("FE", "CP"),     # P4, P5, P6  -> CP
    ("SC", "SP"), ("PA", "SP"), ("FE", "SP"),     # P7, P8, P9  -> SP
    ("TP", FI), ("CP", FI), ("SP", FI),           # P10, P11, P12 -> FI
]


def _build_desc(struct_paths):
    by_dv = {}
    for iv, dv in struct_paths:
        by_dv.setdefault(dv, []).append(iv)
    struct = "\n".join(f"{dv} ~ {' + '.join(by_dv[dv])}" for dv in _DV_ORDER if dv in by_dv)
    return _MEASUREMENT_DESC + "\n" + struct


def _equity_label(iv, dv):
    # construct codes throughout (SC / PA / FE / TP / CP / SP / FI), per the unified abbreviation style
    return f"{iv} -> {'FI' if dv == FI else dv}"


def _model_spec(struct_paths):
    return {
        "paths": list(struct_paths),
        "desc": _build_desc(struct_paths),
        "pnum": {path: i + 1 for i, path in enumerate(struct_paths)},
        "equity_paths": [(f"{dv}~{iv}", _equity_label(iv, dv)) for iv, dv in struct_paths],
    }


STRUCTURE_MODELS = {
    "figure3": _model_spec(_FIGURE3_PATHS),
    "fe": _model_spec(_FE_PATHS),
}

# Reader-facing labels (the internal keys figure3/fe stay as-is).
MODEL_DISPLAY = {"figure3": "no-FE baseline", "fe": "with-FE"}

# Back-compat aliases (default model = figure3). Existing imports keep working byte-identically;
# _build_desc(figure3) reproduces the previous STRUCTURE_DESC exactly, so pinned betas do not move.
STRUCTURE_PATHS = STRUCTURE_MODELS["figure3"]["paths"]
STRUCTURE_DESC = STRUCTURE_MODELS["figure3"]["desc"]
STRUCTURE_PNUM = STRUCTURE_MODELS["figure3"]["pnum"]
EQUITY_PATHS = STRUCTURE_MODELS["figure3"]["equity_paths"]
EQUITY_NUM = {k: i + 1 for i, (k, _label) in enumerate(EQUITY_PATHS)}


def model_spec(model, items_by_con=None):
    """The model spec, with its MEASUREMENT half built from `items_by_con`.

    `None` returns the module-level spec untouched, so every committed arm fits exactly the model it
    always fitted. A per-source arm passes its own retained set, because otherwise the LLM's
    structural paths are estimated THROUGH the human measurement model -- the same circularity the
    per-source CFA removes, sitting in the layer that produces the reported path coefficients.

    It is not cosmetic. On run 1 of the survey-faithful arm, swapping the measurement model moves
    PA -> CP from -0.422 to +0.367 (a sign reversal) and flips two paths' significance; CP is also
    the construct whose retained sets differ most between the two sources."""
    if items_by_con is None:
        return STRUCTURE_MODELS[model]
    paths = STRUCTURE_MODELS[model]["paths"]
    meas = "\n".join(f"{c} =~ {' + '.join(items_by_con[c])}" for c in CONS)
    by_dv = {}
    for iv, dv in paths:
        by_dv.setdefault(dv, []).append(iv)
    struct = "\n".join(f"{dv} ~ {' + '.join(by_dv[dv])}" for dv in _DV_ORDER if dv in by_dv)
    base = STRUCTURE_MODELS[model]
    # Copy the mutable members. A shallow {**base} would share the module-level lists and dict with
    # every other arm AND the human side, so one in-place edit anywhere would corrupt them all.
    return {"paths": list(base["paths"]), "pnum": dict(base["pnum"]),
            "equity_paths": list(base["equity_paths"]), "desc": meas + "\n" + struct}


def _fit_columns(model, df, items_by_con=None):
    """SEM fit columns for a model: all measurement items + FI, plus the observed FE column
    when the model has any FE path. Filtered to columns actually present in df."""
    cols = sum((STRUCTURE_ITEMS if items_by_con is None else items_by_con).values(),
               []) + [FI]
    if any("FE" in (iv, dv) for iv, dv in STRUCTURE_MODELS[model]["paths"]):
        cols = cols + ["FE"]
    return [c for c in cols if c in df.columns]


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


def _comp_cols(df, construct, items_by_con, default):
    """Columns to average for one construct.

    `items_by_con=None` keeps the historical behaviour exactly: the human-purified set, silently
    intersected with whatever columns the frame has. That leniency is why a full-instrument frame
    (37 item columns) used to yield a perfectly plausible violin computed on the HUMAN 24 -- TP
    quietly dropped 5 of its 11 items -- which is the circularity the per-source design removes.

    When a caller names the set explicitly it is treated as a contract, not a suggestion: a missing
    column is an error, because silently averaging a subset of the items someone asked for produces
    a number that looks right and answers a different question."""
    if items_by_con is None:
        return [i for i in default[construct] if i in df.columns]
    wanted = list(items_by_con[construct])
    missing = [i for i in wanted if i not in df.columns]
    if missing:
        raise KeyError(
            f"{construct}: composite was asked for {len(wanted)} items but the frame is missing "
            f"{missing}. Averaging the remainder would silently report a different construct.")
    return wanted


def _with_ins(df):
    """A single-run frame with the SEM's INS outcome resolved.

    single_run_frame returns the raw columns; load_llm_dataset is what normally maps the elicited
    insurance column onto INS. Reading runs in memory skipped that step, and the SEM then failed
    with "Variables INS are missing from data". Same notna-aware precedence as load_llm_dataset, so
    the two cannot disagree about which column is the outcome."""
    if INSURANCE in df.columns:
        return df
    out = df.copy()
    for col in config.INSURANCE_LLM_COLS:
        if col in out.columns and out[col].notna().any():
            out[INSURANCE] = out[col]
            break
    return out


def _arm_item_set(arm, explicit):
    """Which item set THIS arm's construct scores are built from.

    Resolved by arm, not left to each caller. The strictness in _comp_cols only fires for a caller
    who passes a set; it cannot catch one who forgets, and every existing call site
    (figures, tables, paper builders) calls compute_levels_spread(arm) with no item set at all. So
    for a full-instrument arm the set is looked up here, and `compute_levels_spread("gemma_survey")`
    written the ordinary way gets the model's own retained items rather than silently averaging the
    human's indices out of a 37-column frame.

    Committed arms return None and keep the published set, byte-identically."""
    if explicit is not None:
        return explicit
    if not ARMS[arm].get("full_instrument"):
        return None
    from floodllm.analysis.retention import retained_items      # deferred: imports semopy

    return retained_items(arm)


def per_source_items(stats):
    """(is_asymmetric, {construct: (human_items, ai_items)}) for a levels/equity stats frame.

    Every reader-facing surface that puts the two sources side by side -- the §4.2 violin, the §4.4
    by-group violin, the level/spread tables, the docx -- needs the same answer to one question: are
    these two composites built from the same items? Two half-violins drawn against one axis read as
    one measurement unless something says otherwise, and a level or SD-ratio difference between
    composites of different items is a design choice rather than a like-for-like result.

    Compared as SETS. The composite is an unordered mean, so order is not part of the measurement,
    and retained_items builds its lists in full-instrument order -- ordering alone must never be
    reported as an asymmetry.

    Returns (False, {}) for a frame that predates the item columns, so older callers still work."""
    if "human_items" not in getattr(stats, "columns", ()):
        return False, {}
    items = {row.construct: (list(row.human_items), list(row.ai_items))
             for row in stats.itertuples(index=False)}
    return any(set(h) != set(a) for h, a in items.values()), items


def per_source_note(stats, prefix="  "):
    """One-paragraph disclosure for a text table, or "" when the two sides share their items."""
    asym, items = per_source_items(stats)
    if not asym:
        return ""
    lines = [f"{prefix}NOTE: the two sources are scored on DIFFERENT items -- each keeps its own "
             f"retained set (per-source CFA), so the",
             f"{prefix}medians, SDs and SD ratios below compare composites of different items. "
             f"Item counts are human|LLM."]
    for con, (h, a) in items.items():
        only_h = [i for i in h if i not in a]
        only_a = [i for i in a if i not in h]
        if only_h or only_a:
            lines.append(f"{prefix}  {con} ({len(h)}|{len(a)}): human-only {only_h or '-'}, "
                         f"LLM-only {only_a or '-'}")
    return "\n".join(lines) + "\n"


def _levels_comp(df, construct, items_by_con=None):
    items = _comp_cols(df, construct, items_by_con, config.CONSTRUCT_ITEMS)
    return df[items].mean(axis=1).dropna().values


def _equity_comp(df, construct, items_by_con=None):
    items = _comp_cols(df, construct, items_by_con, STRUCTURE_ITEMS)
    return df[items].apply(pd.to_numeric, errors="coerce").mean(axis=1).dropna().values


def _cohens_d(ai_values, human_values):
    sp = np.sqrt((np.std(ai_values, ddof=1) ** 2 + np.std(human_values, ddof=1) ** 2) / 2)
    return (np.mean(ai_values) - np.mean(human_values)) / sp if sp else float("nan")


def _std_ratio(ai_values, human_values):
    return np.std(ai_values, ddof=1) / np.std(human_values, ddof=1)


def compute_levels_spread(arm, ai_items=None, human_items=None):
    """Return construct-level human/AI level and spread statistics.

    `ai_items` / `human_items` name the item set each SOURCE's construct score is built from. Both
    default to None = the published human set, which is what every committed arm reports and must
    keep reporting.

    The survey-faithful arm passes its own purified set as `ai_items`, so the two sides' scores come
    from DIFFERENT items by design (the per-source measurement model). The item lists actually used
    are returned on every row, because a level or spread comparison between composites built from
    different items is not a like-for-like measurement and nothing downstream should have to
    re-derive that to say so."""
    cfg = ARMS[arm]
    tag = cfg["singlerun_tag"]
    ai_items = _arm_item_set(arm, ai_items)
    human = build_survey_dataset(grouping="mgnmg")
    ai = load_llm_dataset(cfg["singlerun_csv"])
    alpha_items = reliability_ITEMS if ai_items is None else ai_items
    incoherent = {c for c in CONS
                  if alpha_for_construct(ai, c, items_by_con=alpha_items) < INCOH_THRESH}

    rows = []
    for construct in CONS:
        human_values = _levels_comp(human, construct, human_items)
        ai_values = _levels_comp(ai, construct, ai_items)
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
            # The item sets the two composites were actually built from. Equal for every committed
            # arm; different by design for the survey-faithful one, and a caption that does not say
            # so would present two different measurements as one comparison.
            "human_items": list((config.CONSTRUCT_ITEMS if human_items is None
                                 else human_items)[construct]),
            "ai_items": list((config.CONSTRUCT_ITEMS if ai_items is None
                              else ai_items)[construct]),
            "human_mean": np.mean(human_values),
            "human_sd": np.std(human_values, ddof=1),
            "human_median": np.median(human_values),
            "ai_mean": np.mean(ai_values),
            "ai_sd": np.std(ai_values, ddof=1),
            "ai_median": np.median(ai_values),
            "cohen_d": _cohens_d(ai_values, human_values),
            "sd_ratio": _std_ratio(ai_values, human_values),
            "sd_ratio_ci_low": lo,
            "sd_ratio_ci_high": hi,
            "coheres": construct not in incoherent,
        })
    return pd.DataFrame(rows)


# 10-run checkpoints used for the median-of-runs robustness estimate (main score-only arm).
# This is NOT run-averaging: scores are never averaged across runs (which would shrink the
# within-run SD); each run is a complete single-run estimate, and we report the MEDIAN across
# runs as the central single-run value plus the [min, max] across runs as the range.
RUNS_CHECKPOINT = {
    "nothink": "outputs/llm_checkpoint_fiwg12bD3x10_itemwise_nothink.jsonl",
    # The survey-faithful arms hold every run in their own checkpoint, so the median-of-runs
    # machinery reads the same file the elicitation writes -- read-only, and only runs that are
    # already COMPLETE (min_n households) are used, so a run still in flight cannot contribute.
    "gemma_survey": ARMS["gemma_survey"]["checkpoint"],
    "sonnet_survey": ARMS["sonnet_survey"]["checkpoint"],
    # cross-model arms: their primary checkpoint already holds all 10 runs (9370 records).
    # Registering them here makes compute_*_runs do the proper median-of-10 (NOT the run-averaged
    # aggregate, which shrinks household SD). Without these entries the arms silently fell back to
    # the single aggregated dataset -> wrong spread + a single SEM fit.
    "sonnet46_nothink": "outputs/sonnet-4-6/llm_checkpoint_sonnet-4-6_itemwise_nothink.jsonl",
    "llama31_nothink": "outputs/llama3.1-8b/llm_checkpoint_llama31-8b_itemwise_nothink.jsonl",
    "mistral7_nothink": "outputs/mistral-7b/llm_checkpoint_mistral-7b_itemwise_nothink.jsonl",
}


def _complete_runs(checkpoint, min_n):
    import json
    from collections import Counter
    counts = Counter()
    with open(ROOT / checkpoint, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    counts[json.loads(line).get("run_id")] += 1
                except json.JSONDecodeError:
                    pass
    return sorted(r for r, n in counts.items() if r is not None and n >= min_n)


def compute_levels_spread_runs(arm, min_n=config.ANALYSIS_N, ai_items=None):
    """Median-of-runs version of compute_levels_spread for the §4.2 TABLE (the violin figure
    keeps run 1). For each fully-complete run in the 10-run checkpoint, compute the per-construct
    single-run level and spread; report the MEDIAN across runs as the point estimate and the
    [min, max] across runs as the range. Not run-averaging: within-run dispersion is preserved."""
    if arm not in RUNS_CHECKPOINT:   # no 10-run checkpoint (e.g. think SI arm) -> single run
        df = compute_levels_spread(arm)
        df["sd_ratio_min"], df["sd_ratio_max"] = df["sd_ratio"], df["sd_ratio"]
        df["ai_sd_min"], df["ai_sd_max"], df["n_runs"] = df["ai_sd"], df["ai_sd"], 1
        df["ai_median_min"], df["ai_median_max"] = df["ai_median"], df["ai_median"]
        df["ai_mean_min"], df["ai_mean_max"] = df["ai_mean"], df["ai_mean"]
        return df
    from floodllm.datasets import single_run_frame

    ai_items = _arm_item_set(arm, ai_items)
    cfg = ARMS[arm]
    ckpt = RUNS_CHECKPOINT[arm]
    tag = cfg["singlerun_tag"]
    human = build_survey_dataset(grouping="mgnmg")
    human_vals = {c: _levels_comp(human, c) for c in CONS}
    runs = _complete_runs(ckpt, min_n)

    orig = cfg["checkpoint"]
    per = {c: {"sd": [], "median": [], "mean": [], "cohen_d": [], "sd_ratio": []} for c in CONS}
    try:
        cfg["checkpoint"] = ckpt
        for r in runs:
            ai = single_run_frame(arm, run_id=r)
            for c in CONS:
                av = _levels_comp(ai, c, ai_items)
                hv = human_vals[c]
                per[c]["sd"].append(float(np.std(av, ddof=1)))
                per[c]["median"].append(float(np.median(av)))
                per[c]["mean"].append(float(np.mean(av)))
                per[c]["cohen_d"].append(float(_cohens_d(av, hv)))
                per[c]["sd_ratio"].append(float(_std_ratio(av, hv)))
    finally:
        cfg["checkpoint"] = orig

    rows = []
    for c in CONS:
        hv = human_vals[c]
        med = lambda key: float(np.median(per[c][key]))
        rows.append({
            "construct": c,
            "construct_label": CONSTRUCT_FULL[c],
            "model_name": LEVEL_NAME_MAP.get(tag, tag),
            "tag": tag,
            "n_runs": len(runs),
            "human_n": len(human),
            "human_mean": float(np.mean(hv)),
            "human_sd": float(np.std(hv, ddof=1)),
            "human_median": float(np.median(hv)),
            "ai_sd": med("sd"),
            "ai_median": med("median"),
            "ai_mean": med("mean"),
            "cohen_d": med("cohen_d"),
            "sd_ratio": med("sd_ratio"),
            "sd_ratio_min": float(min(per[c]["sd_ratio"])),
            "sd_ratio_max": float(max(per[c]["sd_ratio"])),
            "ai_sd_min": float(min(per[c]["sd"])),
            "ai_sd_max": float(max(per[c]["sd"])),
            "ai_median_min": float(min(per[c]["median"])),
            "ai_median_max": float(max(per[c]["median"])),
            # The MEAN band is what Table S14 reports (author direction 2026-08-20): the
            # manuscript compares the two sources on means and standard deviations, so the table
            # beside that prose has to bracket the same statistic the prose quotes. The median
            # band stays because compute_levels_spread_runs is not S14's private helper.
            "ai_mean_min": float(min(per[c]["mean"])),
            "ai_mean_max": float(max(per[c]["mean"])),
        })
    return pd.DataFrame(rows)


NONID_BETA_MAX = 1.2   # |standardized beta| above this = SEM non-identified (collinearity/Heywood) -> non-estimable


def fit_structure_betas(df, model="figure3", items_by_con=None):
    """Fit a structural model (default = Figure3 9-path) and return standardized betas + p.

    A standardized path coefficient with |beta| > NONID_BETA_MAX is a non-identification
    artifact (near-singular covariance / Heywood), not a real coefficient; it is returned as
    NaN ("non-estimable") so the pipeline never reports a degenerate value as if it were valid.
    """
    from semopy import Model

    spec = model_spec(model, items_by_con)
    fit_cols = _fit_columns(model, df, items_by_con)
    sub = df.dropna(subset=fit_cols)
    fitted = Model(spec["desc"])
    fitted.fit(sub[fit_cols], options={"ftol": 1e-12, "maxiter": 20000})
    inspected = fitted.inspect(std_est=True)
    std_col = next(c for c in ["Est. Std", "Estimate Std", "est_std"] if c in inspected.columns)
    inspected["_std"] = pd.to_numeric(inspected[std_col], errors="coerce")
    inspected["_p"] = pd.to_numeric(inspected.get("p-value", np.nan), errors="coerce")
    out, pvals = {}, {}
    for iv, dv in spec["paths"]:
        row = inspected[(inspected["op"] == "~") & (inspected["lval"] == dv) & (inspected["rval"] == iv)]
        if len(row):
            val = float(row["_std"].iloc[0])
            out[(iv, dv)] = val if abs(val) <= NONID_BETA_MAX else np.nan   # guard non-identified blow-up
            pv = row["_p"].iloc[0]
            pvals[(iv, dv)] = 1.0 if pd.isna(pv) else float(pv)
        else:
            out[(iv, dv)] = np.nan
            pvals[(iv, dv)] = 1.0
    return out, pvals, len(sub)


_STRUCT_CI_CACHE = {}
STRUCT_BOOT_N = 500   # bootstrap resamples for the structural-beta 95% CI (tables/sem_results)


def _boot_structure_ci(df, model, n_boot, seed=7, items_by_con=None):
    """Nonparametric bootstrap 95% CI per standardized structural beta.

    Resamples households with replacement and refits the SEM n_boot times; returns
    {(iv,dv): (lo, hi)} from the 2.5/97.5 percentiles. Operates on single-run input.
    """
    spec = model_spec(model, items_by_con)
    fit_cols = _fit_columns(model, df, items_by_con)
    sub = df.dropna(subset=fit_cols)
    rng = np.random.RandomState(seed)
    n = len(sub)
    acc = {p: [] for p in spec["paths"]}
    for _ in range(n_boot):
        bs = sub.iloc[rng.randint(0, n, n)]
        try:
            betas, _, _ = fit_structure_betas(bs, model, items_by_con)
        except Exception:  # noqa: BLE001 -- degenerate resample; skip it
            continue
        for p in spec["paths"]:
            v = betas.get(p)
            if v is not None and v == v:
                acc[p].append(v)
    out = {}
    for p in spec["paths"]:
        a = np.asarray(acc[p], float)
        out[p] = ((float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))
                  if len(a) >= 20 else (float("nan"), float("nan")))
    return out


def _cached_structure_ci(key, df, model, n_boot, items_by_con=None):
    # The item set is PART of the key. Without it a per-source arm could read back a CI
    # bootstrapped under a different measurement model -- and for a live arm the retained set
    # is recomputed from whatever runs are complete, so it genuinely can change between calls
    # in one process.
    key = key + (None if items_by_con is None
                 else tuple(sorted((c, tuple(v)) for c, v in items_by_con.items())),)
    if key not in _STRUCT_CI_CACHE:
        _STRUCT_CI_CACHE[key] = _boot_structure_ci(df, model, n_boot, items_by_con=items_by_con)
    return _STRUCT_CI_CACHE[key]


def compute_structure(arm, model="figure3", n_boot=0, ai_items=None):
    """Human and AI standardized betas for a structural model (default Figure3 9-path).

    n_boot > 0 adds bootstrap 95% CI columns (human_lo/hi, ai_lo/hi); 0 (default, used by
    the figures) skips the bootstrap. Human CI is keyed by model only (arm-independent).
    """
    spec = STRUCTURE_MODELS[model]
    cfg = ARMS[arm]
    human = build_survey_dataset(grouping="mgnmg")
    ai = load_llm_dataset(cfg["singlerun_csv"])
    ai_items = _arm_item_set(arm, ai_items)
    human_betas, human_pvals, human_n = fit_structure_betas(human, model)
    ai_betas, ai_pvals, ai_n = fit_structure_betas(ai, model, ai_items)
    if n_boot:
        human_ci = _cached_structure_ci(("h", model, n_boot), human, model, n_boot)
        ai_ci = _cached_structure_ci(("a", arm, model, n_boot), ai, model, n_boot,
                                     items_by_con=ai_items)
    else:
        human_ci = ai_ci = None

    rows = []
    for iv, dv in spec["paths"]:
        human_beta = human_betas[(iv, dv)]
        ai_beta = ai_betas[(iv, dv)]
        row = {
            "path_num": spec["pnum"][(iv, dv)],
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
        }
        if human_ci is not None:
            row["human_lo"], row["human_hi"] = human_ci[(iv, dv)]
            row["ai_lo"], row["ai_hi"] = ai_ci[(iv, dv)]
        rows.append(row)
    return pd.DataFrame(rows)


def compute_structure_runs(arm, model="figure3", min_n=config.ANALYSIS_N, ai_items=None):
    """Median-of-runs structural betas (A1/B1) for the paper Table 3 and the §4.3 figures.

    The human baseline is fit once (fixed). The AI side is the MEDIAN across the N complete
    runs per path, with [ai_beta_min, ai_beta_max] = the min/max across runs as the range, and
    ai_p = the median per-run p (so the star reflects the typical run; at a path significant in
    exactly half the runs the median p sits on the .05 boundary, so the per-path run-to-run
    verdict stability is reported separately in SI_RUN_STABILITY). NOT run-averaged: each run is
    fit independently, so within-run dispersion is preserved; non-estimable runs (NaN beta) are
    dropped from a path's median. Returns the same columns as compute_structure
    (human_beta, human_p, ai_beta, ai_p, gap, ...) so the figures consume it unchanged, plus
    ai_beta_min / ai_beta_max / n_runs for the table's run-range bracket."""
    if arm not in RUNS_CHECKPOINT:   # no 10-run checkpoint (e.g. think SI arm) -> single run
        df = compute_structure(arm, model)
        df["ai_beta_min"], df["ai_beta_max"], df["n_runs"] = df["ai_beta"], df["ai_beta"], 1
        return df
    import shutil
    from pathlib import Path
    from floodllm.datasets import single_run_frame

    spec = STRUCTURE_MODELS[model]
    cfg = ARMS[arm]
    ckpt = RUNS_CHECKPOINT[arm]
    human = build_survey_dataset(grouping="mgnmg")
    ai_items = _arm_item_set(arm, ai_items)
    human_betas, human_pvals, human_n = fit_structure_betas(human, model)
    runs = _complete_runs(ckpt, min_n)

    orig = cfg["checkpoint"]
    per = {p: {"beta": [], "p": []} for p in spec["paths"]}
    ai_n = None
    try:
        cfg["checkpoint"] = ckpt
        for r in runs:
            ab, ap, ai_n = fit_structure_betas(
                _with_ins(single_run_frame(arm, run_id=r)), model, ai_items)
            for p in spec["paths"]:
                b = ab.get(p)
                if b is not None and b == b:   # drop NaN = non-estimable in this run
                    per[p]["beta"].append(float(b))
                    per[p]["p"].append(float(ap[p]))
    finally:
        cfg["checkpoint"] = orig

    rows = []
    for iv, dv in spec["paths"]:
        hb = human_betas[(iv, dv)]
        betas = per[(iv, dv)]["beta"]
        ps = per[(iv, dv)]["p"]
        if betas:
            ai_beta, ai_p = float(np.median(betas)), float(np.median(ps))
            lo, hi = float(min(betas)), float(max(betas))
        else:
            ai_beta = ai_p = lo = hi = float("nan")
        rows.append({
            "path_num": spec["pnum"][(iv, dv)],
            "iv": iv,
            "dv": dv,
            "path": f"{iv}->{STRUCTURE_LAB.get(dv, dv)}",
            "human_beta": hb,
            "human_p": human_pvals[(iv, dv)],
            "ai_beta": ai_beta,
            "ai_p": ai_p,
            "ai_beta_min": lo,
            "ai_beta_max": hi,
            "gap": ai_beta - hb,
            "n_runs": len(runs),
            "human_n": human_n,
            "ai_n": ai_n,
        })
    return pd.DataFrame(rows)


def fit_equity_betas(df, group, model="figure3", items_by_con=None):
    """Fit the per-group structural model (default Figure3 9-path) for one stratum."""
    from semopy import Model

    spec = model_spec(model, items_by_con)
    sub = df if group == "POOLED" else df[df["group"] == group]
    fit_cols = _fit_columns(model, df, items_by_con)
    sub = sub.dropna(subset=fit_cols)
    out = {}
    try:
        fitted = Model(spec["desc"])
        fitted.fit(sub[fit_cols])
        inspected = fitted.inspect(std_est=True)
    except Exception as exc:  # noqa: BLE001
        print(f"  [warn] {group} fit failed: {exc}")
        return out, len(sub)
    std_col = next((c for c in ["Est. Std", "Estimate Std", "est_std"] if c in inspected.columns), None)
    inspected["_std"] = pd.to_numeric(inspected[std_col], errors="coerce")
    inspected["_p"] = pd.to_numeric(inspected.get("p-value", np.nan), errors="coerce")
    for key, _label in spec["equity_paths"]:
        dv, iv = key.split("~")
        row = inspected[(inspected["op"] == "~") & (inspected["lval"] == dv) & (inspected["rval"] == iv)]
        if len(row):
            beta = float(row["_std"].iloc[0])
            if abs(beta) > NONID_BETA_MAX:   # non-identified blow-up (same guard as fit_structure_betas)
                beta = np.nan
            p_value = row["_p"].iloc[0]
            out[key] = (beta, 1.0 if pd.isna(p_value) else float(p_value))
    return out, len(sub)


def compute_equity(arm, model="figure3", ai_items=None, human_items=None):
    """Return within-group spread (model-independent) and per-group structure rows (default Figure3).

    `ai_items` / `human_items` name each source's item set for the WITHIN-GROUP SPREAD rows, the
    same way compute_levels_spread does; both default to the published human set. The structure
    rows are SEM output and are unaffected -- the measurement model there is the SEM's own."""
    spec = STRUCTURE_MODELS[model]
    equity_num = {k: i + 1 for i, (k, _label) in enumerate(spec["equity_paths"])}
    cfg = ARMS[arm]
    tag = cfg["singlerun_tag"]
    ai_items = _arm_item_set(arm, ai_items)
    human = build_survey_dataset(grouping="mgnmg")
    ai_spread = load_llm_dataset(cfg["singlerun_csv"])
    ai_sem = load_llm_dataset(cfg["singlerun_csv"])
    model_name = EQUITY_NAME_MAP.get(tag, tag)

    rows = []
    for group in ["MG", "NMG"]:
        human_group = human[human["group"] == group]
        ai_group = ai_spread[ai_spread["group"] == group]
        for construct in CONS:
            human_values = _equity_comp(human_group, construct, human_items)
            ai_values = _equity_comp(ai_group, construct, ai_items)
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
                # NOTE: only the spread rows carry these; the structure rows below do not, so
                # this column mixes lists with NaN. Project to an explicit column list before
                # writing this frame to CSV (sem_export does).
                "human_items": list((STRUCTURE_ITEMS if human_items is None
                                     else human_items)[construct]),
                "ai_items": list((STRUCTURE_ITEMS if ai_items is None
                                  else ai_items)[construct]),
                "sd_ratio": _std_ratio(ai_values, human_values),
                "sd_ratio_ci_low": lo,
                "sd_ratio_ci_high": hi,
            })

    human_betas = {}
    ai_betas = {}
    human_n = {}
    ai_n = {}
    for group in ["MG", "NMG"]:
        human_betas[group], human_n[group] = fit_equity_betas(human, group, model)
        ai_betas[group], ai_n[group] = fit_equity_betas(ai_sem, group, model, ai_items)
        for key, label in spec["equity_paths"]:
            hb, hp = human_betas[group].get(key, (np.nan, 1))
            ab, ap = ai_betas[group].get(key, (np.nan, 1))
            rows.append({
                "section": "structure",
                "group": group,
                "path_key": key,
                "path_label": label,
                "path_num": equity_num[key],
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


def compute_equity_runs(arm, model="figure3", min_n=config.ANALYSIS_N, ai_items=None):
    """Median-of-runs within-group equity (A1/B1) for Table 4 + the §4.4 scatter/dumbbell.

    Per group x construct (spread) and group x path (structure), the AI side is the MEDIAN across
    the N complete runs, with [..._min, ..._max] = the run range. Human is fixed. NOT run-averaged.
    The §4.4 VIOLINS keep a single representative run (they draw a distribution) via compute_equity;
    only the SD-ratio numbers and the per-group betas switch to the median here. MG (n=148) is
    power-limited and a path may be non-estimable in some runs; such runs are dropped from that
    path's median (median of the estimable runs), and the MG power caveat still applies."""
    if arm not in RUNS_CHECKPOINT:   # no 10-run checkpoint (think SI arm) -> single run
        df = compute_equity(arm, model)
        df["sd_ratio_min"], df["sd_ratio_max"] = df["sd_ratio"], df["sd_ratio"]
        df["ai_beta_min"], df["ai_beta_max"], df["n_runs"] = df["ai_beta"], df["ai_beta"], 1
        return df
    import shutil
    from pathlib import Path
    from floodllm.datasets import single_run_frame

    spec = STRUCTURE_MODELS[model]
    cfg = ARMS[arm]
    ckpt = RUNS_CHECKPOINT[arm]
    tag = cfg["singlerun_tag"]
    model_name = EQUITY_NAME_MAP.get(tag, tag)
    equity_num = {k: i + 1 for i, (k, _label) in enumerate(spec["equity_paths"])}
    human = build_survey_dataset(grouping="mgnmg")
    groups = ["MG", "NMG"]
    human_spread = {(g, c): _equity_comp(human[human["group"] == g], c) for g in groups for c in CONS}
    ai_items = _arm_item_set(arm, ai_items)
    human_betas, human_n = {}, {}
    for g in groups:
        human_betas[g], human_n[g] = fit_equity_betas(human, g, model)

    runs = _complete_runs(ckpt, min_n)
    spread_per = {(g, c): [] for g in groups for c in CONS}
    struct_per = {(g, k): {"beta": [], "p": []} for g in groups for k, _l in spec["equity_paths"]}
    ai_n = {g: None for g in groups}
    orig = cfg["checkpoint"]
    try:
        cfg["checkpoint"] = ckpt
        for r in runs:
            ai_spread = single_run_frame(arm, run_id=r)
            ai_sem = _with_ins(ai_spread)
            for g in groups:
                ag = ai_spread[ai_spread["group"] == g]
                for c in CONS:
                    spread_per[(g, c)].append(
                        _std_ratio(_equity_comp(ag, c, ai_items), human_spread[(g, c)]))
                ab, n = fit_equity_betas(ai_sem, g, model, ai_items)
                ai_n[g] = n
                for k, _l in spec["equity_paths"]:
                    b, p = ab.get(k, (np.nan, 1))
                    if b == b:   # drop non-estimable runs for this path
                        struct_per[(g, k)]["beta"].append(float(b))
                        struct_per[(g, k)]["p"].append(float(p))
    finally:
        cfg["checkpoint"] = orig

    rows = []
    for g in groups:
        for c in CONS:
            ratios = spread_per[(g, c)]
            rows.append({
                "section": "spread", "group": g, "construct": c,
                "construct_label": CONSTRUCT_FULL[c], "model_name": model_name, "tag": tag,
                "human_n": len(human[human["group"] == g]), "ai_n": ai_n[g], "n_runs": len(runs),
                "sd_ratio": float(np.median(ratios)),
                "sd_ratio_min": float(min(ratios)), "sd_ratio_max": float(max(ratios)),
            })
    for g in groups:
        for k, label in spec["equity_paths"]:
            hb, hp = human_betas[g].get(k, (np.nan, 1))
            betas, ps = struct_per[(g, k)]["beta"], struct_per[(g, k)]["p"]
            if betas:
                ab_med, ap_med = float(np.median(betas)), float(np.median(ps))
                lo, hi = float(min(betas)), float(max(betas))
            else:
                ab_med = ap_med = lo = hi = float("nan")
            rows.append({
                "section": "structure", "group": g, "path_key": k, "path_label": label,
                "path_num": equity_num[k], "model_name": model_name, "tag": tag,
                "human_beta": hb, "human_p": hp, "ai_beta": ab_med, "ai_p": ap_med,
                "ai_beta_min": lo, "ai_beta_max": hi,
                "human_n": human_n[g], "ai_n": ai_n[g], "n_runs": len(runs),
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
    "STRUCTURE_MODELS",
    "STRUCTURE_PATHS",
    "STRUCTURE_PNUM",
    "compute_equity",
    "compute_levels_spread",
    "compute_levels_spread_runs",
    "compute_structure_runs",
    "compute_equity_runs",
    "compute_structure",
    "fit_equity_betas",
    "fit_structure_betas",
]
