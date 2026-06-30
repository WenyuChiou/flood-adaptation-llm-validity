"""Usage: python floodllm/analysis/mean_bias_strata.py"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from floodllm import config
from floodllm import personas as RE
from floodllm.analysis import attributes as FC
from floodllm.datasets import build_survey_dataset
from floodllm.paths import ARMS

# VERIFIED Q-MAPPING:
# - SFHA / flood zone: Q7; config.YESNO_YES=in SFHA, config.YESNO_NO=out of SFHA.
# - Flood history: config.FE_COLUMN (Q14); config.FE_YES=flooded.
# - Tenure: Q5; TENURE_LABELS identify renter=(1,) and homeowner=(2, 3).
# - Income: Q43; ordered INCOME_LABELS codes are split exactly into
#   LOW=(1, 2, 3, 4, 5) and HIGH=(6, 7, 8, 9, 10).

CONS = ["SC", "PA", "TP", "CP", "SP"]
NM = {
    "SC": "social capital",
    "PA": "place attachment",
    "TP": "threat perception",
    "CP": "coping perception",
    "SP": "stakeholder perception",
}
NAME_MAP = {
    "fiwg12b": "gemma4:12b",
    "fiwg12bD3": "gemma4:12b+demo",
    "fiwg12bD3nt": "gemma4:12b, score-only",
    "fiwllama": "llama3.1:8b",
    "fiwe4b": "gemma4:e4b",
    "fiwolmo": "olmo2:7b",
    "fiwq38": "qwen3:8b",
    "fiwq35": "qwen3.5:4b",
}

OWNER_CODES = tuple(
    code for code, label in config.TENURE_LABELS.items() if label.startswith("homeowner")
)
RENTER_CODES = tuple(
    code for code, label in config.TENURE_LABELS.items() if label == "renter"
)
INCOME_CODES = tuple(sorted(config.INCOME_LABELS))
_INCOME_MIDPOINT = len(INCOME_CODES) // 2
LOW_INCOME_CODES = INCOME_CODES[:_INCOME_MIDPOINT]
HIGH_INCOME_CODES = INCOME_CODES[_INCOME_MIDPOINT:]

EXPECTED_R2 = {"TP": 0.12, "CP": 0.50}
EXPECTED_STRATA = {
    "TP: in SFHA": 1.29,
    "TP: out of SFHA": 0.45,
    "TP: no zone and no history": 0.35,
    "CP: owner and high income": 0.52,
    "CP: renter and low income": -1.40,
}
EXPECTED_CORRELATION = 0.08


def _ensure_utf8_stdout():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def _csv_for(arm):
    return ARMS[arm]["singlerun_csv"]


def _check_flag(value, expected):
    """Flag sign reversals or magnitudes outside one-half to twice expectation."""
    if not np.isfinite(value):
        return "[CHECK]"
    ratio = abs(value / expected)
    if value * expected <= 0 or ratio < 0.5 or ratio > 2.0:
        return "[CHECK]"
    return ""


def _bootstrap_mean_ci(series, rng, n_resamples=1000):
    values = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=float)
    n = len(values)
    if n == 0:
        return float("nan"), float("nan"), float("nan"), 0
    means = rng.choice(values, size=(n_resamples, n), replace=True).mean(axis=1)
    lower, upper = np.percentile(means, [2.5, 97.5])
    return float(values.mean()), float(lower), float(upper), n


def _paired_construct(raw, ai, construct):
    paired = raw[["group", "profile_id"]].copy()
    paired["human"] = FC.composite(raw, construct).values
    ai_values = ai[["group", "profile_id"]].copy()
    ai_values["ai"] = FC.composite(ai, construct).values
    paired = paired.merge(ai_values, on=["group", "profile_id"], how="left")
    if len(paired) != len(raw):
        raise ValueError(
            f"{construct}: merge changed row count from {len(raw)} to {len(paired)}"
        )
    paired["gap"] = paired["ai"] - paired["human"]
    return paired


def _print_r2_table(rows):
    print("\nAI-minus-human gap explained by supplied attributes")
    print(f"{'construct':<24} {'gap-R2':>8} {'older expected':>15} {'status':>9}")
    for row in rows:
        expected = row["expected"]
        expected_text = "--" if expected is None else f"{expected:+.3f}"
        print(
            f"{row['construct']:<24} {row['r2']:+8.3f} "
            f"{expected_text:>15} {row['status']:>9}"
        )


def _print_strata_table(rows):
    print("\nMean AI-minus-human gaps by stratum (household bootstrap, 1,000 resamples)")
    print(f"{'construct / stratum':<36} {'mean':>8} {'95% CI':>20} {'n':>6} {'status':>9}")
    for row in rows:
        ci = f"[{row['lower']:+.3f}, {row['upper']:+.3f}]"
        print(
            f"{row['label']:<36} {row['mean']:+8.3f} {ci:>20} "
            f"{row['n']:6d} {row['status']:>9}"
        )


def main(arm="nothink"):
    _ensure_utf8_stdout()
    cfg = ARMS[arm]
    tag = cfg["singlerun_tag"]

    raw = RE.load_survey().reset_index(drop=True)
    model = build_survey_dataset(grouping="mgnmg").reset_index(drop=True)
    assert len(raw) == len(model), (
        f"row-count mismatch raw={len(raw)} model={len(model)} -- alignment unsafe"
    )
    raw["group"] = model["group"].values
    raw["profile_id"] = raw.groupby("group").cumcount()

    ai = pd.read_csv(_csv_for(arm))
    ai["profile_id"] = pd.to_numeric(ai["profile_id"], errors="coerce").astype(int)
    # Full-run alignment guard copied from determinism.py: within each group, AI profile IDs
    # must be the contiguous 0..n-1 sequence before pairing on (group, profile_id).
    for group, sub in raw.groupby("group"):
        ai_ids = set(ai[ai["group"] == group]["profile_id"])
        if ai_ids and ai_ids != set(range(len(sub))):
            print(
                f"[WARN] {group}: AI profile_ids are not the contiguous full-run set "
                "-> (group, profile_id)->attribute alignment may be WRONG "
                "(capped/sampled run?)."
            )

    demo_supplied = [column for column in FC.DEMO_COLS if column != "Q12"]
    X = FC.design(raw, FC.STRUCT_COLS + demo_supplied)
    pairs = {construct: _paired_construct(raw, ai, construct) for construct in CONS}

    print(
        f"\nMean-bias strata: {NAME_MAP.get(tag, tag)} "
        f"(arm={arm}, tag={tag}, n={len(raw)})"
    )
    print(
        f"Supplied-attribute design: {X.shape[1]} one-hot columns; "
        "gap = AI composite - human composite."
    )

    r2_rows = []
    for construct in CONS:
        r2 = FC.cv_r2(X, pairs[construct]["gap"], LinearRegression())
        expected = EXPECTED_R2.get(construct)
        status = "" if expected is None else _check_flag(r2, expected)
        r2_rows.append(
            {
                "construct": f"{construct} ({NM[construct]})",
                "r2": r2,
                "expected": expected,
                "status": status,
            }
        )
    _print_r2_table(r2_rows)

    q7 = pd.to_numeric(raw["Q7"], errors="coerce")
    flood_history = pd.to_numeric(raw[config.FE_COLUMN], errors="coerce")
    tenure = pd.to_numeric(raw["Q5"], errors="coerce")
    income = pd.to_numeric(raw["Q43"], errors="coerce")

    masks = [
        ("TP: in SFHA", "TP", q7.eq(config.YESNO_YES)),
        ("TP: out of SFHA", "TP", q7.eq(config.YESNO_NO)),
        (
            "TP: no zone and no history",
            "TP",
            q7.eq(config.YESNO_NO) & flood_history.ne(config.FE_YES),
        ),
        (
            "CP: owner and high income",
            "CP",
            tenure.isin(OWNER_CODES) & income.isin(HIGH_INCOME_CODES),
        ),
        (
            "CP: renter and low income",
            "CP",
            tenure.isin(RENTER_CODES) & income.isin(LOW_INCOME_CODES),
        ),
    ]

    rng = np.random.default_rng(0)
    strata_rows = []
    for label, construct, mask in masks:
        mean, lower, upper, n = _bootstrap_mean_ci(pairs[construct].loc[mask, "gap"], rng)
        strata_rows.append(
            {
                "label": label,
                "mean": mean,
                "lower": lower,
                "upper": upper,
                "n": n,
                "status": _check_flag(mean, EXPECTED_STRATA[label]),
            }
        )
    _print_strata_table(strata_rows)

    human_cp = pairs["CP"]["human"]
    tenure_valid = tenure.isin(OWNER_CODES + RENTER_CODES) & human_cp.notna()
    tenure_binary = tenure.loc[tenure_valid].isin(OWNER_CODES).astype(float)
    tenure_r = float(human_cp.loc[tenure_valid].corr(tenure_binary))

    income_valid = income.isin(INCOME_CODES) & human_cp.notna()
    income_r = float(human_cp.loc[income_valid].corr(income.loc[income_valid]))

    print("\nHuman coping-perception correlations (Pearson r)")
    print(
        f"tenure (owner=1, renter=0): r={tenure_r:+.3f}, "
        f"n={int(tenure_valid.sum())} "
        f"{_check_flag(tenure_r, EXPECTED_CORRELATION)}"
    )
    print(
        f"income (Q43 numeric):       r={income_r:+.3f}, "
        f"n={int(income_valid.sum())} "
        f"{_check_flag(income_r, EXPECTED_CORRELATION)}"
    )


if __name__ == "__main__":
    main()
