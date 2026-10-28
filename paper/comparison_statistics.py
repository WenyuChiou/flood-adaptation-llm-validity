"""Small, deterministic statistics shared by the comparison SI tables.

The functions here deliberately expose the direction of every contrast.  A
positive ``mean_difference`` is always first sample minus second sample.  This
keeps Table S14 (generated minus human) and Table S21 (MG minus NMG) from
silently using opposite signs under the same column heading.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import stats


def finite(values) -> np.ndarray:
    """Return a one-dimensional array containing only finite numeric values."""
    out = np.asarray(values, dtype=float).reshape(-1)
    return out[np.isfinite(out)]


def welch_mean_difference(first, second, confidence: float = 0.95) -> dict[str, float]:
    """Welch contrast for ``first - second`` with a confidence interval."""
    a, b = finite(first), finite(second)
    if len(a) < 2 or len(b) < 2:
        raise ValueError("Welch comparison requires at least two observations per sample")

    mean_difference = float(np.mean(a) - np.mean(b))
    va, vb = float(np.var(a, ddof=1)), float(np.var(b, ddof=1))
    se2 = va / len(a) + vb / len(b)
    se = math.sqrt(se2)
    denominator = (va / len(a)) ** 2 / (len(a) - 1) + (vb / len(b)) ** 2 / (len(b) - 1)
    df = se2**2 / denominator if denominator > 0 else float("inf")
    alpha = 1.0 - confidence
    critical = float(stats.t.ppf(1.0 - alpha / 2.0, df))
    test = stats.ttest_ind(a, b, equal_var=False, nan_policy="omit")
    return {
        "n_first": int(len(a)),
        "n_second": int(len(b)),
        "mean_first": float(np.mean(a)),
        "sd_first": float(np.std(a, ddof=1)),
        "mean_second": float(np.mean(b)),
        "sd_second": float(np.std(b, ddof=1)),
        "mean_difference": mean_difference,
        "ci_low": mean_difference - critical * se,
        "ci_high": mean_difference + critical * se,
        "welch_df": float(df),
        "welch_p": float(test.pvalue),
    }


def hedges_g(first, second) -> float:
    """Bias-corrected standardized mean difference for ``first - second``."""
    a, b = finite(first), finite(second)
    if len(a) < 2 or len(b) < 2:
        raise ValueError("Hedges g requires at least two observations per sample")
    pooled_df = len(a) + len(b) - 2
    pooled_var = ((len(a) - 1) * np.var(a, ddof=1) + (len(b) - 1) * np.var(b, ddof=1)) / pooled_df
    if pooled_var <= 0:
        return float("nan")
    cohen_d = (np.mean(a) - np.mean(b)) / math.sqrt(pooled_var)
    correction = 1.0 - 3.0 / (4.0 * pooled_df - 1.0)
    return float(correction * cohen_d)


def human_sd_effect(generated, human) -> float:
    """Generated-minus-human mean difference standardized by the human SD."""
    generated_values, human_values = finite(generated), finite(human)
    human_sd = float(np.std(human_values, ddof=1))
    if human_sd <= 0:
        return float("nan")
    return float((np.mean(generated_values) - np.mean(human_values)) / human_sd)


def sd_ratio(first, second) -> float:
    """Sample SD of ``first`` divided by the sample SD of ``second``."""
    a, b = finite(first), finite(second)
    denominator = float(np.std(b, ddof=1))
    if denominator <= 0:
        return float("nan")
    return float(np.std(a, ddof=1) / denominator)


def distribution_overlap(first, second, bin_width: float = 0.10) -> float:
    """Histogram overlap on the common 1--5 response scale.

    The fixed 0.10-point bins make the statistic comparable across decision
    variables with different numbers of retained survey questions.  The result
    ranges from 0 (no shared mass) to 1 (identical empirical histograms).
    """
    a, b = finite(first), finite(second)
    edges = np.arange(1.0, 5.0 + bin_width + 1e-12, bin_width)
    ah, _ = np.histogram(a, bins=edges)
    bh, _ = np.histogram(b, bins=edges)
    ap = ah / ah.sum()
    bp = bh / bh.sum()
    return float(np.minimum(ap, bp).sum())
