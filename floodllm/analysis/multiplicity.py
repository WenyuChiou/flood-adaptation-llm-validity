"""Shared multiple-comparison helpers for reported contrast families.

Figures use a binary visual verdict: ``*`` for an adjusted p value below the
familywise alpha and ``n.s.`` otherwise.  Raw and adjusted p values remain in
the numeric companion files so the visual simplification does not discard the
underlying evidence.
"""

from __future__ import annotations

import numpy as np


def holm_adjust(p_values) -> np.ndarray:
    """Return Holm-adjusted p values while preserving input order and NaNs."""
    values = np.asarray(p_values, dtype=float)
    adjusted = np.full(values.shape, np.nan, dtype=float)
    finite_positions = np.flatnonzero(np.isfinite(values))
    if not len(finite_positions):
        return adjusted

    finite = values[finite_positions]
    order = np.argsort(finite)
    ordered = finite[order]
    count = len(ordered)
    ordered_adjusted = np.maximum.accumulate(
        np.asarray([(count - rank) * p for rank, p in enumerate(ordered)], dtype=float)
    )
    ordered_adjusted = np.minimum(ordered_adjusted, 1.0)
    restored = np.empty(count, dtype=float)
    restored[order] = ordered_adjusted
    adjusted[finite_positions] = restored
    return adjusted


def significance_label(p_value, *, include_ns: bool = True, alpha: float = 0.05):
    """Return the manuscript-wide binary significance label."""
    if p_value is None or not np.isfinite(float(p_value)):
        return None
    if float(p_value) < alpha:
        return "*"
    return "n.s." if include_ns else None
