"""Per-source CFA purification: drop low-loading items, one source at a time.

The design this implements (analysis/DESIGN_PER_SOURCE_CFA.md) purifies the human data and the
generated data SEPARATELY, so the retained item sets are allowed to differ and the difference becomes
the finding. Previously the human-purified set was imposed on the model, which meant a poor
generated-side CFA could not be attributed: it might mean the responses have no coherent factor
structure, or that they have their own structure that is not the human one.

Criteria are fixed in advance and identical for both sources (spec section 4):

  * retain an item at standardised loading >= LOADING_MIN (0.40, the threshold the manuscript already
    states and cites -- Hair et al. 2021)
  * iterate: drop the single lowest sub-threshold item, refit, repeat
  * never let a construct fall below MIN_ITEMS (2 indicators, identified inside the multi-factor
    model); report a construct that cannot reach it as non-identifiable instead
  * alpha / CR / AVE / HTMT are OUTCOMES, never selection criteria -- selecting on them would
    guarantee the thresholds are met and destroy the retained-set comparison

    from floodllm.analysis.purify import purify
    result = purify(df, CONSTRUCT_ITEMS_FULL)
    result.retained     # {construct: [items kept]}
    result.trace        # ordered list of drops, each with the loading that caused it
"""
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# semopy is imported INSIDE the fitting function, not here. Importing it at module level makes this
# module unimportable at pytest COLLECTION time without breaking pytest's output capture for the
# whole session (observed 2026-08-12: adding one test module that imported this file turned 145
# passing tests into "1 failed, 134 passed, 23 errors", every error a
# "ValueError: I/O operation on closed file" in an unrelated test). stats_providers.py and
# reliability.py already defer it for the same reason; this module was the exception.

warnings.filterwarnings("ignore")

LOADING_MIN = 0.40      # manuscript-stated threshold; do NOT tighten after seeing results
MIN_ITEMS = 2
# Two indicators, not three. Three is the standalone-CFA convention: a single factor measured by two
# items is under-identified on its own. Inside this five-factor model it is identified, because the
# factor is anchored by its correlations with the others -- and the fit converges on the full n.
#
# Set to 3 the rule could not be applied to SP at all: SP is asked with exactly three items, so the
# floor froze it and flagged it non-identifiable while KEEPING an item at lambda 0.207 (stable
# across runs; the human side loads the same item at 0.764). That made SP the one construct where
# the manuscript's own lambda >= 0.40 criterion was not applied, which is harder to defend than a
# two-indicator factor, and it reported a construct failing both that criterion and the alpha
# convention (alpha 0.686 with the item, 0.856 without).
#
# Dropping it does not move the result -- SP -> FI is +0.200 with the item and +0.197 without -- so
# the choice is about which is defensible, not about which answer it produces. And the dropped item
# is still reported: the retention table shows it as retained by the humans and dropped by the
# model, which states the finding more sharply than "non-identifiable" did.


@dataclass
class PurifyResult:
    retained: dict                      # {construct: [item, ...]}
    dropped: dict                       # {construct: [(item, loading), ...]} in drop order
    loadings: dict                      # {construct: {item: standardised loading}} final fit
    non_identifiable: list = field(default_factory=list)
    trace: list = field(default_factory=list)
    n: int = 0

    def summary(self):
        return pd.DataFrame([
            {"construct": c,
             "n_full": len(self.retained.get(c, [])) + len(self.dropped.get(c, [])),
             "n_retained": len(self.retained.get(c, [])),
             "retained": " ".join(self.retained.get(c, [])),
             "dropped": " ".join(i for i, _ in self.dropped.get(c, [])),
             "identifiable": c not in self.non_identifiable}
            for c in list(self.retained) + [c for c in self.dropped if c not in self.retained]])


def _std_loadings(df, items_by_con):
    """Fit the measurement model as specified and return {construct: {item: std loading}}."""
    from semopy import Model

    desc = "\n".join(f"{c} =~ {' + '.join(v)}" for c, v in items_by_con.items() if len(v) >= 2)
    cols = [i for v in items_by_con.values() for i in v]
    sub = df[cols].apply(pd.to_numeric, errors="coerce").dropna()
    m = Model(desc)
    m.fit(sub)
    ins = m.inspect(std_est=True)
    scol = next(c for c in ("Est. Std", "Estimate Std", "est_std") if c in ins.columns)
    load = ins[ins["op"] == "~"]
    out = {}
    for c, items in items_by_con.items():
        out[c] = {}
        for it in items:
            r = load[((load.lval == it) & (load.rval == c)) | ((load.lval == c) & (load.rval == it))]
            out[c][it] = float(r[scol].iloc[0]) if len(r) else float("nan")
    return out, len(sub)


def purify(df, items_by_con, loading_min=LOADING_MIN, min_items=MIN_ITEMS, verbose=False):
    """Iteratively drop the lowest sub-threshold item until every retained loading clears the bar.

    df must carry every item column. Returns a PurifyResult. A construct that would fall below
    min_items is frozen at its current items and listed in non_identifiable -- it is NOT padded back
    up, because keeping a failing item to preserve identification is exactly the kind of quiet
    decision that would make the retained-set comparison meaningless."""
    current = {c: list(v) for c, v in items_by_con.items()}
    dropped = {c: [] for c in current}
    non_ident, trace = [], []
    loadings, n = {}, 0

    while True:
        loadings, n = _std_loadings(df, current)
        worst = None                                    # (loading, construct, item)
        for c, per_item in loadings.items():
            if c in non_ident or len(current[c]) <= min_items:
                continue
            for it, lam in per_item.items():
                if not np.isfinite(lam):
                    lam = -1.0                          # non-estimable behaves as worst possible
                if lam < loading_min and (worst is None or lam < worst[0]):
                    worst = (lam, c, it)
        if worst is None:
            break
        lam, c, it = worst
        current[c].remove(it)
        dropped[c].append((it, lam))
        trace.append({"construct": c, "item": it, "loading": lam, "remaining": len(current[c])})
        if verbose:
            print(f"  drop {c}/{it} (lambda={lam:.3f}) -> {len(current[c])} items left")
        if len(current[c]) < min_items:                  # cannot go lower; freeze and flag
            non_ident.append(c)

    # Any construct still holding a bad item can only be one frozen at min_items. A NON-ESTIMABLE
    # (NaN) loading counts as bad: inside the loop NaN is treated as worst-possible, but that check
    # only runs for constructs still above the floor, so without this a floor-locked construct whose
    # items would not estimate at all would be reported identifiable.
    for c, per_item in loadings.items():
        if any((not np.isfinite(l)) or l < loading_min
               for i, l in per_item.items() if i in current[c]):
            if c not in non_ident:
                non_ident.append(c)

    return PurifyResult(retained=current, dropped=dropped, loadings=loadings,
                        non_identifiable=non_ident, trace=trace, n=n)


def compare_retention(result_a, result_b, label_a="human", label_b="generated"):
    """Item-level retained/dropped comparison between two sources -- the headline new exhibit."""
    rows = []
    cons = list(dict.fromkeys(list(result_a.retained) + list(result_b.retained)))
    for c in cons:
        items = list(dict.fromkeys(
            result_a.retained.get(c, []) + [i for i, _ in result_a.dropped.get(c, [])] +
            result_b.retained.get(c, []) + [i for i, _ in result_b.dropped.get(c, [])]))
        for it in items:
            rows.append({
                "construct": c, "item": it,
                f"{label_a}_kept": it in result_a.retained.get(c, []),
                f"{label_a}_loading": result_a.loadings.get(c, {}).get(it, float("nan")),
                f"{label_b}_kept": it in result_b.retained.get(c, []),
                f"{label_b}_loading": result_b.loadings.get(c, {}).get(it, float("nan")),
            })
    out = pd.DataFrame(rows)
    out["agreement"] = np.where(
        out[f"{label_a}_kept"] == out[f"{label_b}_kept"], "same",
        np.where(out[f"{label_a}_kept"], f"{label_a} only", f"{label_b} only"))
    return out
