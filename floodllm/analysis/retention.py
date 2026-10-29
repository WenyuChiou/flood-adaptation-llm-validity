"""Which items each source's own measurement model keeps — the survey-faithful arm's headline.

This is the caller `purify()` was missing. `floodllm/analysis/purify.py` implemented the criterion
and nothing invoked it, so the per-source CFA existed as a library function rather than as a result.

The design (analysis/DESIGN_PER_SOURCE_CFA.md §4) is asymmetric on purpose, and the asymmetry has to
be stated rather than smoothed over:

  * the HUMAN side is settled and is NOT re-derived. It stays the published 24-item set
    (config.CONSTRUCT_ITEMS). That set was not reached by a single loading threshold — the design
    doc records items dropped at λ=0.647 while another was kept at 0.616 — so it reflects content and
    discriminant judgements, not one mechanical rule.
  * the GENERATED side IS purified, on its own responses, by the stated criterion (λ ≥ 0.40,
    iterative, floor of 3 items).

So the exhibit compares *the items each source's own measurement model keeps*. It is NOT "one
identical rule applied twice", and `retention_table` labels the human column accordingly so a reader
cannot mistake it for a mechanical comparison.

WHICH FRAME. Purification runs on each RUN separately, never on the run-averaged CSV. Averaging an
item across ten runs shrinks between-household variance, which inflates inter-item correlation and
would let the model's CFA retain nearly everything with high α — exactly the artefact the design
warns must not be reported as the model being more reliable than the humans. Per-run purification
also makes retention itself a measurable quantity: an item kept in 10/10 runs is a different claim
from one kept in 6/10.

    from floodllm.analysis.retention import retention_table
    table, per_run = retention_table("gemma_survey")
"""
import os
import warnings

import numpy as np
import pandas as pd

from floodllm import config
from floodllm.analysis.purify import PurifyResult, _std_loadings, purify
from floodllm.datasets import single_run_frame
from floodllm.paths import ARMS

# stats_providers is imported inside the function that needs it. It pulls in floodllm.sem, which
# imports semopy at module level, and a module-level semopy import breaks pytest's capture for the
# entire session when this file is imported at collection time (see the note in purify.py).

warnings.filterwarnings("ignore")


def _require_full_instrument(arm, items_by_con=None):
    """Refuse to build a retention exhibit from an arm that was never asked the full instrument.

    Every arm except the survey-faithful one elicited only the human-purified 24 items. Running the
    comparison on one of those would set the compared item set equal to the human retained set, so
    every human item is trivially "kept", the 13 held-out items never appear, and the table comes
    out looking entirely plausible while answering nothing. That degenerate table is precisely the
    circularity the per-source design exists to remove -- the model being handed the human's
    surviving items -- so it must fail loudly rather than render."""
    if items_by_con is not None:
        return                                    # caller passed an explicit set; their call
    if not ARMS[arm].get("full_instrument"):
        raise ValueError(
            f"arm {arm!r} was elicited on the human-purified 24 items, not the full instrument, so "
            f"a retained-set comparison against it is degenerate: the compared set would equal the "
            f"human retained set and every human item would be trivially 'kept'. Use a "
            f"full_instrument arm (see floodllm/paths.py), or pass items_by_con explicitly if you "
            f"really mean to compare on a narrower set.")


def _human_full_frame(path=None, items_by_con=None):
    """Human responses to ALL 37 items.

    build_survey_dataset selects only the purified 24 (constructs._used_item_columns), which is
    right for the published SEM and wrong here: the comparison needs the loading of every item the
    model was asked, including the 13 the human model dropped. Read straight from the survey, drop
    the Qualtrics label row, and coerce the full item set.

    The dropna here spans 37 columns where build_survey_dataset spans 24 + FE + INS, so the two
    could in principle retain different respondents. They do not today: the frozen survey has zero
    missingness across all of these columns, and both yield the same 937. tests assert n == 937 so a
    future divergence surfaces as a failure rather than as a quietly different human sample."""
    items_by_con = items_by_con or config.CONSTRUCT_ITEMS_FULL
    cols = [c for v in items_by_con.values() for c in v]
    from floodllm.datasets import _drop_excluded

    df = pd.read_csv(path or config.SURVEY_CSV, dtype=str).iloc[1:].reset_index(drop=True)
    df = _drop_excluded(df)          # same household build_survey_dataset drops
    out = df[cols].apply(pd.to_numeric, errors="coerce")
    return out.dropna().reset_index(drop=True)


def human_reference(items_full=None, items_published=None, survey_df=None):
    """The human side as a PurifyResult — the PUBLISHED set, with loadings from the full model.

    Not a purify() run. The published 24 are taken as given (design §4, "the human measurement model
    is final and is not re-derived"); the loadings are estimated on the full 37-item model purely so
    the comparison table can show what each item loaded at on the human side. An item outside the
    published set is recorded as dropped with that loading, which is what lets a reader see the very
    thing the design flags: some human drops have loadings well above the stated 0.40 bar."""
    items_full = items_full or config.CONSTRUCT_ITEMS_FULL
    items_published = items_published or config.CONSTRUCT_ITEMS
    df = _human_full_frame() if survey_df is None else survey_df

    loadings, n = _std_loadings(df, items_full)
    retained, dropped = {}, {}
    for con, items in items_full.items():
        # Ordered by items_full, which reproduces items_published's order only because the published
        # lists are ascending subsequences of the full ones. True today for all five constructs; if
        # either list is ever hand-reordered this stays correct as a SET but the display order would
        # follow the full list rather than the published one.
        keep = [i for i in items if i in items_published.get(con, [])]
        retained[con] = keep
        dropped[con] = [(i, loadings[con].get(i, float("nan"))) for i in items if i not in keep]
    return PurifyResult(retained=retained, dropped=dropped, loadings=loadings,
                        non_identifiable=[], trace=[], n=n)


_CACHE = {}


def _cache_key(arm, min_n, items_by_con):
    """Identity of a purification, including the state of the checkpoint it reads.

    Keying on the arm alone would be wrong while an arm is still being elicited: the checkpoint
    grows under us, and a cached result would keep reporting a run count and a retained set from
    before the newest run landed. Size and mtime change on every append, so a growing checkpoint
    misses the cache and re-purifies."""
    try:
        st = os.stat(ARMS[arm]["checkpoint"])
        stamp = (st.st_size, st.st_mtime_ns)
    except OSError:
        stamp = None        # unreadable: never serve a cached result for it
    # Resolve the default the same way generated_purification does. Leaving None as its own key
    # would split the cache between the caller that passes nothing (retained_items) and the one
    # that passes CONSTRUCT_ITEMS_FULL explicitly (retention_table), and they compute the same fit.
    resolved = items_by_con or config.CONSTRUCT_ITEMS_FULL
    items = tuple((c, tuple(v)) for c, v in sorted(resolved.items()))
    return (arm, min_n, items, stamp)


def generated_purification(arm, min_n=config.ANALYSIS_N, items_by_con=None, verbose=False):
    """Purify each COMPLETE run of an arm independently.

    Returns (per_run, runs): per_run is {run_id: PurifyResult}. A run is used only when it holds
    min_n households, so a partially-elicited run cannot contribute a measurement model estimated on
    a fraction of the sample and have it silently averaged in with complete ones.

    Results are memoised per (arm, min_n, item set, checkpoint state) for the life of the process.
    One SI build asks for the same arm's retained set from six places -- every LLM measurement
    table plus the footnote that discloses the item set -- and each ask was refitting all ten runs:
    measured at 8 purifications, 118 s of a 126 s build. Callers must treat the returned
    PurifyResults as READ-ONLY; they are now shared."""
    from floodllm.analysis.stats_providers import _complete_runs

    key = _cache_key(arm, min_n, items_by_con)
    if key[-1] is not None and key in _CACHE:
        return _CACHE[key]
    cfg = ARMS[arm]
    _require_full_instrument(arm, items_by_con)
    items_by_con = items_by_con or config.CONSTRUCT_ITEMS_FULL
    runs = _complete_runs(cfg["checkpoint"], min_n)
    if not runs:
        raise ValueError(
            f"arm {arm!r} has no run with {min_n} complete households yet, so there is nothing to "
            f"purify. Purification is a whole-sample measurement model; running it on a partial "
            f"run would report a retained set that the finished run would not reproduce.")
    per_run = {}
    for r in runs:
        frame = single_run_frame(arm, run_id=r)
        # _complete_runs counts raw checkpoint lines; single_run_frame then applies the stricter
        # per-item completeness filter, so a run can clear the gate and still yield fewer usable
        # households. Check the frame that will actually be fitted, not the count that let it in.
        if len(frame) < min_n:
            raise ValueError(
                f"run {r} of {arm!r} has {len(frame)} fully-parsed households after filtering but "
                f"the gate required {min_n}: purifying it would estimate the measurement model on "
                f"a different sample from the other runs and the retained sets would not be "
                f"comparable.")
        per_run[r] = purify(frame, items_by_con, verbose=verbose)
        if verbose:
            kept = sum(len(v) for v in per_run[r].retained.values())
            print(f"  run {r}: {kept}/{sum(len(v) for v in items_by_con.values())} items retained")
    if key[-1] is not None:
        _CACHE[key] = (per_run, runs)
    return per_run, runs


def _loading(result, con, item):
    """This item's standardised loading in one purification -- retained OR dropped.

    PurifyResult.loadings comes from the FINAL fit, which by construction contains only retained
    items, so a dropped item reads as NaN there. Reporting that as "not estimable" would be wrong
    and would empty the most informative column of the retained-set comparison: a dropped item was
    estimated, and the value it was estimated at is precisely why it was dropped. Fall back to the
    loading recorded at the moment of the drop."""
    lam = result.loadings.get(con, {}).get(item, float("nan"))
    if lam == lam:
        return lam
    for it, dropped_at in result.dropped.get(con, []):
        if it == item:
            return dropped_at
    return float("nan")


def retention_table(arm, min_n=config.ANALYSIS_N, items_by_con=None, survey_df=None):
    """The headline exhibit: per item, what the human model keeps and how often the model keeps it.

    Returns (table, per_run). One row per item:

      human_kept / human_loading   the published human model (NOT re-derived — see human_reference)
      gen_kept_runs / n_runs       how many of the arm's complete runs retained the item
      gen_loading_median           median standardised loading across those runs
      verdict                      both / human only / model only / neither

    `gen_kept_runs` is deliberately a count, not a boolean: an item retained in 4 of 10 runs is a
    real and reportable instability, and collapsing it to "kept" or "dropped" would hide it."""
    _require_full_instrument(arm, items_by_con)
    items_by_con = items_by_con or config.CONSTRUCT_ITEMS_FULL
    human = human_reference(items_full=items_by_con, survey_df=survey_df)
    per_run, runs = generated_purification(arm, min_n=min_n, items_by_con=items_by_con)

    rows = []
    for con, items in items_by_con.items():
        for item in items:
            kept_runs = sum(1 for r in runs if item in per_run[r].retained.get(con, []))
            lams = [_loading(per_run[r], con, item) for r in runs]
            lams = [x for x in lams if x == x]
            human_kept = item in human.retained.get(con, [])
            # STRICT majority. At exactly half (5 of 10) the item is NOT called kept: an item the
            # model's own measurement model retains only half the time has not earned a place in
            # its retained set, and rounding a coin-flip up would overstate agreement with the
            # human model. gen_kept_runs is reported alongside so the underlying split is never
            # hidden behind this boolean.
            gen_kept = kept_runs > len(runs) / 2
            rows.append({
                "construct": con,
                "item": item,
                "human_kept": human_kept,
                "human_loading": human.loadings.get(con, {}).get(item, float("nan")),
                "gen_kept_runs": kept_runs,
                "n_runs": len(runs),
                "gen_loading_median": float(np.median(lams)) if lams else float("nan"),
                "gen_loading_min": float(np.min(lams)) if lams else float("nan"),
                "gen_loading_max": float(np.max(lams)) if lams else float("nan"),
                "verdict": ("both" if human_kept and gen_kept else
                            "human only" if human_kept else
                            "model only" if gen_kept else "neither"),
            })
    table = pd.DataFrame(rows)

    # A construct the model could not identify in a given run is not the same as one whose items all
    # loaded well; carry it so the table cannot be read as if every construct estimated cleanly.
    nonident = {c: sum(1 for r in runs if c in per_run[r].non_identifiable) for c in items_by_con}
    table["gen_nonidentifiable_runs"] = table["construct"].map(nonident)
    return table, per_run


def retained_items(arm, run_id=None, min_n=config.ANALYSIS_N):
    """The item set an arm's OWN measurement model keeps: {construct: [items]}.

    `run_id` returns that run's retained set. The default returns the STRICT-MAJORITY set across all
    complete runs, which is what a figure should use: the paper reports one retained set per source,
    and a figure built from a single run's set would show items the reported table says were dropped.
    An item kept in exactly half the runs is not retained -- see retention_table."""
    per_run, runs = generated_purification(arm, min_n=min_n)
    if run_id is not None:
        return {c: list(v) for c, v in per_run[run_id].retained.items()}
    out = {}
    for con in per_run[runs[0]].retained:
        items = []
        for item in config.CONSTRUCT_ITEMS_FULL.get(con, per_run[runs[0]].retained[con]):
            if sum(1 for r in runs if item in per_run[r].retained.get(con, [])) > len(runs) / 2:
                items.append(item)
        out[con] = items
    return out


def retention_summary(table):
    """Per-construct counts, the shape a Methods paragraph or an SI table needs."""
    g = table.groupby("construct", sort=False)
    out = g.agg(n_items=("item", "size"),
                human_kept=("human_kept", "sum"),
                model_kept=("verdict", lambda s: int(((s == "both") | (s == "model only")).sum())),
                both=("verdict", lambda s: int((s == "both").sum())),
                human_only=("verdict", lambda s: int((s == "human only").sum())),
                model_only=("verdict", lambda s: int((s == "model only").sum())),
                neither=("verdict", lambda s: int((s == "neither").sum())),
                nonident_runs=("gen_nonidentifiable_runs", "max")).reset_index()
    return out
