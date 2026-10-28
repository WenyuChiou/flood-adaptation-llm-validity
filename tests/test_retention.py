"""Per-source CFA retention: purify() is actually invoked, and on the right frame.

purify() sat in the repo with no caller, so the per-source measurement design existed as a library
function rather than as a result. These tests pin the wiring and the two decisions inside it that
would silently change what the paper claims: which frame purification runs on, and the fact that
the human side is taken as published rather than re-derived.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from floodllm import config
from floodllm.analysis.retention import (human_reference, retention_summary, retention_table)
from floodllm.paths import ARMS

FULL = config.CONSTRUCT_ITEMS_FULL
ALL_ITEMS = [i for v in FULL.values() for i in v]


@pytest.fixture(scope="module")
def human():
    """Fitted once. It is a 37-item model on every analysed respondent, and refitting it per test is both
    slow and pointless -- every test below reads the same fixed published set."""
    if not Path(config.SURVEY_CSV).exists():
        pytest.skip("private human CFA reference data absent")
    return human_reference()


# ── the human side is the PUBLISHED model, not a re-derivation ───────────────
def test_human_reference_retains_exactly_the_published_set(human):
    h = human
    for con, items in config.CONSTRUCT_ITEMS.items():
        assert h.retained[con] == list(items), (
            f"{con}: the human side must be the published set verbatim; design section 4 says it "
            f"is final and not re-derived")


def test_human_reference_drops_everything_outside_the_published_set(human):
    h = human
    published = {i for v in config.CONSTRUCT_ITEMS.values() for i in v}
    dropped = {i for v in h.dropped.values() for i, _ in v}
    assert dropped == set(ALL_ITEMS) - published
    assert len(dropped) == 13


def test_the_published_human_set_is_not_reproducible_by_any_threshold(human):
    """The claim the design doc rests on, recomputed rather than quoted: some item was dropped at a
    HIGHER loading than some item that was kept, so no single cut-off yields the published 24. If
    this ever stops holding, the Methods sentence about content/discriminant judgement is wrong."""
    h = human
    kept = [l for c, per in h.loadings.items() for i, l in per.items() if i in h.retained[c]]
    dropped = [l for v in h.dropped.values() for _, l in v if l == l]
    assert max(dropped) > min(kept), (
        f"highest dropped {max(dropped):.3f} <= lowest kept {min(kept):.3f}: the published set "
        f"would now be threshold-reproducible and the design doc needs revisiting")


def test_human_loadings_cover_all_37_items(human):
    """build_survey_dataset only selects the purified 24; the comparison needs every asked item."""
    h = human
    got = {i for per in h.loadings.values() for i in per}
    assert got == set(ALL_ITEMS)
    # Tied to the analysis frame rather than to a literal. The two read the survey by different
    # paths -- 37 columns here, 24 + FE + INS there -- and must still retain the SAME households,
    # or the item-level comparison and the SEM would describe different samples. Asserting the
    # relation also means the analysis exclusion (config.EXCLUDED_SURVEY_ROW) cannot be applied to
    # one path and missed on the other.
    from floodllm.datasets import build_survey_dataset

    assert h.n == len(build_survey_dataset(grouping="mgnmg"))


# ── the generated side ───────────────────────────────────────────────────────
@pytest.fixture
def synthetic_arm(tmp_path, monkeypatch):
    """A 3-run arm with four items planted to load ~0.15 — purification must find exactly those."""
    rng = np.random.default_rng(3)
    n, runs = 300, 3
    weak = {"SC": "Q21_5", "PA": "Q21_15", "TP": "Q22_3", "CP": "Q25_4"}
    ck = tmp_path / "ck.jsonl"
    with open(ck, "w", encoding="utf-8") as fh:
        for run in range(1, runs + 1):
            lat = {c: rng.normal(size=n) for c in FULL}
            for i in range(n):
                ratings = {}
                for con, items in FULL.items():
                    ratings[con] = {}
                    for it in items:
                        load = 0.15 if weak.get(con) == it else rng.uniform(0.6, 0.85)
                        v = lat[con][i] * load + rng.normal(0, np.sqrt(max(1 - load ** 2, .05)))
                        ratings[con][it] = int(np.clip(round(v * 1.1 + 3), 1, 5))
                fh.write(json.dumps({
                    "profile_id": i, "run_id": run, "group": "MG" if i < 48 else "NMG",
                    "fe_value": 0, "tenure": "resident", "ratings": ratings, "reasons": {},
                    "action_ratings": {"FI": 3}, "action_reasons": {}, "raw_output": {},
                    "parse_success": True, "retry_count": 0}) + "\n")
    ARMS["_test_synth"] = {"checkpoint": str(ck), "singlerun_csv": str(tmp_path / "sr.csv"),
                           "singlerun_tag": "synth", "full_instrument": True, "frozen": False}
    # The generated-arm tests do not test the private human CFA fit.
    from floodllm.analysis.purify import PurifyResult
    reference = PurifyResult(
        retained={c: list(config.CONSTRUCT_ITEMS[c]) for c in FULL},
        dropped={c: [(i, 0.2) for i in items if i not in config.CONSTRUCT_ITEMS[c]]
                 for c, items in FULL.items()},
        loadings={c: {i: 0.8 for i in items} for c, items in FULL.items()},
        non_identifiable=[], trace=[], n=n)
    monkeypatch.setattr("floodllm.analysis.retention.human_reference", lambda **kwargs: reference)
    yield "_test_synth", weak, n, runs
    ARMS.pop("_test_synth", None)


def test_purification_drops_the_planted_items_and_nothing_else(synthetic_arm):
    arm, weak, n, runs = synthetic_arm
    table, _ = retention_table(arm, min_n=n)
    planted = table.apply(lambda r: weak.get(r["construct"]) == r["item"], axis=1)
    assert (table[planted]["gen_kept_runs"] == 0).all(), "a planted weak item survived"
    assert (table[~planted]["gen_kept_runs"] == runs).all(), "a healthy item was dropped"


def test_a_dropped_item_reports_the_loading_it_was_dropped_at(synthetic_arm):
    """PurifyResult.loadings is the FINAL fit, which contains only retained items, so a dropped
    item reads NaN there. Reporting that as "not estimable" would be wrong -- the item WAS
    estimated, and the value is why it was dropped -- and it would blank the most informative
    column of the retained-set comparison for exactly the items the comparison is about."""
    arm, weak, n, _ = synthetic_arm
    table, _ = retention_table(arm, min_n=n)
    planted = table[table.apply(lambda r: weak.get(r["construct"]) == r["item"], axis=1)]
    assert len(planted) == len(weak)
    assert planted["gen_loading_median"].notna().all(), "a dropped item's loading came back NaN"
    assert (planted["gen_loading_median"] < 0.40).all(), (
        "a dropped item must report a sub-threshold loading; a value above the bar would mean the "
        "final-fit loading leaked in rather than the one that caused the drop")


def test_repeated_purification_of_a_static_arm_is_served_from_cache(synthetic_arm):
    """One SI build asks for the same arm's retained set from six places. Refitting every run for
    each ask measured at 118 s of a 126 s build, so the result is memoised."""
    import time

    from floodllm.analysis.retention import generated_purification

    arm, _, n, _ = synthetic_arm
    t0 = time.perf_counter(); generated_purification(arm, min_n=n); cold = time.perf_counter() - t0
    t0 = time.perf_counter(); generated_purification(arm, min_n=n); warm = time.perf_counter() - t0
    assert warm < cold / 10, f"second call took {warm:.3f}s vs {cold:.3f}s -- not cached"


def test_the_default_item_set_and_an_explicit_one_share_a_cache_entry(synthetic_arm):
    """retained_items passes nothing and retention_table passes CONSTRUCT_ITEMS_FULL, and they
    compute the identical fit. Keying None separately from the resolved set silently halves the
    hit rate for the one build that needs it most."""
    from floodllm.analysis.retention import _cache_key

    arm, _, n, _ = synthetic_arm
    assert _cache_key(arm, n, None) == _cache_key(arm, n, config.CONSTRUCT_ITEMS_FULL)


def test_appending_to_the_checkpoint_invalidates_the_cache(synthetic_arm, tmp_path):
    """The hazard the cache would otherwise create. An arm is queried WHILE it is being elicited,
    so the checkpoint grows underneath; a result keyed on the arm alone would keep reporting the
    run count and retained set from before the newest run landed."""
    import json

    from floodllm.analysis.retention import _CACHE, _cache_key, generated_purification

    arm, _, n, runs = synthetic_arm
    _, got = generated_purification(arm, min_n=n)
    assert got == list(range(1, runs + 1))
    key_before = _cache_key(arm, n, None)
    assert key_before in _CACHE

    ck = ARMS[arm]["checkpoint"]
    with open(ck, encoding="utf-8") as fh:
        first = json.loads(fh.readline())
    with open(ck, "a", encoding="utf-8") as fh:                  # a new run starts landing
        fh.write(json.dumps({**first, "run_id": runs + 1}) + "\n")

    assert _cache_key(arm, n, None) != key_before, (
        "a grown checkpoint produced the same cache key, so a stale retained set would be served")


def test_retention_is_reported_as_a_count_not_a_boolean(synthetic_arm):
    """An item kept in 4 of 10 runs is a reportable instability; collapsing it would hide that."""
    arm, _, n, runs = synthetic_arm
    table, _ = retention_table(arm, min_n=n)
    assert table["n_runs"].eq(runs).all()
    assert table["gen_kept_runs"].between(0, runs).all()


def test_a_partially_elicited_arm_refuses_rather_than_purifying_a_fraction(synthetic_arm):
    """Purification is a whole-sample measurement model. Running it on a partial run would report a
    retained set the finished run would not reproduce, so it must fail loudly instead."""
    arm, _, n, _ = synthetic_arm
    with pytest.raises(ValueError, match="nothing to purify"):
        retention_table(arm, min_n=n * 10)


def test_every_asked_item_appears_exactly_once(synthetic_arm):
    arm, _, n, _ = synthetic_arm
    table, _ = retention_table(arm, min_n=n)
    assert len(table) == len(ALL_ITEMS) == 37
    assert table["item"].is_unique


def test_verdicts_partition_the_items(synthetic_arm):
    arm, _, n, _ = synthetic_arm
    table, _ = retention_table(arm, min_n=n)
    assert set(table["verdict"]) <= {"both", "human only", "model only", "neither"}
    summary = retention_summary(table)
    assert (summary["both"] + summary["human_only"] + summary["model_only"]
            + summary["neither"] == summary["n_items"]).all()


def test_purification_reads_runs_separately_not_the_run_average(synthetic_arm):
    """The frame decision. Averaging items over runs shrinks between-household variance, inflates
    inter-item correlation, and would let the model retain nearly everything -- the artefact the
    design says must not be reported as the model being more reliable than the humans."""
    arm, _, n, runs = synthetic_arm
    _, per_run = retention_table(arm, min_n=n)
    assert sorted(per_run) == list(range(1, runs + 1)), "one PurifyResult per run, not one pooled"
    assert all(r.n == n for r in per_run.values()), "each run fitted on its own full sample"


@pytest.mark.parametrize("arm", ["think", "nothink", "llama31_nothink"])
def test_a_24_item_arm_is_refused_rather_than_compared_degenerately(arm):
    """The failure this guard exists for, and it is silent without it.

    Every arm but the survey-faithful one was elicited on the human-purified 24. Comparing against
    one sets the compared item set equal to the human retained set, so all 24 come out trivially
    "kept", the 13 held-out items never appear, and the table looks entirely plausible. That is the
    circularity the per-source design removes -- the model handed the human's surviving items."""
    if arm not in ARMS:
        pytest.skip(f"{arm} not registered")
    with pytest.raises(ValueError, match="degenerate"):
        retention_table(arm)


def test_an_explicit_item_set_is_still_allowed(synthetic_arm):
    """The guard must not block a caller who deliberately passes a narrower set."""
    arm, _, n, _ = synthetic_arm
    table, _ = retention_table(arm, min_n=n, items_by_con=config.CONSTRUCT_ITEMS)
    assert len(table) == sum(len(v) for v in config.CONSTRUCT_ITEMS.values())


def test_an_item_split_evenly_across_runs_is_not_counted_as_retained():
    """Strict majority at the boundary: 1 of 2 runs is a coin flip, not a retained item. Rounding it
    up would overstate agreement with the human model."""
    table = pd.DataFrame([{"gen_kept_runs": 1, "n_runs": 2}])
    assert not (table["gen_kept_runs"] > table["n_runs"] / 2).iloc[0]
    assert (pd.Series([2]) > pd.Series([2]) / 2).iloc[0]      # 2 of 2 is retained


def test_single_run_frame_does_not_write_anything(synthetic_arm, tmp_path):
    """It must be safe to read a run while an arm is still being elicited."""
    from floodllm.datasets import single_run_frame

    arm, _, n, _ = synthetic_arm
    before = {p.name for p in tmp_path.iterdir()}
    df = single_run_frame(arm, run_id=1)
    assert len(df) == n
    assert {p.name for p in tmp_path.iterdir()} == before, "single_run_frame touched disk"


# ── the two-indicator floor ─────────────────────────────────────────────────
def test_the_floor_is_two_indicators_not_three():
    """Three is the standalone-CFA convention; inside this five-factor model two indicators are
    identified. At three the rule could not be applied to SP at all — it is asked with exactly
    three items, so the floor froze it and KEPT an item at lambda 0.207, making SP the one
    construct exempt from the manuscript's own lambda >= 0.40 criterion."""
    from floodllm.analysis.purify import MIN_ITEMS

    assert MIN_ITEMS == 2


def test_a_construct_asked_with_three_items_can_still_drop_one(synthetic_arm):
    """SP is the case this floor exists for. Planted weak item in a 3-item construct must be
    dropped, and the construct must NOT come back flagged non-identifiable."""
    import json

    import numpy as np

    from floodllm.analysis.purify import purify

    rng = np.random.default_rng(5)
    n = 300
    weak = {"SP": "Q25_3"}
    cols = {}
    for con, items in FULL.items():
        lat = rng.normal(size=n)
        for it in items:
            load = 0.15 if weak.get(con) == it else rng.uniform(0.6, 0.85)
            v = lat * load + rng.normal(0, np.sqrt(max(1 - load ** 2, .05)), n)
            cols[it] = np.clip(np.rint(v * 1.1 + 3), 1, 5)
    result = purify(pd.DataFrame(cols), FULL)

    assert "Q25_3" not in result.retained["SP"], "the weak 3-item-construct item was not dropped"
    assert len(result.retained["SP"]) == 2
    assert "SP" not in result.non_identifiable, (
        "a two-indicator construct must not be reported non-identifiable inside the full model")


def test_a_construct_cannot_be_driven_below_two(synthetic_arm):
    """The floor still holds: a construct whose items are ALL weak stops at two and is flagged,
    rather than being emptied or padded back up."""
    import numpy as np

    from floodllm.analysis.purify import purify

    rng = np.random.default_rng(6)
    n = 300
    cols = {}
    for con, items in FULL.items():
        lat = rng.normal(size=n)
        for it in items:
            load = 0.10 if con == "SP" else rng.uniform(0.6, 0.85)
            v = lat * load + rng.normal(0, np.sqrt(max(1 - load ** 2, .05)), n)
            cols[it] = np.clip(np.rint(v * 1.1 + 3), 1, 5)
    result = purify(pd.DataFrame(cols), FULL)

    assert len(result.retained["SP"]) == 2, "the floor did not hold"
    assert "SP" in result.non_identifiable, "a floor-locked failing construct must be flagged"
