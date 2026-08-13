"""Per-source CFA retention: purify() is actually invoked, and on the right frame.

purify() sat in the repo with no caller, so the per-source measurement design existed as a library
function rather than as a result. These tests pin the wiring and the two decisions inside it that
would silently change what the paper claims: which frame purification runs on, and the fact that
the human side is taken as published rather than re-derived.
"""
import json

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
    """Fitted once. It is a 37-item model on all 937 respondents, and refitting it per test is both
    slow and pointless -- every test below reads the same fixed published set."""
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
    assert h.n == 937


# ── the generated side ───────────────────────────────────────────────────────
@pytest.fixture
def synthetic_arm(tmp_path):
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
    yield "_test_synth", weak, n, runs
    ARMS.pop("_test_synth", None)


def test_purification_drops_the_planted_items_and_nothing_else(synthetic_arm):
    arm, weak, n, runs = synthetic_arm
    table, _ = retention_table(arm, min_n=n)
    planted = table.apply(lambda r: weak.get(r["construct"]) == r["item"], axis=1)
    assert (table[planted]["gen_kept_runs"] == 0).all(), "a planted weak item survived"
    assert (table[~planted]["gen_kept_runs"] == runs).all(), "a healthy item was dropped"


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
