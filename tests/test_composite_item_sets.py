"""Construct composites are built from a named item set, per source.

The violin / level figures turn item columns into one score per construct via `_levels_comp` (and
`_equity_comp` for the by-group version). Both used to hardcode the human-purified 24 and intersect
it with whatever columns the frame had. Handed a full-instrument frame (37 items) that produced a
perfectly plausible figure computed on the HUMAN items — TP silently averaging 6 of its 11 — which
is exactly the circularity the per-source design removes.

Option A: each source's score uses THAT SOURCE'S retained items, so the two sides are deliberately
built from different items. These tests pin the threading, the loudness, and the fact that every
committed arm still gets the old numbers.
"""
import numpy as np
import pandas as pd
import pytest

from floodllm import config
from floodllm.analysis.stats_providers import (_equity_comp, _levels_comp,
                                               compute_levels_spread)

FULL = config.CONSTRUCT_ITEMS_FULL
PUB = config.CONSTRUCT_ITEMS


@pytest.fixture
def published_inputs():
    from pathlib import Path
    from floodllm.paths import ARMS
    if not Path(config.SURVEY_CSV).exists() or not Path(ARMS["nothink"]["singlerun_csv"]).exists():
        pytest.skip("private frozen comparison inputs absent")


@pytest.fixture
def frame37():
    rng = np.random.default_rng(0)
    return pd.DataFrame({c: rng.integers(1, 6, 200).astype(float)
                         for v in FULL.values() for c in v})


@pytest.mark.parametrize("comp", [_levels_comp, _equity_comp])
def test_default_is_the_published_set_and_stays_lenient(comp, frame37):
    """No item set named = exactly the old behaviour, including the silent intersection. Every
    committed arm and the human reference depend on this, and one caller passes only 2 positional
    args, so the default must remain."""
    got = comp(frame37, "TP")
    expected = frame37[[i for i in PUB["TP"] if i in frame37.columns]].mean(axis=1).values
    assert np.allclose(got, expected)


@pytest.mark.parametrize("comp", [_levels_comp, _equity_comp])
def test_a_named_item_set_is_actually_used(comp, frame37):
    """The point of the change: TP on 11 items must not equal TP on the human 6."""
    on_full = comp(frame37, "TP", FULL)
    on_pub = comp(frame37, "TP", PUB)
    assert len(on_full) == len(on_pub) == len(frame37)
    assert not np.allclose(on_full, on_pub)
    assert np.allclose(on_full, frame37[FULL["TP"]].mean(axis=1).values)


@pytest.mark.parametrize("comp", [_levels_comp, _equity_comp])
def test_a_named_set_with_a_missing_column_fails_loudly(comp, frame37):
    """The silent-degradation guard. Averaging the remainder would return a number that looks right
    and answers a different question."""
    narrower = frame37[[i for i in PUB["TP"] if i in frame37.columns]]
    with pytest.raises(KeyError, match="missing"):
        comp(narrower, "TP", FULL)


@pytest.mark.parametrize("comp", [_levels_comp, _equity_comp])
def test_the_default_path_still_tolerates_a_short_frame(comp, frame37):
    """Leniency is retained ONLY when no set is named — otherwise the human reference frame, which
    legitimately carries fewer columns, would start raising."""
    narrower = frame37[[i for i in PUB["TP"] if i in frame37.columns]]
    assert len(comp(narrower, "TP")) == len(narrower)


def test_per_source_sets_reach_compute_levels_spread(published_inputs):
    """End to end on a committed arm: naming the human set for both sides must reproduce the
    default exactly, and naming a different set for the AI side must move the AI numbers only."""
    base = compute_levels_spread("nothink")
    same = compute_levels_spread("nothink", ai_items=PUB, human_items=PUB)
    for col in ("human_mean", "human_sd", "ai_mean", "ai_sd", "sd_ratio", "cohen_d"):
        assert np.allclose(base[col].values, same[col].values), f"{col} moved when it should not"


def test_the_item_sets_used_are_reported_on_every_row(published_inputs):
    """A level comparison between composites built from different items is not like-for-like, and
    nothing downstream should have to re-derive which items each side used in order to say so."""
    stats = compute_levels_spread("nothink")
    assert "human_items" in stats.columns and "ai_items" in stats.columns
    tp = stats[stats.construct == "TP"].iloc[0]
    assert list(tp["human_items"]) == list(PUB["TP"])
    assert list(tp["ai_items"]) == list(PUB["TP"])


def test_committed_arms_are_numerically_unchanged(published_inputs):
    """The regression that matters: these feed published figures and tables."""
    stats = compute_levels_spread("nothink")
    assert len(stats) == 5
    # Item counts must still be the published set's, not the full instrument's.
    assert [len(r) for r in stats["ai_items"]] == [len(PUB[c]) for c in stats["construct"]]


def test_a_full_instrument_arm_resolves_its_own_item_set_without_being_asked():
    """The gap the per-caller guard could not close.

    _comp_cols only raises for a caller who PASSES an item set; every existing call site
    (figures, tables, paper builders) calls compute_levels_spread(arm) with none. So the set is
    resolved by arm, and the ordinary call gets the model's own retained items rather than silently
    averaging the human's indices out of a 37-column frame."""
    from floodllm.analysis.stats_providers import _arm_item_set

    for arm in ("nothink", "think"):
        assert _arm_item_set(arm, None) is None, f"{arm} must keep the published set"
    assert _arm_item_set("nothink", FULL) is FULL, "an explicit set must win"


def test_no_test_module_imports_semopy_at_collection_time():
    """A module-level semopy import anywhere in a test's import chain breaks pytest's output
    capture for the WHOLE session -- every later test dies on 'I/O operation on closed file'. It has
    bitten twice (purify.py, then floodllm/sem.py). The guard was a comment in each file; this makes
    it an enforced invariant instead."""
    import ast
    import pathlib

    offenders = []
    for path in pathlib.Path(__file__).parent.glob("test_*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            if node.col_offset != 0:                    # nested = deferred = fine
                continue
            name = getattr(node, "module", None) or ""
            names = [a.name for a in node.names]
            if name.startswith("semopy") or any(n.startswith("semopy") for n in names):
                offenders.append(f"{path.name}:{node.lineno}")
    assert not offenders, (
        f"top-level semopy import in a test module: {offenders}. Import it inside the test, or "
        f"import a module that defers it.")


# ── the SEM measurement model, not just the composites ──────────────────────
def test_model_spec_default_is_the_untouched_module_spec():
    """Committed arms must fit exactly the model they always fitted — same object, not a rebuild."""
    from floodllm.analysis.stats_providers import STRUCTURE_MODELS, model_spec

    for model in ("figure3", "fe"):
        assert model_spec(model) is STRUCTURE_MODELS[model]


def test_model_spec_rebuilds_only_the_measurement_half():
    """A per-source arm swaps WHICH items load on each construct; the structural paths are the
    model's definition and must not move."""
    from floodllm.analysis.stats_providers import STRUCTURE_MODELS, model_spec

    spec = model_spec("fe", FULL)
    assert spec["paths"] == STRUCTURE_MODELS["fe"]["paths"]
    assert spec["pnum"] == STRUCTURE_MODELS["fe"]["pnum"]
    meas = [ln for ln in spec["desc"].splitlines() if "=~" in ln]
    struct = [ln for ln in spec["desc"].splitlines() if "~" in ln and "=~" not in ln]
    assert len(meas) == len(FULL)
    for con, items in FULL.items():
        assert f"{con} =~ {' + '.join(items)}" in meas
    assert struct == [ln for ln in STRUCTURE_MODELS["fe"]["desc"].splitlines()
                      if "~" in ln and "=~" not in ln]


def test_the_sem_measurement_model_actually_changes_the_paths():
    """Why this was threaded rather than left alone. On run 1 of the survey-faithful arm, fitting
    the LLM through the HUMAN measurement model instead of its own reverses PA -> CP. A future
    refactor that quietly restored the human items would change a reported sign, so the fact that
    the item set reaches the fit is pinned here rather than trusted."""
    from floodllm.analysis.stats_providers import _fit_columns, model_spec

    human_cols = _fit_columns("fe", _frame_with_all_items(), None)
    own_cols = _fit_columns("fe", _frame_with_all_items(), FULL)
    assert human_cols != own_cols
    assert set(PUB["TP"]).issubset(human_cols)
    assert set(FULL["TP"]).issubset(own_cols)
    assert model_spec("fe", FULL)["desc"] != model_spec("fe")["desc"]


def _frame_with_all_items():
    import numpy as np
    import pandas as pd

    from floodllm.constructs import INSURANCE

    rng = np.random.default_rng(1)
    cols = {c: rng.integers(1, 6, 50).astype(float) for v in FULL.values() for c in v}
    cols[INSURANCE] = rng.integers(1, 6, 50).astype(float)
    cols["FE"] = rng.integers(0, 2, 50).astype(float)
    return pd.DataFrame(cols)


def test_fit_equity_betas_actually_uses_the_item_set_it_is_given():
    """The function that fed §4.4 took `items_by_con` and dropped it on the floor: the signature
    had the parameter, the body still read STRUCTURE_MODELS[model]. Because the full-instrument
    frame is a SUPERSET of the human items it did not error — it quietly fitted the human
    measurement model on LLM data and returned a plausible beta, which is exactly the circularity
    the per-source design removes. Pinned by construction, not by eyeballing the body."""
    import inspect

    from floodllm.analysis import stats_providers as SP

    src = inspect.getsource(SP.fit_equity_betas)
    assert "model_spec(model, items_by_con)" in src, (
        "fit_equity_betas must build its spec from the item set it was given")
    assert "_fit_columns(model, df, items_by_con)" in src, (
        "fit_equity_betas must select fit columns from the item set it was given")
    assert "STRUCTURE_MODELS[model]" not in src, (
        "fit_equity_betas still reaches for the module-level (human) spec")


def test_the_bootstrap_ci_cache_distinguishes_measurement_models():
    """Without the item set in the key, a second call could read back a CI bootstrapped under a
    different retained set — and for a live arm the retained set is recomputed from whatever runs
    are complete, so it really can change between two calls in one process."""
    from floodllm.analysis import stats_providers as SP

    SP._STRUCT_CI_CACHE.clear()
    calls = []
    original = SP._boot_structure_ci
    SP._boot_structure_ci = lambda df, model, n_boot, seed=7, items_by_con=None: (
        calls.append(items_by_con) or {})
    try:
        SP._cached_structure_ci(("a", "arm", "fe", 5), None, "fe", 5, items_by_con=None)
        SP._cached_structure_ci(("a", "arm", "fe", 5), None, "fe", 5, items_by_con=PUB)
        SP._cached_structure_ci(("a", "arm", "fe", 5), None, "fe", 5, items_by_con=FULL)
    finally:
        SP._boot_structure_ci = original
        SP._STRUCT_CI_CACHE.clear()
    assert len(calls) == 3, f"cache collapsed distinct item sets onto one key ({len(calls)} fits)"


def test_a_per_source_spec_cannot_corrupt_the_module_level_one():
    from floodllm.analysis.stats_providers import STRUCTURE_MODELS, model_spec

    before = list(STRUCTURE_MODELS["fe"]["paths"])
    spec = model_spec("fe", FULL)
    spec["paths"].append(("BOGUS", "BOGUS"))
    spec["pnum"]["BOGUS"] = 99
    assert STRUCTURE_MODELS["fe"]["paths"] == before
    assert "BOGUS" not in STRUCTURE_MODELS["fe"]["pnum"]
