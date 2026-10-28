"""The survey-faithful arm asks the instrument AS FIELDED; every other arm must not move.

config.ITEM_TEXT reproduces the published SM, which on seven items does not match the Qualtrics
export's label row -- the instrument respondents actually saw. Two of those differences are
substantive (Q25_5, Q25_8 were administered as "cost-effective"; the SM says "affordable"), sit in
CP, and therefore reach the CP->FI path.

The correction is applied to the survey-faithful arm ONLY. The committed arms were elicited under
the SM wording, and rewriting ITEM_TEXT in place would leave the code unable to reproduce the
prompts that produced their frozen data. These tests pin both halves of that.
"""

import re
from pathlib import Path

import pandas as pd
import pytest

from floodllm import config


def _administered_from_survey():
    """The item text as fielded, recovered from row 0 of the Qualtrics export.

    Row 0 is the question-text label row -- instrument metadata, not a respondent record, so it
    carries no PII. Matrix labels read '<block stem> - <n>. <item text>'."""
    if not Path(config.SURVEY_CSV).exists():
        pytest.skip("private fielded-instrument export absent")
    df = pd.read_csv(config.SURVEY_CSV, dtype=str, nrows=1)
    out = {}
    for col in df.columns:
        label = str(df.iloc[0][col])
        s = label.split(" - ")[-1] if " - " in label else label
        s = re.sub(r"^\s*\d+\s*[\.\)]?\s*", "", s.strip())
        out[col] = re.sub(r"\s+", " ", s).strip()
    return out


def _norm(s):
    return re.sub(r"\s+", " ", str(s or "").strip()).rstrip(".").lower()


ALL_37 = [c for cs in config.CONSTRUCT_ITEMS_FULL.values() for c in cs]


@pytest.mark.parametrize("col", ALL_37)
def test_survey_faithful_arm_asks_what_the_survey_asked(col):
    """Every one of the 37 items, checked against the fielded instrument itself rather than against
    a hardcoded expectation -- so this keeps holding if the override table is edited."""
    administered = _administered_from_survey()
    if not administered.get(col):
        pytest.skip(f"{col} has no label-row entry")
    assert _norm(config.administered_item_text()[col]) == _norm(administered[col]), (
        f"{col} would be asked as it appears in the published SM, not as it was administered")


def test_the_two_substantive_corrections_are_present():
    """Named explicitly: these are the ones that ask a different question, and a silent revert of
    either would be invisible in the parametrised test above if the CSV ever moved."""
    text = config.administered_item_text()
    assert "cost-effective" in text["Q25_5"] and "affordable" not in text["Q25_5"]
    assert "cost-effective" in text["Q25_8"] and "affordable" not in text["Q25_8"]


def test_the_transposed_pair_is_the_right_way_round():
    text = config.administered_item_text()
    assert "more satisfied" in text["Q21_10"]
    assert "more comfortable to stay" in text["Q21_11"]


def test_the_published_sm_wording_is_left_untouched():
    """The committed arms' source of truth must not be edited in place."""
    assert "affordable" in config.ITEM_TEXT["Q25_5"], (
        "config.ITEM_TEXT was edited; the frozen arms can no longer reproduce their own prompts")
    assert "affordable" in config.ITEM_TEXT["Q25_8"]
    assert config.ITEM_TEXT["Q21_10"] != config.ITEM_TEXT_ADMINISTERED["Q21_10"]


def test_the_override_touches_only_the_items_that_actually_differ():
    """A correction table that quietly grew would change items nobody reviewed."""
    administered = _administered_from_survey()
    genuinely_different = {c for c in ALL_37
                           if administered.get(c) and _norm(administered[c]) != _norm(config.ITEM_TEXT[c])}
    assert set(config.ITEM_TEXT_ADMINISTERED) == genuinely_different, (
        f"override table disagrees with the instrument: "
        f"extra={set(config.ITEM_TEXT_ADMINISTERED) - genuinely_different}, "
        f"missing={genuinely_different - set(config.ITEM_TEXT_ADMINISTERED)}")


def test_committed_arms_render_byte_identical_prompts():
    """The invariant the whole per-arm approach exists to protect. Renders the full default-arm
    prompt corpus and compares against the digest measured before any of this work began."""
    import hashlib

    import numpy as np

    from floodllm.personas import build_profiles, load_survey
    from floodllm.prompts import (build_action_prompt, build_measurement_prompt,
                                  build_persona_prompt)

    if not Path(config.SURVEY_CSV).exists():
        pytest.skip("private frozen prompt corpus absent")
    df = load_survey()
    profiles = []
    for group in config.GROUPS:
        profiles += build_profiles(df, group, 30, np.random.RandomState(42))

    h = hashlib.sha256()
    for profile in profiles:
        persona = build_persona_prompt(profile)
        h.update(persona.encode())
        for construct in config.CONSTRUCTS:
            if construct == "FE":
                continue
            items = [(c, config.ITEM_TEXT[c]) for c in config.CONSTRUCT_ITEMS[construct]]
            for variant in ("itemwise", "itemwise_nothink"):
                h.update(build_measurement_prompt(
                    persona, items, variant=variant, construct=construct).encode())
        h.update(build_action_prompt(persona, False).encode())

    assert h.hexdigest() == "b4389eeeb25fbfa3be1675dc2a9f0b312f2448fda57e62b2789ae065c3695edd", (
        "the committed arms' rendered prompts changed; their frozen data is no longer reproducible")


def test_elicit_defaults_to_the_published_wording():
    """elicit_one_run's item_text parameter must default to ITEM_TEXT, not to the corrections."""
    import inspect

    from floodllm.elicit import elicit_one_run

    assert inspect.signature(elicit_one_run).parameters["item_text"].default is None
