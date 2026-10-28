"""Invariants of the arm registry, which nothing checked.

floodllm/paths.py:ARMS decides where an elicitation writes and what instrument it asks. Both are
silent when wrong: a duplicated checkpoint path sends a new arm's records into a finished arm's
file, and an arm that differs from its comparison partner on the instrument produces a difference
the paper would read as a model effect. Neither shows up as an error.
"""
import pytest

from floodllm import paths
from floodllm.cli import _thinking_mode_for_prompt_variant
from floodllm.personas import build_profile, load_survey

ARMS = paths.ARMS

# The two cue ablations and the arm they are cut against. Their whole purpose is to differ from it
# in ONE respect -- the persona -- so the instrument keys are the ones that must not drift.
ABLATION_ARMS = ["gemma_noperp_full37", "gemma_noflood_full37"]
INSTRUMENT_KEYS = ["full_instrument", "prompt_variant", "run_major", "num_predict", "item_text"]


@pytest.mark.parametrize("arm", ABLATION_ARMS)
def test_score_only_ablation_prompts_disable_backend_thinking(arm):
    """Regression: these arm names omit 'nothink', but their prompt protocol does not."""
    assert _thinking_mode_for_prompt_variant(ARMS[arm]["prompt_variant"]) == "disabled"


def test_reasoning_prompt_keeps_backend_default_thinking_mode():
    assert _thinking_mode_for_prompt_variant("itemwise") == "auto"


@pytest.mark.parametrize("key", ["checkpoint", "runavg_csv", "singlerun_csv", "usage_json",
                                 "run_meta_dir", "singlerun_tag"])
def test_no_two_arms_share_an_output_path_or_tag(key):
    """A collision here overwrites data that took days to elicit, and resume would treat the other
    arm's records as its own progress."""
    seen = {}
    for name, cfg in ARMS.items():
        v = cfg.get(key)
        if v is None:
            continue
        assert v not in seen, f"{name} and {seen[v]} both use {key}={v!r}"
        seen[v] = name


def test_every_arm_declares_where_it_writes():
    for name, cfg in ARMS.items():
        assert cfg.get("checkpoint"), f"{name} has no checkpoint path"
        assert cfg.get("singlerun_tag"), f"{name} has no singlerun_tag"


def test_old_and_new_sonnet_arms_cannot_be_confused():
    old = ARMS["sonnet46_nothink"]
    new = ARMS["sonnet_full37"]
    assert old["legacy"] is True
    assert old["instrument_scope"] == "human_retained_24"
    assert not old.get("full_instrument")
    assert new["legacy"] is False
    assert new["instrument_scope"] == "fielded_full37"
    assert new["full_instrument"] is True
    assert new["model"] == "claude-sonnet-4-6"
    assert new["temperature"] == 0.7
    assert new["top_k"] == 64


def test_a_model_locked_arm_rejects_a_conflicting_cli_override():
    from types import SimpleNamespace
    from floodllm.cli import CliError, _resolve_elicitation_model

    args = SimpleNamespace(arm="sonnet_full37", model=None, mock=False)
    assert _resolve_elicitation_model(args, ARMS["sonnet_full37"]) == "claude-sonnet-4-6"
    args.model = "claude-sonnet-5"
    with pytest.raises(CliError, match="locks model"):
        _resolve_elicitation_model(args, ARMS["sonnet_full37"])


def test_the_registry_does_not_misdescribe_the_wording_an_arm_asks():
    """`item_text` DESCRIBES; it does not configure.

    The wording is chosen by full_instrument alone -- elicit.py: `item_text =
    config.administered_item_text() if full_instrument else None` -- so setting the key to anything
    else on a 37-item arm changes nothing and leaves the registry asserting something false about
    what was asked. Since the registry is what a reader consults to learn what an arm did, a label
    that cannot be true is worth failing on even though no behaviour depends on it."""
    for name, cfg in ARMS.items():
        if cfg.get("full_instrument"):
            assert cfg.get("item_text") == "administered", (
                f"{name} is a full-instrument arm, so it asks the administered wording whatever "
                f"this key says; the key claims {cfg.get('item_text')!r}")


@pytest.mark.parametrize("arm", ABLATION_ARMS)
def test_ablation_arms_match_their_reference_on_everything_but_the_persona(arm):
    """The Discussion figure attributes a panel difference to the removed cue. That reading only
    holds if the panels agree on the instrument, so a drift here silently changes what the figure
    means rather than breaking it."""
    base = ARMS["gemma_full37"]
    differs = [k for k in INSTRUMENT_KEYS if ARMS[arm].get(k) != base.get(k)]
    assert not differs, f"{arm} differs from gemma_full37 on {differs}, which is not the persona"
    assert ARMS[arm].get("ablation"), f"{arm} is an ablation arm with no ablation set"


@pytest.mark.parametrize("arm,expected", [("gemma_noperp_full37", "no_persona"),
                                          ("gemma_noflood_full37", "no_flood")])
def test_the_ablation_actually_strips_what_it_names(arm, expected, synthetic_survey):
    """Reading the key proves the config, not the prompt. no_persona must leave the body empty and
    no_flood must remove the flood cue while KEEPING the true flood-experience value, which stays
    the SEM's exogenous node -- dropping that too would change the model, not the prompt."""
    assert ARMS[arm]["ablation"] == expected
    survey = synthetic_survey
    # The SAME household both times. build_profiles(cap=1) draws a fresh sample per call, so
    # comparing two of those compares two different people -- and personas vary in length on their
    # own, because a missing survey value omits its sentence rather than defaulting one. An earlier
    # version of this test did exactly that and failed on a household that simply had more to say.
    row = next(r for _, r in survey.iterrows()
               if build_profile(r, "MG", 0).fe_value == 1)
    intact = build_profile(row, "MG", 0)
    cut = build_profile(row, "MG", 0, ablation=expected)

    assert intact.persona_lines, "the intact arm should describe the household"
    assert any("flood" in line.lower() for line in intact.persona_lines), (
        "picked a household with no flood cue to remove; the contrast would prove nothing")
    if expected == "no_persona":
        assert cut.persona_lines == [], "no_persona left household attributes in the prompt"
    else:
        assert cut.persona_lines, "no_flood emptied the persona; it should only drop the flood cue"
        assert len(cut.persona_lines) < len(intact.persona_lines)
        assert not any("flood" in line.lower() for line in cut.persona_lines), (
            f"no_flood left a flood cue in the prompt: {cut.persona_lines}")
    assert cut.fe_value == intact.fe_value == 1, (
        "the SEM's flood-experience node must survive the ablation unchanged")


def test_the_analysis_exclusion_removes_the_same_household_from_both_sources():
    """One household is excluded from the analysis (config.EXCLUDED_SURVEY_ROW). It has to leave
    BOTH frames, and it has to be the same one.

    Dropping it from the surveyed side alone would compare 936 real households against 937
    generated ones; dropping a different household from each would compare two samples that are no
    longer matched, which is worse than not excluding anything -- the whole design rests on the
    generated households being one-to-one with the surveyed ones.

    The generated side is keyed on (group, profile_id) because the elicitation numbering was
    deliberately left alone; the surveyed side is keyed on a file row. This test is what holds the
    two keys to the same household."""
    from floodllm import config
    from floodllm.datasets import build_survey_dataset, single_run_frame

    from pathlib import Path
    if not Path(config.SURVEY_CSV).exists() or not Path(ARMS["gemma_full37"]["checkpoint"]).exists():
        pytest.skip("private survey and frozen checkpoint absent")
    human = build_survey_dataset(grouping="mgnmg")
    gen = single_run_frame("gemma_full37", run_id=1)
    assert len(human) == len(gen), "the two sources no longer hold the same number of households"
    for grp in ("MG", "NMG"):
        assert int((human.group == grp).sum()) == int((gen.group == grp).sum()), (
            f"{grp} differs between the surveyed and generated frames")

    excluded_group, excluded_pid = config.EXCLUDED_LLM_HOUSEHOLD
    assert not ((gen.group == excluded_group) & (gen.profile_id == excluded_pid)).any(), (
        "the excluded household is still in the generated frame")
    # Position for position, the two frames must still describe the same households. Flood
    # experience comes from the survey row on both sides, so a mismatch means the drop shifted one
    # frame relative to the other.
    for grp in ("MG", "NMG"):
        h = human[human.group == grp].reset_index(drop=True)["FE"].tolist()
        g = gen[gen.group == grp].sort_values("profile_id").reset_index(drop=True)["FE"].tolist()
        assert h == g, f"{grp}: the two frames are no longer aligned household for household"
