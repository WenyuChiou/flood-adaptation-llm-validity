"""The FI outcome reaches the SEM under either arm's column name.

The committed arms elicited the insurance intention inside the five-action willingness block and
wrote `action_insurance`; the survey-faithful arm asks the questionnaire's own insurance item and
writes `action_fi`. Both must land on the observed variable `INS`.

Only FI is a structural outcome. HE/BP/RL are collected for the distribution comparison and never
enter the SEM, so they are deliberately not mapped here.
"""

import pandas as pd
import pytest

from floodllm import config
from floodllm.constructs import INSURANCE
from floodllm.datasets import load_llm_dataset


def _frame(tmp_path, **cols):
    df = pd.DataFrame({"group": ["MG", "NMG"], "profile_id": [0, 1], **cols})
    p = tmp_path / "arm.csv"
    df.to_csv(p, index=False)
    return p


def test_committed_arm_column_still_maps(tmp_path):
    df = load_llm_dataset(_frame(tmp_path, action_insurance=[4.0, 2.0]))
    assert list(df[INSURANCE]) == [4.0, 2.0]


def test_survey_faithful_arm_column_maps(tmp_path):
    """The fix. Before it, INS was simply absent and fit_sem returned an empty frame."""
    df = load_llm_dataset(_frame(tmp_path, action_fi=[5.0, 1.0]))
    assert INSURANCE in df.columns, "action_fi never became INS"
    assert list(df[INSURANCE]) == [5.0, 1.0]


@pytest.mark.parametrize("source", ["action_fi", "action_insurance"])
def test_an_existing_INS_column_is_never_overwritten(tmp_path, source):
    df = load_llm_dataset(_frame(tmp_path, INS=[3.0, 3.0], **{source: [5.0, 1.0]}))
    assert list(df[INSURANCE]) == [3.0, 3.0]


def test_an_empty_preferred_column_does_not_win(tmp_path):
    """Presence is not validity. An all-NaN action_insurance must not beat a populated action_fi:
    taking the empty one would discard real data and then look, downstream, exactly like a
    non-identified fit rather than like a mapping mistake."""
    import numpy as np

    df = load_llm_dataset(_frame(tmp_path, action_insurance=[np.nan, np.nan],
                                 action_fi=[5.0, 1.0]))
    assert list(df[INSURANCE]) == [5.0, 1.0]


def test_all_candidate_columns_empty_leaves_INS_absent(tmp_path):
    """And when nothing usable exists, no outcome is invented."""
    import numpy as np

    df = load_llm_dataset(_frame(tmp_path, action_insurance=[np.nan, np.nan],
                                 action_fi=[np.nan, np.nan]))
    assert INSURANCE not in df.columns


def test_the_committed_name_wins_when_both_are_present(tmp_path):
    """Resolution order is fixed so a frame carrying both cannot silently change meaning."""
    df = load_llm_dataset(_frame(tmp_path, action_insurance=[4.0, 2.0], action_fi=[5.0, 1.0]))
    assert list(df[INSURANCE]) == [4.0, 2.0]


def test_neither_column_leaves_INS_absent(tmp_path):
    """No invented outcome: a frame with no insurance column must not acquire one."""
    df = load_llm_dataset(_frame(tmp_path, action_he=[4.0, 2.0]))
    assert INSURANCE not in df.columns


@pytest.mark.parametrize("col", ["action_he", "action_bp", "action_rl"])
def test_the_non_structural_adaptation_items_are_not_treated_as_the_outcome(tmp_path, col):
    """HE/BP/RL are tenure-routed and NaN for most households; mapping one onto INS would both
    invent a structural outcome and drop everyone the survey never asked."""
    assert col not in config.INSURANCE_LLM_COLS
    df = load_llm_dataset(_frame(tmp_path, **{col: [4.0, 2.0]}))
    assert INSURANCE not in df.columns
