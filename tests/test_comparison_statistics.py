import numpy as np

from paper.comparison_statistics import (
    distribution_overlap,
    hedges_g,
    human_sd_effect,
    sd_ratio,
    welch_mean_difference,
)
from paper import si_numbering as SN
from floodllm.analysis.multiplicity import holm_adjust, significance_label
from floodllm.figures.cross_model_3way import adjusted_pooled_mean_pvalues


def test_new_group_tables_are_appended_without_renumbering_s1_s20():
    assert SN.number("threshold_sensitivity") == "S20"
    assert SN.number("group_level_contrasts") == "S21"
    assert SN.number("human_mga") == "S22"


def test_welch_contrast_direction_and_interval():
    result = welch_mean_difference([3, 4, 5, 4], [1, 2, 3, 2])
    assert result["mean_difference"] == 2.0
    assert result["ci_low"] < 2.0 < result["ci_high"]
    assert result["welch_p"] < 0.05


def test_standardized_statistics_keep_first_minus_second_direction():
    human = np.array([1.0, 2.0, 3.0, 4.0])
    generated = human + 1.0
    assert human_sd_effect(generated, human) > 0
    assert hedges_g(generated, human) > 0
    assert np.isclose(sd_ratio(generated, human), 1.0)


def test_distribution_overlap_bounds_and_identity():
    values = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert np.isclose(distribution_overlap(values, values), 1.0)
    overlap = distribution_overlap([1.0, 1.1, 1.2], [4.8, 4.9, 5.0])
    assert 0.0 <= overlap <= 1.0
    assert np.isclose(overlap, 0.0)


def test_holm_adjustment_preserves_order_and_monotonic_family_control():
    raw = np.array([0.04, 0.001, np.nan, 0.02, 0.20])
    adjusted = holm_adjust(raw)
    assert np.allclose(adjusted[[0, 1, 3, 4]], [0.08, 0.004, 0.06, 0.20])
    assert np.isnan(adjusted[2])


def test_significance_labels_are_binary():
    assert significance_label(0.049) == "*"
    assert significance_label(0.05) == "n.s."
    assert significance_label(0.50, include_ns=False) is None


def test_pooled_mean_pvalues_keep_full_family_when_talk_hides_sonnet():
    panel_values = [
        ("SC", np.array([1.0, 2.0, 3.0, 4.0]),
         np.array([1.0, 2.0, 3.0, 4.5]), np.array([3.0, 4.0, 5.0, 5.0])),
        ("PA", np.array([1.0, 2.0, 3.0, 4.0]),
         np.array([2.0, 3.0, 4.0, 5.0]), np.array([1.0, 1.0, 2.0, 2.0])),
    ]
    adjusted = adjusted_pooled_mean_pvalues(panel_values)
    assert set(adjusted) == {
        ("SC", "gemma"), ("SC", "sonnet"),
        ("PA", "gemma"), ("PA", "sonnet"),
    }
    assert adjusted[("SC", "gemma")] >= 0.0
    assert adjusted[("SC", "gemma")] <= 1.0
