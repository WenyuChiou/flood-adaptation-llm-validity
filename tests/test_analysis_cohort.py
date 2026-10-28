"""Regression checks use synthetic rows only; no elicitation or private inputs."""
import numpy as np
import pandas as pd
import pytest

from floodllm import config
from floodllm.datasets import load_llm_dataset


@pytest.fixture
def generated_csv(tmp_path):
    frame = pd.DataFrame({"group": ["MG", "NMG", "NMG", "NMG", "NMG"],
                          "profile_id": [394, 394, 395, 396, 397],
                          "Qx": [1.0, 100.0, 2.0, 3.0, 4.0],
                          "action_fi": [1.0, 100.0, 2.0, 3.0, 4.0],
                          "FE": [0, 0, 0, 1, 1]})
    path = tmp_path / "generated.csv"
    frame.to_csv(path, index=False)
    return path


def test_generated_csv_excludes_only_the_recorded_identity(generated_csv, tmp_path):
    frame = load_llm_dataset(generated_csv)
    assert list(zip(frame.group, frame.profile_id)) == [
        ("MG", 394), ("NMG", 395), ("NMG", 396), ("NMG", 397)]
    assert frame.INS.tolist() == [1.0, 2.0, 3.0, 4.0]
    second = tmp_path / "filtered.csv"
    frame.to_csv(second, index=False)
    pd.testing.assert_frame_equal(load_llm_dataset(second), frame)


def test_large_generated_frame_without_identity_fails_loudly(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ANALYSIS_N", 2)
    path = tmp_path / "missing_identity.csv"
    pd.DataFrame({"action_fi": [1, 2, 3]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="group and profile_id"):
        load_llm_dataset(path)


def test_invalid_profile_identity_fails_loudly(tmp_path):
    path = tmp_path / "invalid_identity.csv"
    pd.DataFrame({"group": ["NMG"], "profile_id": ["unknown"],
                  "action_fi": [3]}).to_csv(path, index=False)
    with pytest.raises(ValueError):
        load_llm_dataset(path)


def test_levels_statistics_use_the_filtered_frame(generated_csv, monkeypatch):
    from floodllm.analysis import stats_providers as stats
    items = {"SC": ["Qx"]}
    monkeypatch.setattr(stats, "CONS", ["SC"])
    monkeypatch.setattr(stats, "ARMS", {"fixture": {
        "singlerun_tag": "fixture", "singlerun_csv": generated_csv}})
    monkeypatch.setattr(stats, "build_survey_dataset",
                        lambda **kwargs: pd.DataFrame({"Qx": [2.0, 4.0]}))
    monkeypatch.setattr(stats, "_arm_item_set", lambda arm, given: given)
    monkeypatch.setattr(stats, "alpha_for_construct", lambda *a, **k: 1.0)
    monkeypatch.setattr(stats, "_boot_ratio", lambda *a, **k: (1.0, 1.0))
    result = stats.compute_levels_spread("fixture", ai_items=items, human_items=items)
    assert result.iloc[0].ai_n == 4
    assert np.isclose(result.iloc[0].ai_mean, 2.5)
    assert result.iloc[0].ai_values.tolist() == [1.0, 2.0, 3.0, 4.0]


@pytest.mark.parametrize("function, boundary", [
    ("measurement_human", "_cfa"), ("htmt_human", "_htmt_matrix_rows")])
def test_human_measurement_uses_the_analysis_cohort(function, boundary, monkeypatch):
    from paper import build_si_tables as tables
    monkeypatch.setattr(config, "EXCLUDED_SURVEY_ROW", 1)
    monkeypatch.setattr(tables, "load_survey",
                        lambda: pd.DataFrame({"Qx": [10, 20, 30]}))
    captured = []

    class CapturedBoundary(Exception):
        pass

    def capture(frame):
        captured.append(frame)
        raise CapturedBoundary

    monkeypatch.setattr(tables, boundary, capture)
    with pytest.raises(CapturedBoundary):
        getattr(tables, function)()
    assert captured[0].Qx.tolist() == [10, 30]


def test_24_item_ablation_builds_numeric_companions(generated_csv, tmp_path, monkeypatch):
    from floodllm.figures import ablation_levels as figure
    items = {"SC": ["Qx"]}
    monkeypatch.setattr(figure, "FAMILY", "24item")
    monkeypatch.setattr(config, "CONSTRUCT_ITEMS", items)
    monkeypatch.setattr(figure, "CONS", ["SC"])
    arms = ["fixture0", "fixture1", "fixture2"]
    monkeypatch.setattr(figure, "ARMS_ORDER", arms)
    monkeypatch.setattr(figure, "ARMS", {a: {"singlerun_csv": generated_csv} for a in arms})
    monkeypatch.setattr(figure, "_require_elicited", lambda: None)
    monkeypatch.setattr(figure, "build_survey_dataset",
                        lambda **kwargs: pd.DataFrame({"INS": [1.0, 2.0, 3.0, 4.0]}))
    monkeypatch.setattr(figure, "compute_levels_spread", lambda *a, **k: pd.DataFrame([{
        "construct": "SC", "human_values": np.array([1., 2., 3., 4.]),
        "ai_values": np.array([1., 2., 3., 4.])}]))
    monkeypatch.setattr(figure, "OUT", tmp_path / "output")
    monkeypatch.setattr(figure, "PAPER", tmp_path / "paper")
    figure.fig_ablation_levels()
    contrasts = pd.read_csv(tmp_path / "output" / "fig_ablation_fe_contrasts.csv")
    assert len(contrasts) == 6
    assert set(contrasts.never_flooded_n) == {2}
    assert set(contrasts.flooded_n) == {2}
    assert contrasts.flooded_mean.max() <= 5
