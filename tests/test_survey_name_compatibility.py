"""Renamed public arms must keep the same saved records and multi-run analysis."""
import ast
import json
from pathlib import Path

import pytest

from floodllm.paths import ARMS, HISTORICAL_ARM_NAMES, recorded_arm_matches


@pytest.mark.parametrize("arm", sorted(HISTORICAL_ARM_NAMES))
def test_recorded_identities_accept_saved_and_current_names_only(arm):
    for name in (arm, *HISTORICAL_ARM_NAMES[arm]):
        assert recorded_arm_matches(name, arm)
        assert recorded_arm_matches(name + "_itemwise_nothink_fullscale", arm)
        assert not recorded_arm_matches(name + "other", arm)
    assert not recorded_arm_matches("unrelated_experiment", arm)


@pytest.mark.parametrize("arm", ["gemma_survey", "sonnet_survey"])
@pytest.mark.parametrize("function", ["compute_levels_spread_runs", "compute_structure_runs", "compute_equity_runs"])
def test_renamed_arms_do_not_fall_back_to_single_run(arm, function, monkeypatch):
    from floodllm.analysis import stats_providers as stats

    class MultiRunSelected(Exception):
        pass

    def single_run(*args, **kwargs):
        pytest.fail("Renamed arm incorrectly selected the single-run fallback")

    def human_input(*args, **kwargs):
        raise MultiRunSelected

    for name in ["compute_levels_spread", "compute_structure", "compute_equity"]:
        monkeypatch.setattr(stats, name, single_run)
    monkeypatch.setattr(stats, "build_survey_dataset", human_input)
    monkeypatch.setattr(stats, "_arm_item_set", lambda *args: {})
    assert stats.RUNS_CHECKPOINT[arm] == ARMS[arm]["checkpoint"]
    with pytest.raises(MultiRunSelected):
        getattr(stats, function)(arm)


def test_saved_column_tags_and_output_routes_are_still_resolved():
    from floodllm.analysis.stats_providers import LEVEL_NAME_MAP, EQUITY_NAME_MAP
    from floodllm.registry import by_arm

    for arm in ["gemma_survey", "sonnet_survey"]:
        config = ARMS[arm]
        assert config["singlerun_tag"] in LEVEL_NAME_MAP
        assert config["singlerun_tag"] in EQUITY_NAME_MAP
        assert by_arm(arm).usage_json == config["usage_json"]
        assert by_arm(arm).out_root == str(Path(config["checkpoint"]).parent).replace("\\", "/")
    for names in HISTORICAL_ARM_NAMES.values():
        assert not any(name in ARMS for name in names)


def test_workload_reads_historical_and_current_metadata_without_wrong_prefix(tmp_path):
    # Isolate this reader: importing the full paper builder also initializes document builders.
    source = Path(__file__).resolve().parents[1] / "paper/build_si_tables.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    reader = next(node for node in tree.body
                  if isinstance(node, ast.FunctionDef) and node.name == "_recorded_workload")
    namespace = {"ROOT": tmp_path, "GEMMA": "gemma_survey",
                 "ARMS": {"gemma_survey": {"run_meta_dir": "metadata"}}}
    exec(compile(ast.Module(body=[reader], type_ignores=[]), str(source), "exec"), namespace)
    folder = tmp_path / "metadata"
    folder.mkdir()
    historical = HISTORICAL_ARM_NAMES["gemma_survey"][0]
    for run, name, calls in [(1, historical + "_itemwise_nothink_fullscale", 10),
                             (2, "gemma_survey_itemwise_nothink_fullscale", 20),
                             (3, historical + "other", 1000)]:
        record = {"identity": {"arm": name, "run_id": run},
                  "coverage": {"calls_made": calls},
                  "cost": {"wall_clock_s": calls * 36, "input_tokens": calls * 2,
                           "output_tokens": calls}}
        (folder / f"run_{run}.json").write_text(json.dumps(record), encoding="utf-8")
    assert namespace["_recorded_workload"]("gemma_survey") == (2, 30, 0.3, 60, 30)
    assert namespace["_recorded_workload"]("sonnet_survey") is None


@pytest.fixture
def offline_legacy_runner(monkeypatch, tmp_path):
    import sys
    from types import SimpleNamespace

    import pandas as pd
    import run_elicitation as runner

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(runner.paths, "ROOT", tmp_path)
    monkeypatch.setattr(runner.config, "OUTPUT_DIR", str(tmp_path / "outputs"))
    monkeypatch.setattr(runner, "load_survey", lambda: pd.DataFrame({"_group": ["MG"]}))
    backend = SimpleNamespace(usage_summary=lambda: {
        "input_tokens": 0, "output_tokens": 0, "calls": 0, "model_total_s": 0})
    monkeypatch.setattr(runner, "get_backend", lambda *args, **kwargs: backend)
    monkeypatch.setattr(runner, "MeteredBackend", lambda backend: backend)
    monkeypatch.setattr(runner, "RunMetadata", lambda **kwargs: SimpleNamespace(
        dirty=False, write=lambda: None))
    monkeypatch.setattr(runner, "aggregate_responses", lambda *args, **kwargs: [object()])
    monkeypatch.setattr(runner, "prepare_sem_dataset", lambda *args, **kwargs:
                        pd.DataFrame({"synthetic_score": [3]}))
    monkeypatch.setattr(runner, "_print_usage", lambda *args: None)
    for module in (runner, runner._prompts):
        for name in ("INCLUDE_REASONS", "REASON_SAMPLE", "_reason_rng"):
            monkeypatch.setattr(module, name, getattr(module, name))
    checkpoints = []

    def run_experiment(*args, checkpoint_path, **kwargs):
        path = Path(checkpoint_path)
        checkpoints.append((path, path.read_text() if path.exists() else None))
        return []

    monkeypatch.setattr(runner, "run_experiment", run_experiment)

    def invoke(tag, full_instrument=True):
        argv = ["run_elicitation.py", "--full", "--model", "offline-test-model",
                "--runs", "1", "--tag", tag,
                "--prompt-variant", "itemwise_nothink_fullscale"]
        if full_instrument:
            argv.append("--full-instrument")
        monkeypatch.setattr(sys, "argv", argv)
        runner.main()

    return runner, invoke, checkpoints


@pytest.mark.parametrize("arm", sorted(HISTORICAL_ARM_NAMES) + ["think", "nothink"])
def test_legacy_runner_resumes_and_writes_registered_paths(arm, offline_legacy_runner):
    runner, invoke, checkpoints = offline_legacy_runner
    cfg = ARMS[arm]
    checkpoint = runner.paths.ROOT / cfg["checkpoint"]
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    checkpoint.write_text("existing synthetic checkpoint")
    invoke(arm)
    assert checkpoints == [(checkpoint, "existing synthetic checkpoint")]
    usage = (runner.paths.ROOT / cfg["usage_json"] if cfg.get("usage_json") else
             checkpoint.parent / f"usage_{arm}_itemwise_nothink_fullscale.json")
    assert json.loads(usage.read_text())["calls"] == 0
    csv = runner.paths.ROOT / cfg["runavg_csv"]
    assert csv.read_text().splitlines() == ["synthetic_score", "3"]


@pytest.mark.parametrize("full_instrument", [True, False])
def test_legacy_runner_preserves_custom_tag_routes(full_instrument, offline_legacy_runner):
    runner, invoke, checkpoints = offline_legacy_runner
    invoke("custom_experiment", full_instrument=full_instrument)
    root = Path(runner.config.OUTPUT_DIR)
    folder = root / runner.paths.HISTORICAL_SURVEY_OUTPUT_DIR if full_instrument else root
    tag = "custom_experiment_itemwise_nothink_fullscale"
    assert checkpoints == [(folder / f"llm_checkpoint_{tag}.jsonl", None)]
    assert (folder / f"usage_{tag}.json").is_file()
    csv_folder = folder if full_instrument else root / "ai_sem_data"
    assert (csv_folder / f"llm_sem_data_{tag}.csv").is_file()
