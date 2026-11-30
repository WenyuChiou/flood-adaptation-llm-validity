"""Regression coverage for the build-datasets CLI path."""

import sys
import types
from types import SimpleNamespace

from floodllm import cli


def test_build_dataset_uses_legacy_item_defaults_and_orders_exports(monkeypatch, tmp_path):
    events = []
    responses = [SimpleNamespace(run_id=1), SimpleNamespace(run_id=3)]
    aggregated = [{"synthetic": "profile"}]
    default_items = object()

    class SyntheticFrame:
        def __len__(self):
            return 1

        def to_csv(self, path, index):
            events.append(("runavg_export", path, index))

    def load_checkpoint(path):
        events.append(("load", path))
        return responses, set()

    def aggregate(rows, n_runs, items_by_con=default_items):
        events.append(("aggregate", rows, n_runs, items_by_con))
        return aggregated

    def prepare(rows, items_by_con=default_items):
        events.append(("prepare", rows, items_by_con))
        return SyntheticFrame()

    def extract(arm, run_id):
        events.append(("single_run_export", arm, run_id))

    datasets = types.ModuleType("floodllm.datasets")
    datasets.aggregate_responses = aggregate
    datasets.prepare_sem_dataset = prepare
    datasets.extract_single_run = extract
    io_module = types.ModuleType("floodllm.io")
    io_module.load_checkpoint = load_checkpoint
    monkeypatch.setitem(sys.modules, "floodllm.datasets", datasets)
    monkeypatch.setitem(sys.modules, "floodllm.io", io_module)
    monkeypatch.setattr(cli.paths, "ROOT", tmp_path)
    monkeypatch.setitem(
        cli.paths.ARMS,
        "synthetic",
        {"checkpoint": "input/checkpoint.jsonl", "runavg_csv": "output/runavg.csv"},
    )

    cli._build_dataset("synthetic", run_id=2)

    assert events[1] == ("aggregate", responses, 3, default_items)
    assert events[2] == ("prepare", aggregated, default_items)
    assert [event[0] for event in events] == [
        "load",
        "aggregate",
        "prepare",
        "single_run_export",
        "runavg_export",
    ]
    assert events[3] == ("single_run_export", "synthetic", 2)
    assert events[4] == ("runavg_export", tmp_path / "output/runavg.csv", False)
