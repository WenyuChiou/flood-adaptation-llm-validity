"""Regression checks for the survey-results rebuild command."""

import runpy
import sys
import types
from pathlib import Path

import pytest


class _Mask:
    def __and__(self, other):
        return self


class _Column:
    def __gt__(self, other):
        return _Mask()

    def __lt__(self, other):
        return _Mask()


class _EmptyTable:
    gen_kept_runs = _Column()
    n_runs = _Column()

    def __getitem__(self, key):
        return self

    def __len__(self):
        return 0


class _Rows:
    def itertuples(self, index=False):
        return ()


class _Summary:
    def to_string(self, index=False):
        return "synthetic retention summary"


def _module(monkeypatch, name, **attributes):
    module = types.ModuleType(name)
    module.__dict__.update(attributes)
    monkeypatch.setitem(sys.modules, name, module)
    return module


def test_required_builder_failure_exits_nonzero_and_names_failures(monkeypatch, capsys):
    """A failed required artifact must make the command fail after reporting all builders."""
    calls = []

    def fail_figure(**kwargs):
        calls.append("figure_failure")
        raise RuntimeError("synthetic figure error")

    def pass_table(**kwargs):
        calls.append("table_success")

    def fail_cross_model(**kwargs):
        calls.append("cross_model_3way")
        raise ValueError("synthetic cross-model error")

    floodllm = _module(monkeypatch, "floodllm")
    floodllm.__path__ = []
    _module(monkeypatch, "floodllm.config")
    floodllm.config = sys.modules["floodllm.config"]
    _module(monkeypatch, "floodllm.determinism", require_deterministic_hashing=lambda: True)
    _module(
        monkeypatch,
        "floodllm.analysis.retention",
        retained_items=lambda arm: {"C": ["item"]},
        retention_summary=lambda table: _Summary(),
        retention_table=lambda arm: (_EmptyTable(), {}),
    )
    _module(
        monkeypatch,
        "floodllm.analysis.stats_providers",
        _complete_runs=lambda checkpoint, expected_rows: list(range(1, 11)),
        compute_structure_runs=lambda arm, model: _Rows(),
    )
    _module(monkeypatch, "floodllm.datasets", extract_single_run=lambda arm, run_id: None)
    _module(monkeypatch, "floodllm.paths", ARMS={"gemma_survey": {"checkpoint": "synthetic"}})
    cross_model = types.SimpleNamespace(main=fail_cross_model)
    _module(
        monkeypatch,
        "floodllm.figures",
        FIGURE_REGISTRY={"figure_failure": fail_figure},
        cross_model_3way=cross_model,
    )
    _module(monkeypatch, "floodllm.tables", TABLE_REGISTRY={"table_success": pass_table})

    script = Path(__file__).parents[1] / "scripts" / "rebuild_survey_results.py"
    monkeypatch.setattr(sys, "argv", [str(script)])

    with pytest.raises(SystemExit) as exc_info:
        runpy.run_path(script, run_name="__main__")

    captured = capsys.readouterr()
    assert exc_info.value.code == 1
    assert calls == ["figure_failure", "table_success", "cross_model_3way"]
    assert "figure_failure" in captured.err
    assert "cross_model_3way" in captured.err
    assert "Done from" not in captured.out
