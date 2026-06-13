import os
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "data" / "elicited" / "fiwg12bD3" / "FROZEN.sha256"


def _run(*args):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    return subprocess.run(
        [sys.executable, "-m", "floodllm", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        check=False,
    )


def _frozen_data_present():
    if not FROZEN.exists():
        return False
    for line in FROZEN.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        _sha, rel = line.split(None, 1)
        if not (ROOT / rel.strip()).exists():
            return False
    return True


def _require_frozen_data():
    if not _frozen_data_present():
        pytest.skip("frozen data absent")


def test_module_help_lists_subcommands():
    proc = _run("--help")
    assert proc.returncode == 0, proc.stderr
    for name in (
        "elicit",
        "build-datasets",
        "analyze",
        "figures",
        "tables",
        "show-prompts",
        "verify-frozen",
        "reproduce-paper",
    ):
        assert name in proc.stdout


def test_figures_dry_run_resolves_singlerun_inputs():
    _require_frozen_data()
    proc = _run("figures", "--dry-run", "--arm", "nothink")
    assert proc.returncode == 0, proc.stderr
    # single-run throughout: structure/equity read the run-1 single-run CSV, not the
    # run-averaged one (averaging shrinks household SD -> would fake compression).
    assert "llm_sem_data_fiwg12bD3nt_itemwise.csv" in proc.stdout
    assert "llm_sem_data_fiwg12bD3_itemwise_nothink.csv" not in proc.stdout  # run-averaged CSV retired from analysis
    # survey input must resolve to the canonical data/ location (guards against
    # config.SURVEY_CSV regressing to the bare repo-root filename).
    assert "data/survey/processed_data_value_EY.csv" in proc.stdout


def test_verify_frozen_exits_zero_when_hashes_match():
    _require_frozen_data()
    proc = _run("verify-frozen")
    assert proc.returncode == 0, proc.stderr
    # basename, not full path: stays valid whether the frozen input lives under
    # outputs/ (legacy) or data/elicited/ (Phase 5 canonical location).
    assert "[OK]" in proc.stdout and "llm_checkpoint_fiwg12bD3_itemwise.jsonl" in proc.stdout


def test_elicit_refuses_frozen_arm_before_mock_smoke():
    proc = _run("elicit", "--arm", "nothink", "--mock", "--smoke")
    assert proc.returncode != 0
    assert "frozen arm" in proc.stderr


def test_import_floodllm_stays_light():
    proc = subprocess.run(
        [sys.executable, "-c", "import floodllm, sys; print('mpl' in sys.modules)"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "False"
