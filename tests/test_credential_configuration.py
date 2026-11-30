"""Credential configuration has no implicit personal filesystem dependency."""
from pathlib import Path
import runpy

CONFIG = Path(__file__).resolve().parents[1] / "floodllm" / "config.py"


def test_no_implicit_key_file(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_KEY_FILE", raising=False)
    assert runpy.run_path(str(CONFIG))["ANTHROPIC_KEY_FILE"] is None


def test_explicit_key_file_is_preserved(monkeypatch, tmp_path):
    requested = str(tmp_path / "local-key.txt")
    monkeypatch.setenv("ANTHROPIC_KEY_FILE", requested)
    assert runpy.run_path(str(CONFIG))["ANTHROPIC_KEY_FILE"] == requested
