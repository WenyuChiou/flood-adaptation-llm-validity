#!/usr/bin/env python3
"""Check the Git index (or one committed tree), without printing file contents."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess

ROOT_FILES = {
    ".gitignore", "README.md", "requirements.txt", "requirements-reviewer.txt", "config.py", "conftest.py",
    "llm_backends.py", "run_elicitation.py", "CITATION.cff", "CITATION.bib",
}
EXACT_FILES = {
    "analysis/fidelity_scan.py",
    "docs/REVIEWER_REPRODUCTION.md",
    "data/README.md",
    "data/elicited/fiwg12bD3/FROZEN.sha256",
    "data/elicited/fiwg12bD3/PROVENANCE.md",
    "tests/repro_expected.json",
    ".github/workflows/public-files.yml",
    "docs/assets/experiment-workflow.png",
}
# Only the visually reviewed public overview may cross the binary boundary.
PUBLIC_BINARY_SHA256 = {
    "docs/assets/experiment-workflow.png":
        "a442f879343eef595ff5e962b6f270150661605f084a81ec1b82fd0acc6e19d4",
}
SOURCE_DIRS = {"floodllm", "src", "scripts", "tests"}
SOURCE_SUFFIXES = {".py", ".sh", ".ps1"}
LOCAL_ONLY_FILES = {
    "scripts/probe_sampling_support.py",
    "scripts/probe_sonnet46_sampling.py",
    "scripts/probe_sonnet5_controls.py",
    "scripts/probe_sonnet_survey.py",
    "scripts/probe_sonnet_variance.py",
    "floodllm/figures/assemble_provisional_group_sem.py",
    "floodllm/figures/package_provisional_figures.py",
    "floodllm/figures/sync_binary_sem_deck.py",
    "floodllm/figures/binary_static_significance.py",
    "floodllm/figures/build_final_sets.py",
    "paper/apply_professor_comment_replies.py",
    "paper/audit_v2_2.py",
    "paper/build_professor_comment_response.py",
    "paper/build_v2_2_manuscript.py",
    "paper/update_v2_2_figures.py",
}

MAX_BYTES = 1024 * 1024
# The original high-resolution figure is 1.7 MB; its exact hash remains required.
PUBLIC_BINARY_MAX_BYTES = 2 * 1024 * 1024
SECRET_PATTERNS = (
    ("anthropic-key", re.compile(rb"sk-ant-[A-Za-z0-9_-]{20,}")),
    ("openai-key", re.compile(rb"sk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{32,}")),
    ("github-token", re.compile(rb"(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{30,})")),
    ("aws-access-key", re.compile(rb"(?:AKIA|ASIA)[A-Z0-9]{16}")),
    ("private-key", re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----")),
    ("credential-url", re.compile(rb"https?://[^/\s:@]+:[^/\s@]+@")),
)


def allowed_path(name: str) -> bool:
    if name in LOCAL_ONLY_FILES:
        return False
    parts = PurePosixPath(name).parts
    if parts[:2] == ("src", "_archive"):
        return False
    if not parts or ".." in parts or name.startswith("/"):
        return False
    if name in ROOT_FILES or name in EXACT_FILES:
        return True
    if PurePosixPath(name).suffix not in SOURCE_SUFFIXES:
        return False
    if any(p.startswith(".") or p in {"__pycache__", "recovery", "node_modules"}
           for p in parts):
        return False
    return parts[0] in SOURCE_DIRS or (parts[0] == "paper" and len(parts) == 2)


def git_bytes(git: str, repo: Path, *args: str) -> bytes:
    return subprocess.run(
        [git, "-C", str(repo), *args], check=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    ).stdout


def scan(repo: Path, git: str = "git", ref: str | None = None) -> dict:
    if ref is not None and ref.startswith("-"):
        raise ValueError("A revision cannot start with '-'.")
    if ref is None:
        raw = git_bytes(git, repo, "ls-files", "--stage", "-z")
    else:
        raw = git_bytes(git, repo, "ls-tree", "-r", "-z", "--full-tree", ref)
    findings = []
    count = 0
    for record in raw.split(b"\0"):
        if not record:
            continue
        meta, raw_name = record.split(b"\t", 1)
        fields = meta.decode("ascii").split()
        mode, oid = (fields[0], fields[1]) if ref is None else (fields[0], fields[2])
        name = raw_name.decode("utf-8", "surrogateescape")
        count += 1
        if ref is None and fields[2] != "0":
            findings.append({"path": name, "reason": "unmerged-index-entry"})
            continue
        if mode not in {"100644", "100755"}:
            findings.append({"path": name, "reason": "nonregular-file-or-submodule"})
            continue
        if not allowed_path(name):
            findings.append({"path": name, "reason": "outside-code-publication-boundary"})
            continue
        size = int(git_bytes(git, repo, "cat-file", "-s", oid))
        size_limit = PUBLIC_BINARY_MAX_BYTES if name in PUBLIC_BINARY_SHA256 else MAX_BYTES
        if size > size_limit:
            findings.append({"path": name, "reason": "oversize-source-file"})
            continue
        content = git_bytes(git, repo, "cat-file", "blob", oid)
        if name in PUBLIC_BINARY_SHA256:
            if hashlib.sha256(content).hexdigest() != PUBLIC_BINARY_SHA256[name]:
                findings.append({"path": name, "reason": "unapproved-binary-content"})
            continue
        if b"\0" in content:
            findings.append({"path": name, "reason": "binary-content"})
            continue
        for reason, pattern in SECRET_PATTERNS:
            match = pattern.search(content)
            if match:
                findings.append({
                    "path": name, "reason": reason,
                    "line": content[:match.start()].count(b"\n") + 1,
                })
    return {
        "status": "FAIL" if findings else "PASS",
        "scope": ref if ref is not None else "git-index",
        "files_checked": count, "findings": findings,
        "limits": "Path and known credential-pattern checks; not a history or general PII audit.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--git", default=os.environ.get("GIT_EXECUTABLE", "git"))
    parser.add_argument("--ref", help="Check a committed revision instead of the index.")
    args = parser.parse_args()
    try:
        result = scan(args.repo, args.git, args.ref)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        # Never echo captured Git output, which may contain confidential material.
        print(json.dumps({"status": "ERROR", "error_type": type(exc).__name__}))
        return 2
    print(json.dumps(result, ensure_ascii=True, indent=2))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
