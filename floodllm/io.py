import json
import os
import hashlib
import subprocess
from dataclasses import asdict
from datetime import datetime, timezone
from importlib import metadata

from . import paths

# ── Checkpointing ────────────────────────────────────────────
# Each completed run is appended (one JSON object per line) to a JSONL
# checkpoint file as soon as it finishes. On restart we reload it and
# skip any (group, profile_id, run_id) already present, so an interrupt
# or crash never loses completed work.
#
# Resuming reproduces the SAME profiles only if --seed and --profiles
# are unchanged (profiles are a deterministic bootstrap of the seed).
def load_checkpoint(path):
    """Return (responses_list, done_set) from an existing JSONL checkpoint."""
    from .elicit import AgentResponse  # lazy: avoids the elicit<->io circular import
    responses, done = [], set()
    if not path or not os.path.exists(path):
        return responses, done
    skipped = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
                resp = AgentResponse(**d)
            except (json.JSONDecodeError, TypeError):
                skipped += 1        # a half-written trailing line, or an older record shape
                continue
            responses.append(resp)
            done.add((resp.group, resp.profile_id, resp.run_id))
    if skipped:
        # Counted and announced. One unreadable trailing line after a kill is ordinary; a run of
        # them means the file was written by a different record shape, and every such line is a
        # profile-run that will now be silently ELICITED AGAIN -- paid for twice and, worse,
        # appended a second time under the same key.
        print(f"  [warn] {skipped} unreadable checkpoint line(s) in {path} were skipped; those "
              f"profile-runs count as not done and will be re-elicited")
    return responses, done


def _append_checkpoint(path, resp):
    with open(path, "a", encoding="utf-8") as f:
        # Repair a torn tail before appending. A process killed mid-write leaves a partial line with
        # no newline; appending onto it fuses the fragment and the new record into one unparseable
        # line, so load_checkpoint drops BOTH -- the interrupted profile-run and a perfectly good
        # one that merely followed it. Costing a second record for a crash that only damaged one is
        # avoidable, and over a multi-day resumable run this is a real path, not a theoretical one.
        if f.tell():
            with open(path, "rb") as probe:
                probe.seek(-1, os.SEEK_END)
                if probe.read(1) != b"\n":
                    f.write("\n")
                    print(f"  [warn] checkpoint ended mid-line (an earlier run was killed while "
                          f"writing); closed it off so this record stays readable: {path}")
        f.write(json.dumps(asdict(resp), ensure_ascii=False) + "\n")
        f.flush()


def hash_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_frozen_manifest(manifest_path=None):
    manifest = paths.ROOT / (manifest_path or "data/elicited/fiwg12bD3/FROZEN.sha256")
    if not manifest.exists():
        raise FileNotFoundError(f"frozen manifest not found: {manifest}")
    records = []
    with open(manifest, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            expected, relpath = line.split(None, 1)
            records.append((expected, relpath.strip()))
    return records


def verify_frozen(manifest_path=None):
    """Return per-input hash verification records from FROZEN.sha256."""
    out = []
    for expected, relpath in read_frozen_manifest(manifest_path):
        path = paths.ROOT / relpath
        if not path.exists():
            out.append({
                "path": relpath,
                "expected": expected,
                "actual": None,
                "ok": False,
                "error": "missing",
            })
            continue
        actual = hash_file(path)
        out.append({
            "path": relpath,
            "expected": expected,
            "actual": actual,
            "ok": actual == expected,
            "error": None if actual == expected else "hash mismatch",
        })
    return out


def append_provenance(arms, log_path=None):
    """Append one reproducibility provenance line and return it."""
    try:
        git = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=paths.ROOT,
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
    except OSError:
        git = ""
    git = git or "unknown"

    def version(package):
        try:
            return metadata.version(package)
        except metadata.PackageNotFoundError:
            return "not-installed"

    line = (
        f"{datetime.now(timezone.utc).isoformat(timespec='seconds')}\t"
        f"git={git}\t"
        f"numpy={version('numpy')}\t"
        f"pandas={version('pandas')}\t"
        f"semopy={version('semopy')}\t"
        f"arms={','.join(arms)}"
    )
    out = paths.ROOT / (log_path or "outputs/PROVENANCE.log")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    return line
