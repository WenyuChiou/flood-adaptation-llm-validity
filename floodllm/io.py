import json
import os
from dataclasses import asdict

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
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
                resp = AgentResponse(**d)
            except (json.JSONDecodeError, TypeError):
                continue            # skip a half-written trailing line
            responses.append(resp)
            done.add((resp.group, resp.profile_id, resp.run_id))
    return responses, done


def _append_checkpoint(path, resp):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(resp), ensure_ascii=False) + "\n")
        f.flush()


