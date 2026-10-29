"""Block until a full-instrument arm has N complete runs, or until it stops making progress.

Exists so the rebuild can be triggered the moment elicitation finishes rather than by checking back
by hand. Run it detached; it prints one line per poll transition and exits.

    python scripts/await_survey_runs.py                 # gemma_survey, 10 runs
    python scripts/await_survey_runs.py --arm X --runs 10 --interval 600 --stall-hours 2

Exit 0 = the arm is complete. Exit 2 = it stalled: the checkpoint stopped growing for --stall-hours,
which means the elicitation died and waiting longer will not help. The stall exit matters more than
the success exit -- a watcher that only reports success stays silent through a crash, and silence
is indistinguishable from still-running.
"""
import argparse
import json
import os
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from floodllm.analysis.stats_providers import _complete_runs          # noqa: E402
from floodllm.paths import ARMS, ROOT                                 # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--arm", default="gemma_survey")
ap.add_argument("--runs", type=int, default=10)
ap.add_argument("--n", type=int, default=937, help="households per complete run")
ap.add_argument("--interval", type=int, default=600, help="seconds between polls")
ap.add_argument("--stall-hours", type=float, default=2.0)
args = ap.parse_args()

# ARMS stores a REPO-RELATIVE checkpoint path and every reader resolves it against ROOT. Opening it
# relative to the cwd works only when the watcher happens to be launched from the repo root, and
# this script exists to be run detached -- from the wrong directory it would read nothing, look
# frozen, and report STALLED after two hours for what is really a path error.
CK = ROOT / ARMS[args.arm]["checkpoint"]
if not CK.exists():
    sys.exit(f"no checkpoint at {CK} -- nothing to wait for (is --arm {args.arm} right?)")


def state():
    """(complete run count, total records, checkpoint size).

    The complete-run count comes from _complete_runs, the same function the rebuild gates on.
    Reimplementing the rule here would let the two drift, and the failure is silent in the worst
    direction: the watcher fires, the rebuild then refuses, and the run finished hours ago."""
    try:
        size = CK.stat().st_size
        complete = len(_complete_runs(ARMS[args.arm]["checkpoint"], args.n))
    except OSError as exc:                   # readable at startup, unreadable now: say which
        print(f"cannot read {CK}: {exc}", flush=True)
        return -1, -1, -1
    per = Counter()
    with open(CK, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                per[json.loads(line).get("run_id")] += 1
            except json.JSONDecodeError:     # a half-written tail line is normal mid-append
                continue
    return complete, sum(per.values()), size


last_size, last_change = -1, time.time()
last_report = None
while True:
    complete, total, size = state()
    if (complete, total) != last_report:
        print(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {args.arm}: "
              f"{complete}/{args.runs} complete runs, {total} records", flush=True)
        last_report = (complete, total)
    if complete < 0:                      # unreadable mid-flight; retry rather than misreport
        time.sleep(args.interval)
        continue
    if complete >= args.runs:
        print(f"COMPLETE: {args.arm} reached {complete} complete runs.", flush=True)
        sys.exit(0)
    if size != last_size:
        last_size, last_change = size, time.time()
    elif time.time() - last_change > args.stall_hours * 3600:
        print(f"STALLED: {ck} has not grown for {args.stall_hours} h at {complete}/{args.runs} "
              f"complete runs ({total} records). The elicitation is not running; waiting longer "
              f"will not finish it.", flush=True)
        sys.exit(2)
    time.sleep(args.interval)
