"""Rebuild everything for a full-instrument arm, in the right order, once its runs are complete.

The chain has an order that is easy to get wrong by hand: the retained item set comes from the
per-run CFA, and the composites, the SEM and every figure are built FROM that set. Rebuilding a
figure before re-deriving the retained set silently reports the old measurement model.

It refuses to run on a partial arm. Purification is a whole-sample measurement model and the
retained set is a strict majority across COMPLETE runs, so running it early yields a set the
finished arm would not reproduce — and every downstream number would inherit that.

    python scripts/rebuild_survey_results.py                    # gemma_survey, needs all 10 runs
    python scripts/rebuild_survey_results.py --arm X --runs 10
    python scripts/rebuild_survey_results.py --force            # accept fewer complete runs (states how many)

``--arm`` selects the arm whose own CFA/SEM is rebuilt.  The final cross-model
figures always pair ``--gemma-arm`` with ``--sonnet-arm``; this prevents a
Sonnet rebuild from being drawn in a panel labelled Gemma.  Use the legacy
``sonnet46_nothink`` only when intentionally rebuilding the earlier 24-item
record.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from floodllm.determinism import require_deterministic_hashing
require_deterministic_hashing()   # BEFORE the heavy imports; re-execs once

import argparse
import contextlib
import io
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from floodllm import config                                          # noqa: E402
from floodllm.analysis.retention import retained_items, retention_summary, retention_table  # noqa: E402
from floodllm.analysis.stats_providers import _complete_runs, compute_structure_runs  # noqa: E402
from floodllm.datasets import extract_single_run                     # noqa: E402
from floodllm.paths import ARMS                                      # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--arm", default="gemma_survey")
ap.add_argument("--runs", type=int, default=10, help="how many complete runs are required")
ap.add_argument("--gemma-arm", default="gemma_survey",
                help="Gemma arm for the final controlled cross-model figures")
ap.add_argument("--sonnet-arm", default="sonnet_survey",
                help="arm for the second panel of the manuscript's cross-model figures")
ap.add_argument("--force", action="store_true", help="proceed with fewer complete runs")
args = ap.parse_args()

cfg = ARMS[args.arm]
complete = _complete_runs(cfg["checkpoint"], 937)
print(f"arm {args.arm}: {len(complete)} complete run(s) of {args.runs} -> {complete}")
if len(complete) < args.runs and not args.force:
    print(f"\nREFUSING. The retained set is a strict majority across complete runs, so deriving it "
          f"from {len(complete)} would give a set the finished arm does not reproduce, and every "
          f"figure and table below would inherit it. Re-run when all {args.runs} are complete, or "
          f"pass --force to accept {len(complete)}.")
    sys.exit(1)
if len(complete) < args.runs:
    print(f"  [warn] --force: building from {len(complete)} runs, not {args.runs}. Anything "
          f"produced here is provisional and must not be reported as the final retained set.")

quiet = lambda: contextlib.redirect_stdout(io.StringIO())            # noqa: E731

print("\n[1/4] run-1 frame (the design-locked distributional input)")
with quiet():
    extract_single_run(args.arm, run_id=1)

print("[2/4] per-source CFA: purify each complete run, take the strict-majority retained set")
with quiet():
    table, per_run = retention_table(args.arm)
    keep = retained_items(args.arm)
print(retention_summary(table).to_string(index=False))
print(f"\n  retained: {sum(len(v) for v in keep.values())}/37  "
      + " ".join(f"{c}{len(v)}" for c, v in keep.items()))
unstable = table[(table.gen_kept_runs > 0) & (table.gen_kept_runs < table.n_runs)]
if len(unstable):
    print("  items NOT retained in every run (the ones that were near the 0.40 bar):")
    for r in unstable.itertuples(index=False):
        # r is a namedtuple from itertuples, so the field is r.item -- string subscripting raises
        # TypeError. This branch only runs when some item sits near the 0.40 bar, so it stayed
        # unexercised until the arm actually produced an unstable item.
        print(f"    {r.construct}/{r.item}: kept {int(r.gen_kept_runs)}/{int(r.n_runs)} runs, "
              f"median lambda={r.gen_loading_median:.3f}")
nonident = sorted({c for r in per_run.values() for c in r.non_identifiable})
if nonident:
    print(f"  NON-IDENTIFIABLE for the model in at least one run: {nonident}")

print("\n[3/4] structural betas, median across runs")
with quiet():
    betas = compute_structure_runs(args.arm, "fe")
print(f"{'path':12} {'human':>8} {'LLM':>8}  {'[min, max]':>18}")
for r in betas.itertuples(index=False):
    print(f"{r.path:12} {r.human_beta:>+8.3f} {r.ai_beta:>+8.3f}  "
          f"[{r.ai_beta_min:>+.3f}, {r.ai_beta_max:>+.3f}]")

print("\n[4/4] figures and tables")
from floodllm.figures import FIGURE_REGISTRY                          # noqa: E402
from floodllm.tables import TABLE_REGISTRY                            # noqa: E402
failed_builds = []
for name, fn in sorted(FIGURE_REGISTRY.items()) + sorted(TABLE_REGISTRY.items()):
    try:
        with quiet():
            fn(arm=args.arm, model="fe")
        print(f"  {name:18} OK")
    except Exception as exc:                                          # noqa: BLE001
        failed_builds.append(name)
        detail = (str(exc).splitlines() or ["<no message>"])[0][:90]
        print(f"  {name:18} FAILED  {type(exc).__name__}: {detail}")

print("\n  manuscript Fig 7/8/9/10 (cross-model; writes paper/main/figures)")
try:
    from floodllm.figures import cross_model_3way as X                # noqa: E402
    with quiet():
        X.main(gemma=args.gemma_arm, sonnet=args.sonnet_arm)
    print("  cross_model_3way   OK")
except Exception as exc:                                              # noqa: BLE001
    failed_builds.append("cross_model_3way")
    detail = (str(exc).splitlines() or ["<no message>"])[0][:90]
    print(f"  cross_model_3way   FAILED  {type(exc).__name__}: {detail}")

if failed_builds:
    print(f"\nFAILED required build(s): {', '.join(failed_builds)}", file=sys.stderr)
    sys.exit(1)

print(f"\nDone from {len(complete)} complete run(s).")
