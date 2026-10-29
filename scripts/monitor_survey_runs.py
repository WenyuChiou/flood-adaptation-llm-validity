"""Live token + runtime monitor for a full-instrument arm.

Reads the run_meta records the runner flushes as it goes, so it never touches the checkpoint the
elicitation is appending to. Works for the local (gemma) and the paid (sonnet) arm alike; on a paid
arm it also reports the cost accrued so far, which is the number you want BEFORE the run ends.

    python scripts/monitor_survey_runs.py gemma_survey
"""
import glob
import json
import os
import sys

# Runnable from anywhere: the repo root holds the floodllm package.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from floodllm.paths import ARMS, ROOT  # noqa: E402

arm = sys.argv[1] if len(sys.argv) > 1 else "gemma_survey"
cfg = ARMS[arm]
meta_dir = os.path.join(str(ROOT), os.path.dirname(cfg["checkpoint"]), "run_meta")

records = {}
for f in glob.glob(os.path.join(meta_dir, "*.json")):
    d = json.load(open(f, encoding="utf-8"))
    rid = d["identity"]["run_id"]
    # keep the newest record per run (the runner rewrites them as it flushes)
    if rid not in records or d["cost"]["ended_utc"] > records[rid]["cost"]["ended_utc"]:
        records[rid] = d

ck = os.path.join(str(ROOT), cfg["checkpoint"])
n_records = sum(1 for line in open(ck, encoding="utf-8") if line.strip()) if os.path.exists(ck) else 0

print(f"arm {arm}   checkpoint {n_records:,} records")
print(f"{'run':>3} {'done':>5} {'calls':>7} {'in tok':>11} {'out tok':>9} {'model':>8} {'wall':>8} {'cost':>9}")
print("-" * 70)
tot = dict(calls=0, tin=0, tout=0, model=0.0, wall=0.0, cost=0.0)
for rid in sorted(records):
    c, co = records[rid]["coverage"], records[rid]["cost"]
    tin, tout = co["input_tokens"] or 0, co["output_tokens"] or 0
    model, wall = co["model_total_s"] or 0.0, co["wall_clock_s"] or 0.0
    cost = co["est_cost_usd"] or 0.0
    if not c["calls_made"]:
        continue
    print(f"{rid:>3} {c['n_profiles_completed']:>5} {c['calls_made']:>7} {tin:>11,} {tout:>9,} "
          f"{model/3600:>7.2f}h {wall/3600:>7.2f}h {'$'+format(cost, ',.2f'):>9}")
    tot["calls"] += c["calls_made"]; tot["tin"] += tin; tot["tout"] += tout
    tot["model"] += model; tot["wall"] += wall; tot["cost"] += cost
print("-" * 70)
print(f"{'sum':>3} {'':>5} {tot['calls']:>7} {tot['tin']:>11,} {tot['tout']:>9,} "
      f"{tot['model']/3600:>7.2f}h {tot['wall']/3600:>7.2f}h {'$'+format(tot['cost'], ',.2f'):>9}")

target = 7090 * 10
if tot["calls"]:
    frac = tot["calls"] / target
    print(f"\n{frac:.1%} of {target:,} calls. Projected at this rate: "
          f"in {tot['tin']/frac/1e6:.1f} M, out {tot['tout']/frac/1e6:.2f} M, "
          f"wall {tot['wall']/frac/3600:.0f} h"
          + (f", cost ${tot['cost']/frac:,.0f}" if tot["cost"] else ""))
