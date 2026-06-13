"""Cross-run stability of the structural fidelity verdicts (robustness for the single-run
main analysis; run-averaging is NOT used).

For each sufficiently-complete run in a checkpoint, fit the SEM and classify each path
(reversed / manufactured / lost / reproduced / null / non-est) against the fixed human
baseline, then report whether the verdict is identical across runs (K/N).

Self-contained: temporarily points the arm's checkpoint at the target and backs up /
restores the canonical single-run CSV, so nothing on disk or in ARMS is left changed.

Usage:
    python src/run_stability_check.py                       # x10 checkpoint, all runs with >=1 record
    python src/run_stability_check.py --min-n 937           # only fully-complete runs
    python src/run_stability_check.py --model fe
"""
import argparse
import json
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from floodllm.analysis.stats_providers import (  # noqa: E402
    STRUCTURE_LAB, STRUCTURE_MODELS, fit_structure_betas)
from floodllm.datasets import build_survey_dataset, extract_single_run, load_llm_dataset  # noqa: E402
from floodllm.paths import ARMS, ROOT  # noqa: E402


def _verdict(h, hp, a, ap):
    if a != a:  # NaN -> guarded non-identified beta
        return "non-est"
    hs, asig = hp < .05, ap < .05
    if hs and asig:
        return "reversed" if h * a < 0 else "reproduced"
    if (not hs) and asig:
        return "manufactured"
    if hs and (not asig):
        return "lost"
    return "null"


def run_stability(checkpoint, model="figure3", arm="nothink", min_n=1):
    cfg = ARMS[arm]
    orig = cfg["checkpoint"]
    csv = ROOT / cfg["singlerun_csv"]
    bak = str(csv) + ".stabilitybak"

    counts = Counter()
    for line in open(ROOT / checkpoint, encoding="utf-8"):
        line = line.strip()
        if line:
            try:
                counts[json.loads(line).get("run_id")] += 1
            except json.JSONDecodeError:
                pass
    runs = sorted(r for r, n in counts.items() if r is not None and n >= min_n)

    shutil.copy(csv, bak)
    pr, ns = {}, {}
    try:
        cfg["checkpoint"] = checkpoint
        hb, hp, _ = fit_structure_betas(build_survey_dataset(grouping="mgnmg"), model)
        for r in runs:
            extract_single_run(arm, run_id=r)
            df = load_llm_dataset(csv)
            ns[r] = len(df)
            ab, ap, _ = fit_structure_betas(df, model)
            pr[r] = (ab, ap)
    finally:
        cfg["checkpoint"] = orig
        shutil.copy(bak, csv)
        Path(bak).unlink()

    print(f"runs={runs}  n={ {r: ns[r] for r in runs} }  model={model}")
    for iv, dv in STRUCTURE_MODELS[model]["paths"]:
        vs = [_verdict(hb[(iv, dv)], hp[(iv, dv)], pr[r][0][(iv, dv)], pr[r][1][(iv, dv)]) for r in runs]
        dom, k = Counter(vs).most_common(1)[0]
        flag = "" if k == len(runs) else "  <-- not unanimous"
        print(f"  {iv}->{STRUCTURE_LAB.get(dv, dv):3s}  {dom:12s} {k}/{len(runs)}{flag}")
    return pr, ns


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint",
                    default="outputs/llm_checkpoint_fiwg12bD3x10_itemwise_nothink.jsonl")
    ap.add_argument("--model", default="figure3")
    ap.add_argument("--min-n", type=int, default=1)
    args = ap.parse_args()
    run_stability(args.checkpoint, args.model, min_n=args.min_n)
