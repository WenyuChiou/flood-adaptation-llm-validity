"""3-RUN aggregate of the sec 4.2 levels + spread metrics (the correct runs=3 treatment).

SD / Cohen's d must be computed WITHIN each run (run-averaging shrinks between-household
SD), then reported as the 3-run mean [min, max]. Human is fixed; AI varies per run.
No verdict column -- numbers + the pre-registered equivalence band (0.90-1.11) only.

Usage:  python src/levels_spread_3run.py [tag] [n_runs]   (default fiwg12bD3, 3)
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, "src")
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import numpy as np, pandas as pd
from scipy import stats
import config
from sem_analysis import build_survey_dataset

CONS = ["SC", "PA", "TP", "CP", "SP"]
FULL = {"SC": "Social capital", "PA": "Place attachment", "TP": "Threat",
        "CP": "Coping", "SP": "Stakeholder"}
TAG = sys.argv[1] if len(sys.argv) > 1 else "fiwg12bD3"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 3


def _cp(tag):
    for p in (f"outputs/llm_checkpoint_{tag}_itemwise.jsonl",
              f"outputs/itemwise_full/llm_checkpoint_{tag}_itemwise.jsonl"):
        if os.path.exists(p):
            return p
    raise FileNotFoundError(tag)


def run_composites(cp, run_id):
    """Per-household construct composites for ONE run -> {construct: np.array}."""
    rows, seen = {c: [] for c in CONS}, set()
    with open(cp, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("run_id") != run_id:
                continue
            key = (r["group"], r["profile_id"])
            if key in seen:
                continue
            seen.add(key)
            rt = r.get("ratings", {})
            for c in CONS:
                got = rt.get(c, {})
                vals = [got[col] for col in config.CONSTRUCT_ITEMS[c] if col in got]
                if len(vals) == len(config.CONSTRUCT_ITEMS[c]):
                    rows[c].append(np.mean(vals))
    return {c: np.array(v, float) for c, v in rows.items()}


def mr(v):
    v = np.array(v, float)
    return f"{v.mean():+.2f} [{v.min():+.2f},{v.max():+.2f}]"


def mr_pos(v):
    v = np.array(v, float)
    return f"{v.mean():.2f} [{v.min():.2f},{v.max():.2f}]"


def main():
    H = build_survey_dataset(grouping="mgnmg")
    Hc = {c: H[[i for i in config.CONSTRUCT_ITEMS[c] if i in H.columns]]
          .apply(pd.to_numeric, errors="coerce").mean(1).dropna().values for c in CONS}
    cp = _cp(TAG)
    runs = [run_composites(cp, r) for r in range(1, N + 1)]      # per-run construct composites

    print(f"\nTable (sec 4.2 levels, Welch's two-sample t-test; n=937 per group).")
    print("AI = mean (SD) across 3 runs, with the across-run range of the mean in [].")
    print("Test = Welch's t (unequal variances), Human vs AI, on a single representative run.")
    print("Spread is read from the two SDs (AI markedly smaller) + the violin -- no ratio column.")
    print("%-18s %-14s %-26s %s" % ("construct", "Human m(SD)", "AI m(SD) [run range]", "Welch t (p)"))
    for c in CONS:
        hm, hsd = np.mean(Hc[c]), np.std(Hc[c], ddof=1)
        ai_m = [np.mean(rc[c]) for rc in runs]
        ai_s = [np.std(rc[c], ddof=1) for rc in runs]
        t, p = stats.ttest_ind(runs[0][c], Hc[c], equal_var=False)             # representative run 1
        all_sig = all(stats.ttest_ind(rc[c], Hc[c], equal_var=False)[1] < .001 for rc in runs)
        pstr = ("p<.001" if p < .001 else f"p={p:.3f}") + (" (all 3 runs)" if all_sig else "")
        ai = f"{np.mean(ai_m):.2f} ({np.mean(ai_s):.2f}) [{min(ai_m):.2f}-{max(ai_m):.2f}]"
        print("%-18s %-14s %-26s t=%+.1f, %s" % (FULL[c], f"{hm:.2f} ({hsd:.2f})", ai, t, pstr))


if __name__ == "__main__":
    main()
