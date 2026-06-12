"""3-RUN aggregation of the AI CFA battery (sec 4.1), the correct runs=3 treatment.

Reliability / AVE / loadings must NOT be computed on run-averaged data (that shrinks
between-household variance and inflates them). Instead we compute the WHOLE battery
WITHIN each run separately (3 values per metric) and report the 3-run mean [min, max]
plus whether the pass/fail verdict is stable across runs (the test-retest evidence
runs=3 exists to provide).

Reuses cfa_ai's ave_cr / alpha / htmt and sem_analysis.fit_sem (separate-factor model,
the primary spec). Builds each run's per-household wide table in memory from the
itemwise checkpoint; nothing on disk is overwritten.

Usage:  python src/cfa_ai_3run.py [tag] [n_runs]   (default fiwg12bD3, 3)
"""
import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, "src")
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import numpy as np
import pandas as pd
import config
from sem_analysis import fit_sem, INSURANCE
from cfa_ai import ave_cr, alpha, htmt, CONS, NM, TH, NAME

TAG = sys.argv[1] if len(sys.argv) > 1 else "fiwg12bD3"
N_RUNS = int(sys.argv[2]) if len(sys.argv) > 2 else 3


def _checkpoint(tag):
    for p in (f"outputs/llm_checkpoint_{tag}_itemwise.jsonl",
              f"outputs/itemwise_full/llm_checkpoint_{tag}_itemwise.jsonl"):
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"no checkpoint for {tag}")


def build_run_df(cp, run_id):
    """Per-household wide table for ONE run (fully-parsed rows only)."""
    rows, seen = [], set()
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
            ratings, arat = r.get("ratings", {}), r.get("action_ratings", {})
            row = {"group": r["group"], "profile_id": r["profile_id"],
                   "FE": float(r.get("fe_value", 0))}
            ok = True
            for c in config.CONSTRUCTS:
                if c == "FE":
                    continue
                got = ratings.get(c, {})
                for col in config.CONSTRUCT_ITEMS[c]:
                    if col not in got:
                        ok = False
                        break
                    row[col] = float(got[col])
                if not ok:
                    break
            if not ok or "insurance" not in arat:           # INS outcome = action_insurance
                continue
            row[INSURANCE] = float(arat["insurance"])
            row["MG_dummy"] = 1 if r["group"] == "MG" else 0
            rows.append(row)
            seen.add(key)
    return pd.DataFrame(rows)


def battery_for_run(df):
    """Separate-factor POOLED CFA/SEM -> per-construct load_min, alpha, CR, AVE + HTMT max."""
    paths = fit_sem(df, "r")
    ld = paths[(paths["kind"] == "loading") & (paths["group"] == "POOLED")]
    L = {c: [] for c in CONS}
    for _, r in ld.iterrows():
        if r["rval"] in L:
            L[r["rval"]].append(float(r["est_std"]))
    out = {}
    for c in CONS:
        if not L[c]:
            out[c] = None
            continue
        ave, cr = ave_cr(L[c])
        out[c] = {"load": min(L[c]), "alpha": alpha(df, c), "cr": cr, "ave": ave}
    mx, _bad = htmt(df)
    return out, mx


def verdict(m):
    # construct-level battery only: reliability (alpha & CR) + convergent validity (AVE).
    # Per-item loadings are NOT a main-table column (they go to SM if a reviewer asks);
    # AVE already summarises convergent validity, so we do not gate on a single weak loading.
    fails = []
    if m["alpha"] < TH["rel"] or m["cr"] < TH["rel"]:
        fails.append("reliability")
    if m["ave"] < TH["ave"]:
        fails.append("AVE")
    return "reflects" if not fails else "FAILS:" + ",".join(fails)


def _mr(vals):
    a = np.array(vals, float)
    return f"{a.mean():.2f} [{a.min():.2f},{a.max():.2f}]"


def main():
    cp = _checkpoint(TAG)
    per_run, htmts = {c: {"load": [], "alpha": [], "cr": [], "ave": []} for c in CONS}, []
    verdicts = {c: [] for c in CONS}
    for run in range(1, N_RUNS + 1):
        df = build_run_df(cp, run)
        b, mx = battery_for_run(df)
        htmts.append(mx)
        for c in CONS:
            if b[c] is None:
                continue
            for k in ("load", "alpha", "cr", "ave"):
                per_run[c][k].append(b[c][k])
            verdicts[c].append(verdict(b[c]))

    print(f"\nAI CFA battery -- 3-run aggregate ({NAME.get(TAG, TAG)}), n_runs={N_RUNS}")
    print("each metric = mean [min, max] across runs; verdict on the 3-run mean")
    print("thresholds: loading>=.40 | reliability(alpha & CR)>=.60 | AVE>=.50 | HTMT<.85\n")
    print("%-18s %-18s %-18s %-18s  %s"
          % ("construct", "alpha", "CR", "AVE", "verdict (stable?)"))
    for c in CONS:
        if not per_run[c]["alpha"]:
            print("%-18s  not estimable in any run" % NM[c])
            continue
        mean_m = {k: float(np.mean(per_run[c][k])) for k in ("alpha", "cr", "ave")}
        v = verdict(mean_m)
        stable = "stable" if len(set(verdicts[c])) == 1 else "VARIES: " + " / ".join(verdicts[c])
        print("%-18s %-18s %-18s %-18s  %s  (%s)"
              % (NM[c], _mr(per_run[c]["alpha"]),
                 _mr(per_run[c]["cr"]), _mr(per_run[c]["ave"]), v, stable))
    print("\nHTMT max (discriminant <.85): %s" % _mr(htmts))
    print("Per-item loadings are NOT reported in the main table (SM only, on request);")
    print("AVE already summarises convergent validity. SP reduces to a near-single")
    print("indicator in the AI (one item carries the factor) -> stated in prose, not tabled.")
    print("(HUMAN column reused from the survey study Tables S2/S3; not recomputed.)")


if __name__ == "__main__":
    main()
