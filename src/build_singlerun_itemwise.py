"""Build a SINGLE-RUN itemwise per-household CSV from a runs>1 checkpoint.

DESIGN_LOCKED sec 5 + aggregate_responses note: the between-household SD and the
reliability (alpha/CFA) headline MUST be computed on ONE representative run.
Run-averaging shrinks the between-household SD and inflates alpha, so the
run-averaged CSV (outputs/llm_sem_data_<tag>_itemwise.csv) is the SEM input ONLY.
THIS file produces the single-run per-household CSV that fig_levels_spread /
fig_equity / cfa_ai / determinism_si read from outputs/itemwise_full/.

For a single-run study (runs=1, e.g. fiwg12b) the averaged CSV already equals one
run, so this builder is a no-op equivalent; it exists for the runs=3 study
(fiwg12bD3) where the two differ.

Usage:  python src/build_singlerun_itemwise.py <tag> [run_id]   (default run_id=1)
  reads  outputs/llm_checkpoint_<tag>_itemwise.jsonl  (or outputs/itemwise_full/)
  writes outputs/itemwise_full/llm_sem_data_<tag>_itemwise.csv  (run_id rows only)
"""
import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
import config


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "fiwg12bD3"
    run_id = int(sys.argv[2]) if len(sys.argv) > 2 else 1

    candidates = [f"outputs/llm_checkpoint_{tag}_itemwise.jsonl",
                  f"outputs/itemwise_full/llm_checkpoint_{tag}_itemwise.jsonl"]
    cp = next((p for p in candidates if os.path.exists(p)), None)
    if not cp:
        raise FileNotFoundError(f"no checkpoint for tag={tag} (looked in {candidates})")

    item_cols = [col for c in config.CONSTRUCTS if c != "FE"
                 for col in config.CONSTRUCT_ITEMS[c]]

    rows, seen, n_run = [], set(), 0
    with open(cp, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue                       # skip a half-written trailing line
            if r.get("run_id") != run_id:
                continue
            n_run += 1
            key = (r["group"], r["profile_id"])
            if key in seen:                    # first occurrence wins (defensive)
                continue
            ratings = r.get("ratings", {})
            arat = r.get("action_ratings", {})
            row = {"group": r["group"], "profile_id": r["profile_id"],
                   "FE": float(r.get("fe_value", 0))}
            # Keep ONLY fully-parsed rows so a partial run cannot silently inject
            # NaNs that would bias the SD / alpha downward.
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
            if not ok or not all(a in arat for a in config.ACTIONS):
                continue
            for a in config.ACTIONS:
                row[f"action_{a}"] = float(arat[a])
            row["MG_dummy"] = 1 if r["group"] == "MG" else 0
            row["n_runs_used"] = 1
            rows.append(row)
            seen.add(key)

    if not rows:
        raise ValueError(f"no fully-parsed records for run_id={run_id} in {cp}")

    ordered = (["group", "profile_id", "FE"] + item_cols
               + [f"action_{a}" for a in config.ACTIONS] + ["MG_dummy", "n_runs_used"])
    df = pd.DataFrame(rows)[[c for c in ordered if c in pd.DataFrame(rows).columns]]

    os.makedirs("outputs/itemwise_full", exist_ok=True)
    out = f"outputs/itemwise_full/llm_sem_data_{tag}_itemwise.csv"
    df.to_csv(out, index=False)
    print(f"[single-run] tag={tag} run_id={run_id}  ({n_run} records at this run_id) -> {out}")
    print(f"  rows kept={len(df)}  MG={int((df['group'] == 'MG').sum())}  "
          f"NMG={int((df['group'] == 'NMG').sum())}")
    print(f"  run-averaged SEM input remains outputs/llm_sem_data_{tag}_itemwise.csv")


if __name__ == "__main__":
    main()
