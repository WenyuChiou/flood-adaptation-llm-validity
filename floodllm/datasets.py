import numpy as np
import pandas as pd

from . import config

def _all_item_columns():
    """Ordered list of every item column that should appear in the dataset."""
    cols = []
    for construct in config.CONSTRUCTS:
        if construct == "FE":
            cols.append("FE")
        else:
            cols.extend(config.CONSTRUCT_ITEMS[construct])
    return cols

def aggregate_responses(all_responses, n_runs):
    """Run-averaged item/action ratings per profile, KEEPING any profile with
    >=1 valid (fully-parsed) run. We do NOT require all n_runs: requiring all
    would drop specific real respondents non-randomly (parse failures correlate
    with long multi-clause FE personas), biasing the sample away from the
    flooded-MG cell that the FE->TP path and equity contrast depend on.

    NOTE: the between-household SD for the variance headline must be computed on
    a SINGLE representative run from llm_raw_*.json — run-averaging here shrinks
    between-household SD — and ICC needs the unaveraged runs. Both live in the
    raw JSON; this CSV is the run-averaged SEM input only."""
    from collections import defaultdict
    runs_by_profile = defaultdict(list)
    attempted = defaultdict(set)
    for r in all_responses:
        runs_by_profile[(r.group, r.profile_id)].append(r)
        attempted[(r.group, "flooded" if r.fe_value else "never-flooded")].add(
            r.profile_id)

    def _construct_ok(resp, construct):
        got = resp.ratings.get(construct, {})
        return all(col in got for col in config.CONSTRUCT_ITEMS[construct])

    aggregated, kept = [], defaultdict(set)
    for (group, pid), runs in runs_by_profile.items():
        cell = (group, "flooded" if runs[0].fe_value else "never-flooded")
        obs = {"group": group, "profile_id": pid, "FE": float(runs[0].fe_value)}
        runs_used, complete = 0, True
        # Per-construct pooling: average each construct over the runs in which
        # THAT construct fully parsed. One bad construct in a run no longer
        # discards the run's other (good) constructs. Profile is kept iff every
        # construct parsed in >=1 run (else it cannot form a complete SEM row).
        for construct in config.CONSTRUCTS:
            if construct == "FE":
                continue
            good = [r for r in runs if _construct_ok(r, construct)]
            if not good:
                complete = False
                break
            runs_used = max(runs_used, len(good))
            for col in config.CONSTRUCT_ITEMS[construct]:
                obs[col] = float(np.mean([r.ratings[construct][col] for r in good]))
        if not complete:
            continue
        agood = [r for r in runs if all(a in r.action_ratings for a in config.ACTIONS)]
        if not agood:
            continue
        for action in config.ACTIONS:
            obs[f"action_{action}"] = float(
                np.mean([r.action_ratings[action] for r in agood]))
        obs["n_runs_used"] = runs_used
        aggregated.append(obs)
        kept[cell].add(pid)

    print("  [retention] kept / attempted profiles per cell "
          "(flooded cells are equity-critical):")
    for cell in sorted(attempted):
        print(f"    {cell[0]:>3} / {cell[1]:<13}: "
              f"{len(kept.get(cell, set()))}/{len(attempted[cell])}")
    return aggregated

def prepare_sem_dataset(aggregated):
    """Build the final per-profile DataFrame mirroring the survey structure."""
    df = pd.DataFrame(aggregated)
    df["MG_dummy"] = (df["group"] == "MG").astype(int)

    # Verify every expected item column is present.
    for col in _all_item_columns():
        assert col in df.columns, f"Missing item column {col}"

    # Descriptive check: LLM mean/SD per construct per group.
    for construct in config.CONSTRUCTS:
        cols = ["FE"] if construct == "FE" else config.CONSTRUCT_ITEMS[construct]
        for group in config.GROUPS:
            sub = df[df["group"] == group][cols]
            if len(sub):
                print(f"  {group} {construct}: mean={sub.values.mean():.2f} "
                      f"sd={sub.values.std():.2f}")
    return df
