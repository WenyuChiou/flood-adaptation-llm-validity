import json

import numpy as np
import pandas as pd

from . import config
from .constructs import GROUP_PREDICTOR, INSURANCE, _used_item_columns
from .paths import ARMS, ROOT

def _all_item_columns(items_by_con=None):
    """Ordered list of every item column that should appear in the dataset."""
    items_by_con = items_by_con or config.CONSTRUCT_ITEMS
    cols = []
    for construct in config.CONSTRUCTS:
        if construct == "FE":
            cols.append("FE")
        else:
            cols.extend(items_by_con[construct])
    return cols

def aggregate_responses(all_responses, n_runs, items_by_con=None):
    """Run-averaged item/action ratings per profile, KEEPING any profile with
    >=1 valid (fully-parsed) run. We do NOT require all n_runs: requiring all
    would drop specific real respondents non-randomly (parse failures correlate
    with long multi-clause FE personas), biasing the sample away from the
    flooded-MG cell that the FE->TP path and equity contrast depend on.

    NOTE: the between-household SD for the variance headline must be computed on
    a SINGLE representative run from llm_raw_*.json — run-averaging here shrinks
    between-household SD — and ICC needs the unaveraged runs. Both live in the
    raw JSON; this CSV is a run-averaged build artifact (not read by any analysis path)."""
    from collections import defaultdict
    runs_by_profile = defaultdict(list)
    attempted = defaultdict(set)
    for r in all_responses:
        runs_by_profile[(r.group, r.profile_id)].append(r)
        attempted[(r.group, "flooded" if r.fe_value else "never-flooded")].add(
            r.profile_id)

    # Which item set this arm used. Defaults to the human-purified 24 so the committed arms are
    # unaffected; the full-instrument arm passes config.CONSTRUCT_ITEMS_FULL.
    items_by_con = items_by_con or config.CONSTRUCT_ITEMS

    def _construct_ok(resp, construct):
        got = resp.ratings.get(construct, {})
        return all(col in got for col in items_by_con[construct])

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
            for col in items_by_con[construct]:
                obs[col] = float(np.mean([r.ratings[construct][col] for r in good]))
        if not complete:
            continue

        # Adaptation. The survey-faithful arm records tenure, and which items a household was ASKED
        # depends on it -- a renter has no HE not because parsing failed but because the survey
        # never put it to them. Requiring the committed five-action set here would drop every
        # profile of that arm. The legacy arms carry no tenure and keep the original behaviour.
        tenure = getattr(runs[0], "tenure", None)
        if tenure:
            eligible = config.adaptation_items_for(tenure)
            # Pooled PER ITEM across runs, matching the per-construct rule above: one item that
            # failed to parse in a given run no longer discards that run's other items. The
            # household is still dropped if any item it was ELIGIBLE for has no usable run at all,
            # because a row missing an eligible answer cannot be compared like for like against
            # the human household it stands for.
            per_item = {item: [r.action_ratings[item] for r in runs if item in r.action_ratings]
                        for item in eligible}
            if any(not v for v in per_item.values()):
                continue
            obs["tenure"] = tenure
            for item in eligible:
                obs[f"action_{item.lower()}"] = float(np.mean(per_item[item]))
        else:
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

def prepare_sem_dataset(aggregated, items_by_con=None):
    """Build the final per-profile DataFrame mirroring the survey structure."""
    items_by_con = items_by_con or config.CONSTRUCT_ITEMS
    df = pd.DataFrame(aggregated)
    df[GROUP_PREDICTOR] = (df["group"] == "MG").astype(int)

    # Verify every expected item column is present.
    for col in _all_item_columns(items_by_con):
        assert col in df.columns, f"Missing item column {col}"

    # Descriptive check: LLM mean/SD per construct per group.
    for construct in config.CONSTRUCTS:
        cols = ["FE"] if construct == "FE" else items_by_con[construct]
        for group in config.GROUPS:
            sub = df[df["group"] == group][cols]
            if len(sub):
                print(f"  {group} {construct}: mean={sub.values.mean():.2f} "
                      f"sd={sub.values.std():.2f}")
    return df


def single_run_frame(arm, run_id=1):
    """The single-run frame for an arm, IN MEMORY -- same rows extract_single_run would write.

    Exists so a caller that only wants to read a run (per-run purification, per-run fits) does not
    have to write into the arm's output directory to get it. That matters while an arm is still
    being elicited: the writing form has to back up and restore the design-locked run-1 CSV, and
    doing that against a directory a live run is appending to is a needless hazard."""
    return extract_single_run(arm, run_id=run_id, write=False)


def extract_single_run(arm, run_id=1, write=True):
    """Build the design-lock single-run itemwise CSV for an arm.

    This is the packaged version of ``src/build_singlerun_itemwise.py``. It is
    a pure function of the frozen checkpoint plus ``run_id`` and writes the
    arm's configured ``singlerun_csv``.

    ``write=False`` returns the frame without touching disk (see single_run_frame).
    """
    full_instrument = False
    if arm in ARMS:
        cfg = ARMS[arm]
        checkpoint = ROOT / cfg["checkpoint"]
        out = ROOT / cfg["singlerun_csv"]
        tag = cfg.get("singlerun_tag", arm)
        full_instrument = bool(cfg.get("full_instrument"))
    else:
        # Back-compat for the legacy script: allow a raw tag.
        tag = arm
        candidates = [
            ROOT / f"outputs/llm_checkpoint_{tag}_itemwise.jsonl",
            ROOT / f"outputs/ai_sem_data/single_run/llm_checkpoint_{tag}_itemwise.jsonl",
        ]
        checkpoint = next((p for p in candidates if p.exists()), None)
        if checkpoint is None:
            raise FileNotFoundError(
                f"no checkpoint for tag={tag} (looked in {[str(p) for p in candidates]})")
        out = ROOT / f"outputs/ai_sem_data/single_run/llm_sem_data_{tag}_itemwise.csv"

    if not checkpoint.exists():
        raise FileNotFoundError(f"no checkpoint for arm={arm}: {checkpoint}")

    items_by_con = config.CONSTRUCT_ITEMS_FULL if full_instrument else config.CONSTRUCT_ITEMS
    item_cols = [
        col
        for construct in config.CONSTRUCTS
        if construct != "FE"
        for col in items_by_con[construct]
    ]

    rows, seen, n_run = [], set(), 0
    with open(checkpoint, encoding="utf-8") as f:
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
            n_run += 1
            key = (r["group"], r["profile_id"])
            if key in seen:
                continue
            if key == config.EXCLUDED_LLM_HOUSEHOLD:
                continue        # the analysis exclusion, applied to the same household

            ratings = r.get("ratings", {})
            arat = r.get("action_ratings", {})
            row = {
                "group": r["group"],
                "profile_id": r["profile_id"],
                "FE": float(r.get("fe_value", 0)),
            }
            ok = True
            for construct in config.CONSTRUCTS:
                if construct == "FE":
                    continue
                got = ratings.get(construct, {})
                for col in items_by_con[construct]:
                    if col not in got:
                        ok = False
                        break
                    row[col] = float(got[col])
                if not ok:
                    break
            if not ok:
                continue
            if full_instrument:
                # Eligibility is the survey's, not ours: a renter has no HE because the
                # questionnaire never asked, so requiring all four items here would drop every
                # renter. Missing an item the household WAS eligible for still drops the row.
                tenure = r.get("tenure")
                if not tenure:
                    continue
                eligible = config.adaptation_items_for(tenure)
                if not all(item in arat for item in eligible):
                    continue
                row["tenure"] = tenure
                for item in eligible:
                    row[f"action_{item.lower()}"] = float(arat[item])
            else:
                if not all(action in arat for action in config.ACTIONS):
                    continue
                for action in config.ACTIONS:
                    row[f"action_{action}"] = float(arat[action])
            row[GROUP_PREDICTOR] = 1 if r["group"] == "MG" else 0
            row["n_runs_used"] = 1
            rows.append(row)
            seen.add(key)

    if not rows:
        raise ValueError(f"no fully-parsed records for run_id={run_id} in {checkpoint}")

    action_cols = ([f"action_{item.lower()}" for item in config.ADAPTATION_ITEMS]
                   if full_instrument else [f"action_{a}" for a in config.ACTIONS])
    ordered = (
        ["group", "profile_id", "FE"]
        + (["tenure"] if full_instrument else [])
        + item_cols
        + action_cols
        + [GROUP_PREDICTOR, "n_runs_used"]
    )
    df = pd.DataFrame(rows)
    df = df[[col for col in ordered if col in df.columns]]

    if not write:
        return df

    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"[single-run] tag={tag} run_id={run_id}  ({n_run} records at this run_id) -> {out}")
    print(
        f"  rows kept={len(df)}  MG={int((df['group'] == 'MG').sum())}  "
        f"NMG={int((df['group'] == 'NMG').sum())}"
    )
    return df

def _drop_excluded(df):
    """Apply the analysis exclusion to a survey frame indexed 0..936 in file order.

    One row, recorded in config.EXCLUDED_SURVEY_ROW. Every reader of the survey that feeds an
    ANALYSIS goes through here or applies the same constant; personas.load_survey deliberately does
    not, because profile_id is enumerated over that frame and renumbering would break the mapping
    to records already elicited.

    Raises rather than silently doing nothing if the row is out of range: an exclusion that quietly
    fails to apply gives a 937-household analysis reported as 936."""
    row = config.EXCLUDED_SURVEY_ROW
    if row is None:
        return df
    if not 0 <= row < len(df):
        raise IndexError(
            f"EXCLUDED_SURVEY_ROW={row} is outside the survey's {len(df)} rows; the frozen file "
            f"changed, and the exclusion would otherwise drop nothing while the paper says 936.")
    return df.drop(index=row).reset_index(drop=True)


def build_survey_dataset(path=config.SURVEY_CSV, grouping="mgnmg"):
    """
    Build the empirical SEM dataset from the raw survey CSV: numeric item
    columns + FE (1=experienced, 0=not) + INS (Q27 insurance intention) +
    group + MG_dummy.

    grouping:
      "mgnmg"  (default) ??group = MG/NMG from config.GROUP_COLUMN; MG_dummy
                 = (group=="MG").  Byte-for-byte identical to the original.
      "tenure" ??PARALLEL analysis. group = RENTER/OWNER from Q5
                 (config.tenure_group: 1->RENTER, {2,3}->OWNER, 4/NaN dropped),
                 and the H1-H3 group dummy column (still named GROUP_PREDICTOR
                 == "MG_dummy" so the model spec + downstream readers are
                 unchanged) is REPOINTED to a RENTER indicator (renter=1).
                 Leaving the dummy constant collapses the POOLED fit.
    """
    df = pd.read_csv(path, dtype=str).iloc[1:].reset_index(drop=True)
    df = _drop_excluded(df)
    cols = _used_item_columns()
    out = df[cols].apply(pd.to_numeric, errors="coerce")
    # FE: survey Q14 coded 2=Yes(flooded), 1=No -> 1 / 0. VERIFIED against the
    # published SM + skip-logic (only Q14==2 answered the flood follow-ups);
    # the old (fe == YESNO_YES==1) coding was INVERTED. Use config.FE_YES.
    fe = pd.to_numeric(df[config.FE_COLUMN], errors="coerce")
    out["FE"] = (fe == config.FE_YES).astype(float)
    # INS: H11-H13 outcome = survey Q27 purchase intention (1-5)
    out[INSURANCE] = pd.to_numeric(df[config.INSURANCE_SURVEY_COL], errors="coerce")
    if grouping == "tenure":
        # RENTER/OWNER from Q5; drop 4 ("other") + NaN. The H1-H3 dummy
        # (GROUP_PREDICTOR column) is repointed to renter=1 (CRITICAL: a
        # constant dummy makes the POOLED fit singular).
        out["group"] = config.tenure_group(df[config.TENURE_COLUMN]).values
        # Drop non-{RENTER,OWNER} rows (Q5==4 / blanks) FIRST so the dummy is
        # computed only on retained rows (avoids an NA->int cast on dropped rows).
        out = out[out["group"].isin(config.TENURE_GROUPS)].reset_index(drop=True)
        out[GROUP_PREDICTOR] = (out["group"] == config.TENURE_DUMMY_GROUP).astype(int)
    else:
        grp = pd.to_numeric(df[config.GROUP_COLUMN], errors="coerce")
        out["group"] = np.where(grp == config.MG_VALUE, "MG", "NMG")
        out[GROUP_PREDICTOR] = (out["group"] == "MG").astype(int)
    return out.dropna(subset=cols + ["FE", INSURANCE]).reset_index(drop=True)

def _drop_excluded_llm(df):
    """Apply the recorded household exclusion without changing elicitation IDs."""
    key = config.EXCLUDED_LLM_HOUSEHOLD
    if key is None:
        return df
    required = {"group", "profile_id"}
    if not required.issubset(df.columns):
        if len(df) > config.ANALYSIS_N:
            raise ValueError("Generated analysis rows need group and profile_id for cohort exclusion")
        return df
    group, profile_id = key
    ids = pd.to_numeric(df["profile_id"], errors="raise")
    excluded = df["group"].eq(group) & ids.eq(profile_id)
    return df.loc[~excluded].reset_index(drop=True)


def load_llm_dataset(path):
    """LLM SEM dataset; map the elicited insurance intention to INS.

    Two column names carry that outcome across arms (config.INSURANCE_LLM_COLS): the committed arms
    wrote action_insurance, the survey-faithful arm writes action_fi. Without this the newer frame
    reaches the SEM with no INS at all, and fit_sem answers by returning an EMPTY DataFrame rather
    than raising -- which downstream renders as all-paths-"n/a", indistinguishable from a genuine
    non-identified fit."""
    df = _drop_excluded_llm(pd.read_csv(path))
    if INSURANCE not in df.columns:
        for col in config.INSURANCE_LLM_COLS:
            # Presence is not enough: an all-NaN column of the preferred name would win the
            # precedence and discard a populated one further down the list, and the rows would then
            # be dropped by the fit's dropna rather than by an honest "no outcome column" -- which
            # is the same indistinguishable-from-non-identified end state this mapping exists to
            # prevent. Require at least one real value before accepting a name.
            if col in df.columns and df[col].notna().any():
                df[INSURANCE] = df[col]
                break
    return df
