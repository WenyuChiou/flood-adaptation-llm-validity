import json
import os
from dataclasses import dataclass, field

import numpy as np

from . import config, paths
from .backends import get_backend, LLMCallError
from .datasets import aggregate_responses, prepare_sem_dataset
from .io import _append_checkpoint, load_checkpoint
from .parsing import _parse_csv_ratings, extract_json_block, parse_rating_response
from .personas import build_profiles
from .prompts import (
    _want_reasons,
    build_action_prompt,
    build_measurement_prompt,
    build_persona_prompt,
)

@dataclass
class AgentResponse:
    profile_id: int
    run_id: int
    group: str
    fe_value: int = 0                                  # survey FE pass-through (not elicited)
    ratings: dict = field(default_factory=dict)        # {construct: {col: 1-5}}
    reasons: dict = field(default_factory=dict)        # {construct: {col: text}}
    action_ratings: dict = field(default_factory=dict) # {action: 1-5}
    action_reasons: dict = field(default_factory=dict)
    raw_output: dict = field(default_factory=dict)     # {stage: raw text} (audit)
    parse_success: bool = True
    retry_count: int = 0
    tenure: str = None      # 'homeowner' | 'renter' | 'resident'; set only by the full-instrument
                            # arm, where it decides which adaptation items the household is eligible
                            # for. Aggregation needs it to tell "not asked" from "asked and lost":
                            # without it, a renter with no HE looks identical to a failed parse.

def call_llm(backend, prompt, label=None):
    """`label` names the prompt type (a construct, or an adaptation item) for the metering wrapper
    in floodllm.runmeta, which is what lets the compute table attribute tokens to an 11-item block
    rather than reporting one undifferentiated total. Plain backends never read the attribute, so
    the committed arms are unaffected."""
    if label is not None:
        backend._current_label = label
    return backend.complete(prompt)

def elicit_one_run(backend, profile, persona_prompt, run_id, prompt_variant="itemwise",
                   items_by_con=None, adaptation_items=None, tenure=None):
    """One household, one run.

    Defaults reproduce the committed arms exactly: the human-purified 24-item set and the
    five-action willingness prompt. The full-instrument arm passes the two optional arguments:

      items_by_con     config.CONSTRUCT_ITEMS_FULL -- all 37 items, so the model is not handed the
                       human's surviving items and its factor structure can be estimated from its
                       own responses.
      adaptation_items result of config.adaptation_items_for(tenure) -- the survey's own adaptation
                       questions for THIS household's tenure branch, replacing the five-action
                       prompt. Routing is decided by the caller; passing a list here is what makes
                       a household's eligibility explicit in the call rather than inside a branch.

    Both default to None, so no existing caller changes behaviour."""
    resp = AgentResponse(profile_id=profile.profile_id, run_id=run_id,
                         group=profile.group, fe_value=profile.fe_value)
    items_by_con = items_by_con or config.CONSTRUCT_ITEMS

    # ── Stage 2: construct measurement ──────────────────────
    # FE is skipped — it is a factual antecedent (resp.fe_value), not elicited.
    for construct in config.CONSTRUCTS:

        if construct == "FE":
            continue

        columns = items_by_con[construct]
        items = [(c, config.ITEM_TEXT[c]) for c in columns]
        prompt = build_measurement_prompt(persona_prompt, items,
                                          variant=prompt_variant, construct=construct)

        retries, success = 0, False
        ratings, reasons = {}, {}
        while not success and retries < config.MAX_RETRIES:
            raw = call_llm(backend, prompt, label=construct)
            ratings, reasons, success = parse_rating_response(raw, columns)
            if not success:
                retries += 1
        resp.raw_output[construct] = raw
        resp.ratings[construct] = ratings
        resp.reasons[construct] = reasons
        resp.retry_count += retries
        if not success:
            resp.parse_success = False
            print(f"  [warn] parse failed: profile {profile.profile_id} "
                  f"run {run_id} construct {construct}")

    # ── Stage 3a: survey-faithful adaptation battery (full-instrument arm) ──
    # One prompt per eligible item, worded as the questionnaire worded it, on the survey's agreement
    # scale. Items the household was not eligible for are simply never issued, which is what keeps
    # the generated side comparable to the human side household for household.
    if adaptation_items is not None:
        from floodllm.prompts import build_adaptation_prompt, parse_adaptation_response
        # Recorded so aggregation can tell "not eligible" from "asked and lost". The caller already
        # computed tenure to derive adaptation_items; requiring it here keeps the two from drifting.
        if tenure is None:
            raise ValueError(
                "adaptation_items given without tenure: the eligible set and the tenure that "
                "produced it must travel together, or aggregation cannot distinguish a household "
                "that was never asked from one whose answer failed to parse")
        resp.tenure = tenure
        for item in adaptation_items:
            prompt = build_adaptation_prompt(persona_prompt, item)
            retries, value = 0, None
            while value is None and retries < config.MAX_RETRIES:
                raw = call_llm(backend, prompt, label=item)
                value = parse_adaptation_response(raw)
                if value is None:
                    retries += 1
            resp.raw_output[f"ADAPT_{item}"] = raw
            resp.retry_count += retries
            if value is None:
                resp.parse_success = False
                print(f"  [warn] adaptation parse failed: profile {profile.profile_id} "
                      f"run {run_id} item {item}")
            else:
                resp.action_ratings[item] = value
                resp.action_reasons[item] = ""
        return resp

    # ── Stage 3: action elicitation (committed arms) ─────────
    action_prompt = build_action_prompt(persona_prompt, _want_reasons())
    actions = list(config.ACTIONS)
    retries, success = 0, False
    while not success and retries < config.MAX_RETRIES:
        raw = call_llm(backend, action_prompt)
        resp.raw_output["ACTIONS"] = raw
        # primary: comma-separated integers (positional → config.ACTIONS order)
        csv_ratings, ok = _parse_csv_ratings(raw, actions)
        if ok:
            resp.action_ratings = csv_ratings
            resp.action_reasons = {a: "" for a in actions}
            success = True
        else:                                        # fallback: JSON object
            try:
                parsed = json.loads(extract_json_block(raw))
                for action in actions:
                    entry = parsed[action]
                    if isinstance(entry, dict):
                        resp.action_ratings[action] = int(entry["rating"])
                        resp.action_reasons[action] = entry.get("reason", "")
                    else:                            # bare rating
                        resp.action_ratings[action] = int(entry)
                        resp.action_reasons[action] = ""
                assert all(1 <= v <= 5 for v in resp.action_ratings.values())
                success = True
            except (json.JSONDecodeError, KeyError, ValueError, TypeError, AssertionError):
                retries += 1
    resp.retry_count += retries
    if not success:
        resp.parse_success = False
        print(f"  [warn] action parse failed: profile {profile.profile_id} "
              f"run {run_id}")

    return resp

def run_experiment(survey_df, backend, cap, n_runs, seed=42,
                   checkpoint_path=None, prompt_variant="itemwise", overwrite=False,
                   ablation=None, full_instrument=False, meta=None):
    """`full_instrument=False` reproduces the committed arms exactly.

    `full_instrument=True` is the survey-faithful arm: all 37 construct items (so the model's
    factor structure is estimated from its own answers rather than inherited from the human
    purification), and the adaptation battery routed by tenure the way the questionnaire routed it
    — every household gets FI, homeowners additionally get HE and BP, renters additionally get RL.

    `meta` is an optional RunMetadata collector (analysis/RUN_METADATA_SPEC.md); when given, the
    routing counts and per-run coverage are recorded as the run proceeds."""
    # Frozen-arm protection, applied to BOTH resume and --fresh. Compare BASENAMES, not
    # absolute paths: paths.ARMS[*]['checkpoint'] resolves to the canonical data/ location,
    # while re-elicitation drivers (run_elicitation.py) still build an outputs/ literal, so
    # an abspath compare silently misses. Without this, a resume targeting a deleted outputs/
    # original would restart from zero and overwrite frozen data (load_checkpoint treats a
    # missing file as 'nothing done yet'). Fail loud here, before any checkpoint write.
    if checkpoint_path:
        cp_base = os.path.basename(os.path.normcase(checkpoint_path))
        for arm_name, arm in paths.ARMS.items():
            if arm.get("frozen") and os.path.basename(
                    os.path.normcase(arm["checkpoint"])) == cp_base:
                raise RuntimeError(
                    f"Refusing to elicit into the FROZEN '{arm_name}' checkpoint "
                    f"({checkpoint_path}). The fiwg12bD3 run is complete and pinned by "
                    f"data/elicited/fiwg12bD3/FROZEN.sha256; eliciting here (resume OR "
                    f"--fresh) would overwrite frozen data. Use a NEW --tag for additional "
                    f"experiments.")
    if overwrite and checkpoint_path and os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)
        print(f"[fresh] removed existing checkpoint {checkpoint_path}")
    rng = np.random.RandomState(seed)
    prior, done = load_checkpoint(checkpoint_path)
    if done:
        print(f"[resume] loaded {len(prior)} completed runs from checkpoint; "
              f"skipping those")
    all_responses = list(prior)

    # 1-to-1: one persona per real respondent. Groups have unequal sizes
    # (MG 148 / NMG 789), so iterate each group over its OWN profiles.
    profiles_by_group = {g: build_profiles(survey_df, g, cap, rng, ablation=ablation)
                         for g in config.GROUPS}

    items_by_con = config.CONSTRUCT_ITEMS_FULL if full_instrument else None

    if full_instrument:
        # Refuse before the first call rather than mid-run: a household whose Q5 is unusable has no
        # defensible adaptation branch, and silently dropping or defaulting it would put the
        # generated side out of alignment with the human side household for household.
        bad = [(p.group, p.profile_id, p.source_row)
               for profs in profiles_by_group.values() for p in profs if p.tenure is None]
        if bad:
            raise ValueError(
                f"{len(bad)} profile(s) have an unusable {config.TENURE_COLUMN} and cannot be "
                f"routed to an adaptation branch (first: group={bad[0][0]} "
                f"profile_id={bad[0][1]} survey row={bad[0][2]}). The survey's own skip-logic "
                f"decides this; guessing here would fabricate eligibility.")
        counts = {}
        for profs in profiles_by_group.values():
            for p in profs:
                counts[p.tenure] = counts.get(p.tenure, 0) + 1
        n_items = sum(len(v) for v in config.CONSTRUCT_ITEMS_FULL.values())
        print(f"  [full-instrument] {sum(counts.values())} profiles x {n_runs} runs | "
              f"{n_items} construct items | tenure "
              + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
        if meta is not None:
            meta.set_routing(counts)

    for group in config.GROUPS:
        profs = profiles_by_group[group]
        print(f"  [{group}] {len(profs)} profiles x {n_runs} runs")
        for j, profile in enumerate(profs):
            persona_prompt = build_persona_prompt(profile)
            adaptation_items = (config.adaptation_items_for(profile.tenure)
                                if full_instrument else None)
            for run in range(1, n_runs + 1):
                if (group, profile.profile_id, run) in done:
                    if meta is not None:
                        meta.skip_resumed(run, profile.tenure)
                    continue        # already done in a previous session
                if meta is not None:
                    meta.begin(run)
                resp = elicit_one_run(backend, profile, persona_prompt, run,
                                      prompt_variant=prompt_variant,
                                      items_by_con=items_by_con,
                                      adaptation_items=adaptation_items,
                                      tenure=profile.tenure if full_instrument else None)
                all_responses.append(resp)
                if checkpoint_path:
                    _append_checkpoint(checkpoint_path, resp)
                if meta is not None:
                    meta.record_response(resp)
            if (j + 1) % 25 == 0:
                print(f"    [{group}: {j + 1}/{len(profs)} profiles]")
                if meta is not None:
                    # Flushed as the run proceeds: this arm takes tens of hours, and a record that
                    # only exists after a clean exit is exactly the record a crash destroys.
                    meta.write(verbose=False)

    return all_responses

def _print_usage(backend):
    """Print cumulative token usage if the backend tracks it. Key-safe across backends:
    Anthropic carries est_cost_usd + cache_* tokens; Ollama carries neither."""
    if not hasattr(backend, "usage_summary"):
        return
    s = backend.usage_summary()
    cache = ""
    if "cache_write_tokens" in s:
        cache = f" cache_write={s['cache_write_tokens']:,} cache_read={s['cache_read_tokens']:,}"
    cost = ""
    if s.get("est_cost_usd") is not None:
        cost = f" | est. cost ${s['est_cost_usd']}"
    print(f"[usage] {s['calls']} calls | in={s['input_tokens']:,}{cache} "
          f"out={s['output_tokens']:,}{cost}")

def _probe(model, survey_df, args, num_predict):
    """One construct call + the action block for one profile; print + exit."""
    backend = get_backend(model, use_mock=args.mock, num_predict=num_predict,
                          thinking=args.thinking)
    rng = np.random.RandomState(args.seed)
    profile = build_profiles(survey_df, config.GROUPS[0], 1, rng)[0]
    persona = build_persona_prompt(profile)

    # One construct (first non-FE construct) ...
    construct = next(c for c in config.CONSTRUCTS if c != "FE")
    cols = config.CONSTRUCT_ITEMS[construct]
    items = [(c, config.ITEM_TEXT[c]) for c in cols]
    prompt = build_measurement_prompt(persona, items, variant=args.prompt_variant, construct=construct)
    raw = call_llm(backend, prompt)
    ratings, reasons, ok = parse_rating_response(raw, cols)
    print(f"\n[probe] construct {construct}: parse_success={ok}")
    print(f"  ratings: {ratings}")

    # ... and the action block.
    araw = call_llm(backend, build_action_prompt(persona, _want_reasons()))
    try:
        parsed = json.loads(extract_json_block(araw))
        a = {k: (v.get('rating') if isinstance(v, dict) else v)
             for k, v in parsed.items()}
        print(f"[probe] actions: {a}")
    except (json.JSONDecodeError, AttributeError) as e:
        print(f"[probe] action parse failed: {e}\n  raw: {araw[:200]}")

    _print_usage(backend)
    print("[probe] OK - backend and key are working.")
    return backend
