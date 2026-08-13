import json
import os
import time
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

# Transport-level retry. A single transient server error used to abort the whole experiment: on
# 2026-08-12 one Ollama HTTP 500, 96 households into a 10-run job, propagated out of run_experiment
# and killed it. Nothing about that error was permanent -- the server was serving again seconds
# later -- but a multi-day unattended run cannot depend on the server never hiccuping.
#
# This is deliberately NOT the same thing as the parse retries below. A parse retry means the model
# answered and the answer was unusable; this means the call never completed. They are counted
# separately so a run's record cannot confuse "the model kept giving me garbage" with "the server
# was flaky", which call for different responses from whoever reads it.
#
# Where the count LANDS depends on the arm: the metered (full-instrument) arm carries it into
# run_meta/ as coverage.transient_call_failures, but the committed arms run with meta=None and no
# metadata writer, so for them the retry lines below are stdout only. Do not read the absence of a
# recorded count for those arms as an absence of retries.
LLM_CALL_ATTEMPTS = 10
LLM_BACKOFF_S = (2, 4, 8, 16, 30, 60, 60, 60, 60)   # ~5 min of patience: survives a server restart


def _is_retryable(err):
    """Whether an LLMCallError is worth waiting on.

    LLMCallError is a catch-all: the backends raise it for a dropped socket and for a rejected API
    key alike. Retrying the second kind just burns five minutes to reach the same answer, and worse,
    buries the real message (a bad key, a malformed request) under a wall of retry lines. A status
    code in the 4xx range means the server understood us and said no -- except 408 (timeout) and 429
    (rate limit), which are explicitly "try again". No status at all means the call never reached a
    server, which is the transient case this retry exists for."""
    cause = err.__cause__
    code = getattr(cause, "code", None) or getattr(cause, "status_code", None)
    if code is None:
        return True
    if code in (408, 429):
        return True
    return not 400 <= code < 500


def call_llm(backend, prompt, label=None, attempts=None):
    """One completion, retried through transient transport failures.

    `label` names the prompt type (a construct, or an adaptation item) for the metering wrapper in
    floodllm.runmeta, which is what lets the compute table attribute tokens to an 11-item block
    rather than reporting one undifferentiated total. Plain backends never read the attribute, so
    the committed arms are unaffected.

    `attempts` overrides the retry budget; --probe passes 1, since a sanity check that spends five
    minutes discovering the backend is misconfigured has stopped being a sanity check."""
    attempts = LLM_CALL_ATTEMPTS if attempts is None else attempts
    if label is not None:
        backend._current_label = label
    for attempt in range(1, attempts + 1):
        try:
            return backend.complete(prompt)
        except LLMCallError as e:
            fatal = attempt == attempts or not _is_retryable(e)
            # Counted before the decision to abort, so the tally includes the failure that ended the
            # run rather than stopping one short of it.
            backend._transient_retries = getattr(backend, "_transient_retries", 0) + 1
            if fatal:
                # Give up loudly. Continuing would either invent data or silently shrink the sample.
                # The checkpoint holds everything finished so far, so re-running the same command
                # resumes rather than restarts.
                why = (f"{attempt} consecutive failures" if attempt == attempts
                       else "a failure the server will not reconsider (4xx)")
                raise LLMCallError(
                    f"{why} calling the model (last: {e}). The backend looks genuinely broken "
                    f"rather than briefly unhappy; fix it and re-run the same command to resume "
                    f"from the checkpoint.") from e
            wait = LLM_BACKOFF_S[min(attempt - 1, len(LLM_BACKOFF_S) - 1)]
            print(f"  [retry] LLM call failed ({e}); attempt {attempt}/{attempts}, "
                  f"waiting {wait}s", flush=True)
            time.sleep(wait)

def elicit_one_run(backend, profile, persona_prompt, run_id, prompt_variant="itemwise",
                   items_by_con=None, adaptation_items=None, tenure=None, item_text=None):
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
    # Defaults to the published-SM wording, so the committed arms render byte-identically. The
    # survey-faithful arm passes config.administered_item_text().
    item_text = item_text or config.ITEM_TEXT

    # ── Stage 2: construct measurement ──────────────────────
    # FE is skipped — it is a factual antecedent (resp.fe_value), not elicited.
    for construct in config.CONSTRUCTS:

        if construct == "FE":
            continue

        columns = items_by_con[construct]
        items = [(c, item_text[c]) for c in columns]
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
                   ablation=None, full_instrument=False, meta=None, run_major=False):
    """`full_instrument=False` reproduces the committed arms exactly.

    `run_major` changes only the ORDER in which the same calls are issued. The default
    (profile-major) finishes all `n_runs` for one household before moving on, which is what every
    committed arm did. `run_major=True` instead completes run 1 across all households, then run 2.

    Order matters here for two reasons, both about what an interrupted or in-progress job is worth:

      * A COMPLETE RUN is the unit every downstream statistic needs. Purification, reliability, the
        violin figures and the per-run SEM all want 937 households sharing one run_id. Profile-major
        reaches its first complete run only when the LAST household finishes, so a 60-hour job
        yields nothing analysable until the very end.
      * It degrades gracefully. Killed at 60%, run-major leaves six complete, analysable runs;
        profile-major leaves ten runs that are each 60% done -- that is, no complete run at all.

    Resume is unaffected either way: the checkpoint is keyed on (group, profile_id, run), so
    switching order mid-arm skips exactly the work already done and loses nothing.

    One constraint on run_major. `prompts._want_reasons()` draws from a module-level RNG on every
    action-prompt call whenever reasons are sampled rather than always-on (`--brief`), so reordering
    the calls reorders that stream and changes WHICH calls capture a reason trace. It is inert for
    both arms that exist today -- the full-instrument arm returns from Stage 3a before the action
    prompt is ever built, and the committed arms run without `--brief` so the sampler is never
    consulted -- but a future `--brief` run WITHOUT `--full-instrument` must not assume its reason
    sampling matches a profile-major run of the same seed.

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
    # The survey-faithful arm asks what the survey asked; every other arm keeps the published-SM
    # wording its frozen data was produced under.
    item_text = config.administered_item_text() if full_instrument else None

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

    # One work item per household, in the original group-then-profile order.
    work = [(group, profile, build_persona_prompt(profile),
             config.adaptation_items_for(profile.tenure) if full_instrument else None)
            for group in config.GROUPS for profile in profiles_by_group[group]]

    if run_major:
        # Run 1 for every household, then run 2, and so on. Order only -- the same calls are made.
        schedule = [(run, w) for run in range(1, n_runs + 1) for w in work]
        print(f"  [order] run-major: completing each run across all {len(work)} households "
              f"before starting the next")
    else:
        schedule = [(run, w) for w in work for run in range(1, n_runs + 1)]
        for group in config.GROUPS:
            print(f"  [{group}] {len(profiles_by_group[group])} profiles x {n_runs} runs")

    # Counts SKIPPED entries too, not just newly elicited ones. Counting only new work would let a
    # resume grind through hundreds of already-done household-runs without ever flushing provenance,
    # so a second interruption during that stretch would leave the run_meta records staler than the
    # checkpoint they describe.
    done_since_flush = 0
    for run, (group, profile, persona_prompt, adaptation_items) in schedule:
        done_since_flush += 1
        if (group, profile.profile_id, run) in done:
            if meta is not None:
                meta.skip_resumed(run, profile.tenure)
            continue                # already done in a previous session
        if meta is not None:
            meta.begin(run)
        resp = elicit_one_run(backend, profile, persona_prompt, run,
                              prompt_variant=prompt_variant,
                              items_by_con=items_by_con,
                              adaptation_items=adaptation_items,
                              tenure=profile.tenure if full_instrument else None,
                              item_text=item_text)
        all_responses.append(resp)
        if checkpoint_path:
            _append_checkpoint(checkpoint_path, resp)
        if meta is not None:
            meta.record_response(resp)
        if done_since_flush >= 250:
            done_since_flush = 0
            print(f"    [{len(all_responses)}/{len(work) * n_runs} elicited"
                  f"{f' | run {run}' if run_major else ''}]", flush=True)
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
    raw = call_llm(backend, prompt, attempts=1)   # fail fast: this is a sanity check
    ratings, reasons, ok = parse_rating_response(raw, cols)
    print(f"\n[probe] construct {construct}: parse_success={ok}")
    print(f"  ratings: {ratings}")

    # ... and the action block.
    araw = call_llm(backend, build_action_prompt(persona, _want_reasons()), attempts=1)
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
