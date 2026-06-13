# =============================================================
# run_elicitation.py
# Back-compat CLI + import shim for the floodllm package split.
# =============================================================

import argparse
import json
import os
import random
import re
import time
from dataclasses import asdict

import numpy as np
import pandas as pd

import config
import floodllm.prompts as _prompts
from floodllm.backends import LLMCallError, get_backend
from floodllm.datasets import _all_item_columns, aggregate_responses, prepare_sem_dataset
from floodllm.elicit import AgentResponse, call_llm, elicit_one_run, run_experiment, _print_usage, _probe
from floodllm.io import _append_checkpoint, load_checkpoint
from floodllm.parsing import (
    _parse_csv_ratings,
    _parse_itemwise_ratings,
    extract_json_block,
    parse_rating_response,
)
from floodllm.personas import (
    Profile,
    _PERSONA_SENTENCE_BUILDERS,
    _household_size_label,
    _label,
    _sanitize_year,
    _sentence_age,
    _sentence_construction,
    _sentence_dependents,
    _sentence_disability,
    _sentence_education,
    _sentence_employment,
    _sentence_english,
    _sentence_gender,
    _sentence_generations,
    _sentence_household,
    _sentence_housing,
    _sentence_housing_burden,
    _sentence_income,
    _sentence_occupation,
    _sentence_race,
    _sentence_sfha,
    _sentence_vehicle,
    _sentence_years,
    _to_int,
    build_fe_clause,
    build_profile,
    build_profiles,
    load_survey,
)
from floodllm.prompts import (
    INCLUDE_REASONS,
    REASON_SAMPLE,
    _reason_rng,
    _want_reasons,
    build_action_prompt,
    build_measurement_prompt,
    build_persona_prompt,
)

def main():
    ap = argparse.ArgumentParser(description="LLM agent behavioral elicitation")
    ap.add_argument("--mock", action="store_true",
                    help="use the offline deterministic backend (no Ollama)")
    ap.add_argument("--smoke", action="store_true",
                    help="tiny run (SMOKE_N_PROFILES x SMOKE_N_RUNS)")
    ap.add_argument("--full", action="store_true",
                    help="full study (N_PROFILES x N_RUNS)")
    ap.add_argument("--model", default=None,
                    help="override model name (default: config.MODELS)")
    ap.add_argument("--profiles", type=int, default=None,
                    help="cap profiles per group (FE-stratified subset; e.g. 30 "
                         "for the pilot). Omit with --full for all respondents (1-to-1).")
    ap.add_argument("--runs", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--temperature", type=float, default=None,
                    help="override config sampling temperature (e.g. 1.0); "
                         "default None uses config.TEMPERATURE")
    ap.add_argument("--fresh", action="store_true",
                    help="ignore and overwrite any existing checkpoint")
    ap.add_argument("--brief", action="store_true",
                    help="ratings only, no reason text (~3x faster)")
    ap.add_argument("--reason-sample", type=float, default=0.1,
                    help="in --brief mode, fraction of calls that still capture "
                         "a reason trace (default 0.1 = 10%%); 0 disables")
    ap.add_argument("--tag", default=None,
                    help="override output filename tag (default: model name); "
                         "use to avoid overwriting another run's outputs")
    ap.add_argument("--probe", action="store_true",
                    help="single sanity call: one construct + the action block "
                         "for one profile; print parsed JSON + usage, then exit")
    ap.add_argument("--prompt-variant", default="itemwise",
                    choices=["itemwise", "itemwise_nothink"],
                    help="per-item elicitation arm: 'itemwise' = think-then-score (SI "
                         "contrast); 'itemwise_nothink' = score only (main text). "
                         "Appended to the output tag.")
    ap.add_argument("--thinking", default="auto",
                    choices=["auto", "disabled", "enabled"],
                    help="Ollama thinking-mode: 'disabled' sets think=false at the "
                         "top level of the request (the reliable way to turn off "
                         "reasoning models like gemma4:e4b); leaked <think> tags are "
                         "stripped regardless. Default auto = leave the model's default.")
    args = ap.parse_args()

    if args.smoke and args.full:
        ap.error("choose either --smoke or --full, not both")
    smoke = args.smoke or not args.full     # default to smoke if unspecified

    # cap = max profiles per group (FE-stratified subset). None => full 1-to-1
    # (one persona per real respondent: MG 148 / NMG 789).
    if args.profiles is not None:
        cap = args.profiles
    elif smoke:
        cap = config.SMOKE_N_PROFILES
    else:
        cap = None                       # --full: all respondents, 1-to-1
    n_runs = args.runs or (config.SMOKE_N_RUNS if smoke else config.N_RUNS)
    models = [args.model] if args.model else config.MODELS

    global INCLUDE_REASONS, REASON_SAMPLE, _reason_rng
    _prompts.INCLUDE_REASONS = not args.brief
    _prompts.REASON_SAMPLE = 0.0 if not args.brief else max(0.0, min(1.0, args.reason_sample))
    _prompts._reason_rng = random.Random(args.seed)
    INCLUDE_REASONS = _prompts.INCLUDE_REASONS
    REASON_SAMPLE = _prompts.REASON_SAMPLE
    _reason_rng = _prompts._reason_rng
    # Brief calls with no reasons need few tokens; if any reasons can appear
    # (full mode or sampling>0) keep the full budget so reason JSON closes.
    any_reasons = INCLUDE_REASONS or REASON_SAMPLE > 0
    num_predict = config.NUM_PREDICT if any_reasons else 160

    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    survey_df = load_survey()
    print(f"Loaded survey: {len(survey_df)} respondents "
          f"(MG={(survey_df['_group']=='MG').sum()}, "
          f"NMG={(survey_df['_group']=='NMG').sum()})")
    reason_mode = ("full reasons" if INCLUDE_REASONS
                   else (f"brief, {REASON_SAMPLE:.0%} reason-sampled"
                         if REASON_SAMPLE > 0 else "brief (ratings only)"))
    def _backend_label(m):
        if args.mock:
            return "MOCK"
        return "ANTHROPIC" if str(m).startswith("claude") else "OLLAMA"

    cap_txt = "all respondents (1-to-1)" if cap is None else f"<={cap}/group"
    print(f"Mode: {_backend_label(models[0])} | {cap_txt} x {n_runs} runs "
          f"x {len(config.GROUPS)} groups | {reason_mode}")

    if args.probe:
        return _probe(models[0], survey_df, args, num_predict)

    results = {}
    for model in models:
        tag = args.tag or ("mock" if args.mock else model.replace(":", "-"))
        # always suffix the arm so output files are self-describing
        # (itemwise / itemwise_nothink — the only two arms)
        tag = f"{tag}_{args.prompt_variant}"
        print(f"\n=== model={model} ({_backend_label(model).lower()}) "
              f"prompt={args.prompt_variant} ===")
        _temp_kw = {} if args.temperature is None else {"temperature": args.temperature}
        backend = get_backend(model, use_mock=args.mock, num_predict=num_predict,
                              thinking=args.thinking, **_temp_kw)

        checkpoint_path = os.path.join(config.OUTPUT_DIR, f"llm_checkpoint_{tag}.jsonl")
        _t0 = time.time()
        responses = run_experiment(survey_df, backend, cap, n_runs,
                                   args.seed, checkpoint_path=checkpoint_path,
                                   prompt_variant=args.prompt_variant,
                                   overwrite=args.fresh)
        # Compute-cost capture (Methods): backend-summed Ollama tokens + wall clock.
        if hasattr(backend, "usage_summary"):
            usage = backend.usage_summary()
            usage.update({"tag": tag, "model": model, "n_runs": n_runs,
                          "wall_clock_s": round(time.time() - _t0, 1)})
            usage_path = os.path.join(config.OUTPUT_DIR, f"usage_{tag}.json")
            with open(usage_path, "w", encoding="utf-8") as _f:
                json.dump(usage, _f, indent=2)
            print(f"[usage] {usage_path}: in={usage['input_tokens']} out={usage['output_tokens']} "
                  f"calls={usage['calls']} wall={usage['wall_clock_s']}s model={usage['model_total_s']}s")
        aggregated = aggregate_responses(responses, n_runs)
        if not aggregated:
            print(f"[error] no profiles survived parsing for model={model}; "
                  f"nothing to save. Inspect llm_raw_{tag}.json for raw output.")
            raw_path = os.path.join(config.OUTPUT_DIR, f"llm_raw_{tag}.json")
            with open(raw_path, "w", encoding="utf-8") as f:
                json.dump([asdict(r) for r in responses], f, indent=2,
                          ensure_ascii=False)
            continue
        sem_df = prepare_sem_dataset(aggregated)

        sem_dir = os.path.join(config.OUTPUT_DIR, "ai_sem_data")
        os.makedirs(sem_dir, exist_ok=True)
        csv_path = os.path.join(sem_dir, f"llm_sem_data_{tag}.csv")  # derived CSVs live under outputs/ai_sem_data/
        raw_path = os.path.join(config.OUTPUT_DIR, f"llm_raw_{tag}.json")
        sem_df.to_csv(csv_path, index=False)
        with open(raw_path, "w", encoding="utf-8") as f:
            json.dump([asdict(r) for r in responses], f, indent=2, ensure_ascii=False)

        results[model] = sem_df
        print(f"Done: model={model} n_obs={len(sem_df)} -> {csv_path}")
        _print_usage(backend)

    return results


if __name__ == "__main__":
    main()
