from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = "outputs"
DATA_DIR = "data"

# Existing experiment files keep their recorded names; public arm names are descriptive.
HISTORICAL_SURVEY_OUTPUT_DIR = "full37"
HISTORICAL_ARM_NAMES = {
    "gemma_survey": ("gemma_full37",),
    "sonnet_survey": ("sonnet_full37",),
    "gemma_context_only": ("gemma_noperp_full37",),
    "gemma_partial_profile": ("gemma_noflood_full37",),
}


def recorded_arm_matches(recorded_name, arm):
    """Recognize current and historical provenance IDs without mixing arm prefixes."""
    value = str(recorded_name)
    return any(value == name or value.startswith(name + "_")
               for name in (arm, *HISTORICAL_ARM_NAMES.get(arm, ())))


def _input(primary, fallback):
    """Prefer the canonical data/ frozen-input location; fall back to the legacy
    location during the Phase-5 transition (the originals are kept until the final
    cleanup step). Returns a repo-root-relative path string."""
    return primary if (ROOT / primary).exists() else fallback


# RUN policy -- TWO tracks, split by what the statistic is (supersedes the 2026-06-12
# single-run-everywhere note). SI tables are named by KEY below, never by number:
# paper/si_numbering.py owns the numbering, so reordering the supplement cannot strand a
# stale "Table Sn" in this comment.
#   (a) DISTRIBUTIONAL statistics (reliability, levels, spread, and every violin/level
#       figure: Fig 7 / 10 / 11, plus the SI construct-distribution table -- si_numbering key
#       "distribution_LLM") read `singlerun_csv` = RUN 1 and must stay that
#       way. Collapsing runs per household shrinks the household-to-household SD, which
#       would FAKE the compression finding, and it inflates reliability.
#   (b) PATH-COEFFICIENT statistics (pooled + by-group SEM betas: Fig 8 / 9, si_numbering keys
#       "structure" / "structure_bygroup")
#       use the MEDIAN across the 10 runs (compute_structure_runs / compute_equity_runs).
#       Each run is fitted independently and the median is taken per path, so within-run
#       dispersion is preserved; the bracket reports the min-max across runs.
# Row-wise RUN-AVERAGING is never used for either track. `runavg_csv` is still built by
# build-datasets and kept only as an optional robustness artifact; no analysis path reads it.
ARMS = {
    "think": {
        "checkpoint": _input("data/elicited/fiwg12bD3/llm_checkpoint_fiwg12bD3_itemwise.jsonl",
                             "outputs/llm_checkpoint_fiwg12bD3_itemwise.jsonl"),
        "runavg_csv": "outputs/ai_sem_data/llm_sem_data_fiwg12bD3_itemwise.csv",
        "singlerun_csv": "outputs/ai_sem_data/single_run/llm_sem_data_fiwg12bD3_itemwise.csv",
        "singlerun_tag": "fiwg12bD3",
        "frozen": True,
    },
    "nothink": {
        "checkpoint": _input("data/elicited/fiwg12bD3/llm_checkpoint_fiwg12bD3_itemwise_nothink.jsonl",
                             "outputs/llm_checkpoint_fiwg12bD3_itemwise_nothink.jsonl"),
        "runavg_csv": "outputs/ai_sem_data/llm_sem_data_fiwg12bD3_itemwise_nothink.csv",
        "singlerun_csv": "outputs/ai_sem_data/single_run/llm_sem_data_fiwg12bD3nt_itemwise.csv",
        "singlerun_tag": "fiwg12bD3nt",
        "frozen": True,
    },
    # cross-model robustness (no-think / score-only). NOT frozen + distinct outputs/cross_model paths,
    # so it never touches the gemma main arms above. Arm name contains "nothink" -> itemwise_nothink
    # (score-only) prompt, matching the main arm. Re-add one arm per cross-model model.
    "llama31_nothink": {
        "checkpoint": "outputs/llama3.1-8b/llm_checkpoint_llama31-8b_itemwise_nothink.jsonl",
        "runavg_csv": "outputs/llama3.1-8b/llm_sem_data_llama31-8b_itemwise_nothink.csv",
        "singlerun_csv": "outputs/llama3.1-8b/single_run/llm_sem_data_llama31-8b_itemwise_nothink.csv",
        "singlerun_tag": "llama31nt",
        "usage_json": "outputs/llama3.1-8b/usage_llama31-8b_itemwise_nothink.json",
        "frozen": False,
    },
    "mistral7_nothink": {
        "checkpoint": "outputs/mistral-7b/llm_checkpoint_mistral-7b_itemwise_nothink.jsonl",
        "runavg_csv": "outputs/mistral-7b/llm_sem_data_mistral-7b_itemwise_nothink.csv",
        "singlerun_csv": "outputs/mistral-7b/single_run/llm_sem_data_mistral-7b_itemwise_nothink.csv",
        "singlerun_tag": "mistral7nt",
        "usage_json": "outputs/mistral-7b/usage_mistral-7b_itemwise_nothink.json",
        "frozen": False,
    },
    # LEGACY / OLD SONNET ARM — KEEP READ-ONLY FOR THE CURRENT REPORTED RESULTS.
    # This arm was elicited earlier on the 24 questions retained by the HUMAN
    # measurement model.  It is not instrument-matched to gemma_survey and must
    # never be mistaken for the planned survey-faithful Sonnet experiment below.
    # New work uses sonnet_survey.  This checkpoint remains registered only so
    # the existing manuscript figures and tables stay traceable until replaced.
    "sonnet46_nothink": {
        "checkpoint": "outputs/sonnet-4-6/llm_checkpoint_sonnet-4-6_itemwise_nothink.jsonl",
        "runavg_csv": "outputs/sonnet-4-6/llm_sem_data_sonnet-4-6_itemwise_nothink.csv",
        "singlerun_csv": "outputs/sonnet-4-6/single_run/llm_sem_data_sonnet-4-6_itemwise_nothink.csv",
        "singlerun_tag": "sonnet46nt",
        "usage_json": "outputs/sonnet-4-6/usage_sonnet-4-6_itemwise_nothink.json",
        "legacy": True,
        "instrument_scope": "human_retained_24",
        "frozen": False,
    },
    # DISCUSSION-ONLY ablations on gemma4:12b (mechanism/robustness, NOT main results).
    # The `ablation` key drives the prompt (parser UNCHANGED): no_persona = strip ALL household
    # attributes (generic-resident baseline -> tests feature-conditionality of the manufacture);
    # no_flood = strip the SFHA flood-zone sentence + the flood-experience clause (no supplied
    # flood cue -> tests whether the LLM's threat is read off the supplied flood signal).
    "gemma_noperp_nothink": {
        "checkpoint": "outputs/ablations/gemma_noperp/llm_checkpoint_gemma_noperp_itemwise_nothink.jsonl",
        "runavg_csv": "outputs/ablations/gemma_noperp/llm_sem_data_gemma_noperp_itemwise_nothink.csv",
        "singlerun_csv": "outputs/ablations/gemma_noperp/single_run/llm_sem_data_gemma_noperp_itemwise_nothink.csv",
        "singlerun_tag": "gemmanoperpnt",
        "usage_json": "outputs/ablations/gemma_noperp/usage_gemma_noperp_itemwise_nothink.json",
        "ablation": "no_persona",
        "frozen": False,
    },
    "gemma_noflood_nothink": {
        "checkpoint": "outputs/ablations/gemma_noflood/llm_checkpoint_gemma_noflood_itemwise_nothink.jsonl",
        "runavg_csv": "outputs/ablations/gemma_noflood/llm_sem_data_gemma_noflood_itemwise_nothink.csv",
        "singlerun_csv": "outputs/ablations/gemma_noflood/single_run/llm_sem_data_gemma_noflood_itemwise_nothink.csv",
        "singlerun_tag": "gemmanofloodnt",
        "usage_json": "outputs/ablations/gemma_noflood/usage_gemma_noflood_itemwise_nothink.json",
        "ablation": "no_flood",
        "frozen": False,
    },
    # SURVEY-FAITHFUL arm (analysis/DESIGN_PER_SOURCE_CFA.md). Two things separate it from every
    # arm above: the model answers all 37 construct items rather than the 24 the HUMAN CFA left
    # standing, so its factor structure is estimated from its own responses instead of inherited;
    # and the adaptation battery is the questionnaire's own, routed by tenure exactly as the survey
    # routed it (everyone FI; homeowners also HE + BP; renters also RL). Its item columns and
    # action columns therefore differ from the arms above, and it is read by its own analysis path.
    "gemma_survey": {
        "checkpoint": "outputs/full37/llm_checkpoint_gemma_full37_itemwise_nothink_fullscale.jsonl",
        "runavg_csv": "outputs/full37/llm_sem_data_gemma_full37_itemwise_nothink_fullscale.csv",
        "singlerun_csv": "outputs/full37/single_run/llm_sem_data_gemma_full37.csv",
        "singlerun_tag": "gemmafull37",
        "usage_json": "outputs/full37/usage_gemma_full37_itemwise_nothink_fullscale.json",
        "run_meta_dir": "outputs/full37/run_meta",
        "full_instrument": True,
        # The arm carries what DEFINES the run, so `elicit --arm <name>` needs no extra flags and
        # two arms differing only in model are genuinely comparable.
        "prompt_variant": "itemwise_nothink_fullscale",
        "run_major": True,
        "num_predict": 256,
        # Item wording: the instrument AS FIELDED (Qualtrics label row), not the published SM's
        # retyped copy, which differs on seven items -- two of them substantively (Q25_5 / Q25_8
        # were administered as "cost-effective", the SM says "affordable"). See
        # config.ITEM_TEXT_ADMINISTERED. Every other arm predates this correction.
        "item_text": "administered",
        "frozen": False,
    },
    # Frontier model on the SAME survey-faithful instrument: all 37 items, adaptation routed by
    # tenure, administered wording. Paired with gemma_survey so the two models answer an identical
    # questionnaire and the cross-model comparison is instrument-controlled rather than confounded
    # by the older 24-item block. Anthropic API -- real money; see the cost note before launching.
    "sonnet_survey": {
        "checkpoint": "outputs/full37_sonnet/llm_checkpoint_sonnet_full37_itemwise_nothink_fullscale.jsonl",
        "runavg_csv": "outputs/full37_sonnet/llm_sem_data_sonnet_full37_itemwise_nothink_fullscale.csv",
        "singlerun_csv": "outputs/full37_sonnet/single_run/llm_sem_data_sonnet_full37.csv",
        "singlerun_tag": "sonnetfull37",
        "usage_json": "outputs/full37_sonnet/usage_sonnet_full37_itemwise_nothink_fullscale.json",
        "run_meta_dir": "outputs/full37_sonnet/run_meta",
        # Identical to gemma_survey below the model: same instrument, same wording, same prompt
        # variant, same ordering, same output cap. The two arms differ ONLY in model, sampling and
        # paths, so any difference in their results is the model rather than the questionnaire.
        "full_instrument": True,
        "prompt_variant": "itemwise_nothink_fullscale",
        "run_major": True,
        "num_predict": 256,
        "item_text": "administered",
        # MODEL CHOICE: claude-sonnet-4-6, and deliberately NOT a later release (decided
        # 2026-08-16). The manuscript casts this arm as "a representative for frontier cloud-based
        # models" in a CONTROLLED two-arm comparison, and later Claude models cannot be controlled:
        # Sonnet 5 fixes temperature at 1 and refuses top_p and top_k outright (verified by calling
        # it, 2026-08-13). Running the frontier arm at a temperature nobody chose, differing from
        # the local arm's 0.7, would confound the model with the sampling regime -- and it would
        # land on the paper's headline finding, because between-household variance compression is
        # exactly what temperature governs. "This model compresses less" and "this model ran hotter"
        # would be indistinguishable.
        "model": "claude-sonnet-4-6",
        "backend": "anthropic",
        # Matched to gemma4:12b on the two axes Sonnet 4.6 allows. top_p is NOT set, and cannot be:
        # sending temperature and top_p together returns 400, "`temperature` and `top_p` cannot both
        # be specified for this model" (verified 2026-08-14). One unmatched axis with an API-level
        # reason is reportable; three unmatched axes with no control are not.
        "temperature": 0.7,
        "top_k": 64,
        "legacy": False,
        "instrument_scope": "fielded_survey",
        "frozen": False,
    },
    # The two cue ablations, RE-CUT on the survey-faithful instrument. Configured 2026-08-20 and
    # explicitly authorized by the author on 2026-09-12 for one complete run each.
    #
    # WHY THEY EXIST. The Discussion figure's three panels are gemma_noperp_nothink /
    # gemma_noflood_nothink / nothink, all elicited on the 24 items the HUMAN CFA left standing.
    # Handing the model the human's surviving items is the circularity the per-source design was
    # built to remove, and the Results section now rejects it outright -- so the Discussion rests on
    # a design its own paper argues against, and the figure's reference panel is no longer the arm
    # Fig. 7 draws. Same model, same prompt, same everything except the instrument, which is the
    # one thing that must not differ.
    #
    # HOW THEY MUST BE SCORED, and this is the part that will bite. Every other full_instrument arm
    # is scored on the set its OWN CFA retains, resolved automatically by
    # stats_providers._arm_item_set. That is wrong here and the default will do it anyway. An
    # ablation compares panels: if each panel carries its own retained set, a difference between
    # panels is a cue effect confounded with an item-set effect, and the figure stops answering its
    # question. All three panels must be scored on ONE fixed set -- gemma_survey's retained 23, the
    # measurement model this model produces under the intact protocol -- passed explicitly by the
    # figure builder.
    #
    # The no_persona arm cannot be purified at all, which is worth knowing before someone tries.
    # On the 24-item cut, 6 of its 24 items took a single value across all 937 households and its
    # own CFA fails with "Eigenvalues did not converge": strip the household attributes and the
    # generated responses carry too little variance to estimate a measurement model. That is a
    # result for Sec 5.1, not only a technical note.
    #
    # COST, measured off gemma_survey's usage record rather than estimated: 6,437 calls and 6.35 h
    # of wall clock per run. One run each, which is what the figure reports and what its caption
    # already claims, is ~13 h for both. Ten runs each would be ~5.3 days and buys an across-run
    # band the Discussion does not report.
    "gemma_context_only": {
        "checkpoint": "outputs/full37_ablations/gemma_noperp/llm_checkpoint_gemma_noperp_full37_itemwise_nothink_fullscale.jsonl",
        "runavg_csv": "outputs/full37_ablations/gemma_noperp/llm_sem_data_gemma_noperp_full37_itemwise_nothink_fullscale.csv",
        "singlerun_csv": "outputs/full37_ablations/gemma_noperp/single_run/llm_sem_data_gemma_noperp_full37.csv",
        "singlerun_tag": "gemmanoperpf37",
        "usage_json": "outputs/full37_ablations/gemma_noperp/usage_gemma_noperp_full37_itemwise_nothink_fullscale.json",
        "run_meta_dir": "outputs/full37_ablations/gemma_noperp/run_meta",
        # Identical to gemma_survey below the persona, so the panel difference is the cue.
        "full_instrument": True,
        "prompt_variant": "itemwise_nothink_fullscale",
        "run_major": True,
        "num_predict": 256,
        "item_text": "administered",
        "ablation": "no_persona",
        "frozen": False,
    },
    "gemma_partial_profile": {
        "checkpoint": "outputs/full37_ablations/gemma_noflood/llm_checkpoint_gemma_noflood_full37_itemwise_nothink_fullscale.jsonl",
        "runavg_csv": "outputs/full37_ablations/gemma_noflood/llm_sem_data_gemma_noflood_full37_itemwise_nothink_fullscale.csv",
        "singlerun_csv": "outputs/full37_ablations/gemma_noflood/single_run/llm_sem_data_gemma_noflood_full37.csv",
        "singlerun_tag": "gemmanofloodf37",
        "usage_json": "outputs/full37_ablations/gemma_noflood/usage_gemma_noflood_full37_itemwise_nothink_fullscale.json",
        "run_meta_dir": "outputs/full37_ablations/gemma_noflood/run_meta",
        "full_instrument": True,
        "prompt_variant": "itemwise_nothink_fullscale",
        "run_major": True,
        "num_predict": 256,
        "item_text": "administered",
        "ablation": "no_flood",
        "frozen": False,
    },
}
