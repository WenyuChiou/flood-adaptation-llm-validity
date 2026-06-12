import config
import llm_backends
import run_elicitation

import floodllm.backends
import floodllm.config
import floodllm.datasets
import floodllm.elicit
import floodllm.io
import floodllm.parsing
import floodllm.personas
import floodllm.prompts


def _assert_same(left, right, names):
    for name in names:
        assert getattr(left, name) is getattr(right, name), name


def test_config_shim_reexports_same_objects():
    _assert_same(
        config,
        floodllm.config,
        [
            "CONSTRUCTS",
            "CONSTRUCT_ITEMS",
            "ITEM_TEXT",
            "DOMAIN_GLOSS",
            "ACTIONS",
            "ACTION_ITEMS",
            "GROUP_COLUMN",
            "MG_VALUE",
            "GROUPS",
            "SURVEY_CSV",
            "OUTPUT_DIR",
            "N_RUNS",
            "SMOKE_N_PROFILES",
            "SMOKE_N_RUNS",
            "MAX_RETRIES",
            "NUM_PREDICT",
            "TEMPERATURE",
            "INCOME_LABELS",
            "AGE_LABELS",
            "tenure_group",
        ],
    )


def test_llm_backends_shim_reexports_same_objects():
    _assert_same(
        llm_backends,
        floodllm.backends,
        [
            "get_backend",
            "LLMCallError",
            "MockBackend",
            "OllamaBackend",
            "AnthropicBackend",
            "_JSON_SYSTEM",
            "_PERSONA_SEP",
            "_PRICING",
            "_load_api_key",
            "_supports_sampling",
        ],
    )


def test_run_elicitation_shim_reexports_same_persona_prompt_and_parser_objects():
    _assert_same(
        run_elicitation,
        floodllm.personas,
        [
            "Profile",
            "load_survey",
            "build_profile",
            "build_profiles",
            "build_fe_clause",
            "_to_int",
            "_label",
            "_household_size_label",
            "_sanitize_year",
            "_PERSONA_SENTENCE_BUILDERS",
        ],
    )
    _assert_same(
        run_elicitation,
        floodllm.prompts,
        [
            "build_persona_prompt",
            "build_measurement_prompt",
            "build_action_prompt",
            "INCLUDE_REASONS",
            "REASON_SAMPLE",
            "_want_reasons",
        ],
    )
    _assert_same(
        run_elicitation,
        floodllm.parsing,
        [
            "extract_json_block",
            "parse_rating_response",
            "_parse_csv_ratings",
            "_parse_itemwise_ratings",
        ],
    )


def test_run_elicitation_shim_reexports_same_runtime_io_and_dataset_objects():
    _assert_same(
        run_elicitation,
        floodllm.elicit,
        [
            "AgentResponse",
            "call_llm",
            "elicit_one_run",
            "run_experiment",
            "_print_usage",
            "_probe",
        ],
    )
    _assert_same(
        run_elicitation,
        floodllm.io,
        [
            "load_checkpoint",
            "_append_checkpoint",
        ],
    )
    _assert_same(
        run_elicitation,
        floodllm.datasets,
        [
            "aggregate_responses",
            "prepare_sem_dataset",
            "_all_item_columns",
        ],
    )
