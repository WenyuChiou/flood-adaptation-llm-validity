"""Read-only dry run for the three configured, unexecuted full-37 arms.

This script constructs and parses representative prompts in memory. It never
instantiates a model backend and never creates a checkpoint or output directory.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from floodllm import config, paths
from floodllm.datasets import build_survey_dataset
from floodllm.parsing import parse_rating_response
from floodllm.personas import build_profiles, load_survey
from floodllm.prompts import (
    build_adaptation_prompt,
    build_measurement_prompt,
    build_persona_prompt,
    parse_adaptation_response,
)


TARGETS = ("sonnet_full37", "gemma_noperp_full37", "gemma_noflood_full37")
RUNS = 10


def main() -> None:
    survey = load_survey()
    analysed = build_survey_dataset(grouping="mgnmg")
    full_items = config.CONSTRUCT_ITEMS_FULL
    administered = config.administered_item_text()
    assert sum(map(len, full_items.values())) == 37
    assert len(analysed) == config.ANALYSIS_N == 936
    assert analysed["group"].value_counts().to_dict() == {"NMG": 788, "MG": 148}

    reports = []
    output_values: set[str] = set()
    for arm in TARGETS:
        cfg = paths.ARMS[arm]
        assert cfg["full_instrument"] is True
        assert cfg["prompt_variant"] == "itemwise_nothink_fullscale"
        assert cfg["item_text"] == "administered"
        for key in ("checkpoint", "runavg_csv", "singlerun_csv", "usage_json", "run_meta_dir"):
            value = cfg[key]
            assert value not in output_values, f"output collision: {value}"
            output_values.add(value)
        checkpoint = paths.ROOT / cfg["checkpoint"]
        assert not checkpoint.exists(), f"unexecuted arm already has checkpoint: {checkpoint}"

        profiles = []
        for group in config.GROUPS:
            profiles.extend(build_profiles(survey, group, ablation=cfg.get("ablation")))
        assert len(profiles) == len(survey)
        assert all(profile.tenure is not None for profile in profiles)

        calls = 0
        representative = {}
        for profile in profiles:
            persona = build_persona_prompt(profile)
            for construct, columns in full_items.items():
                items = [(column, administered[column]) for column in columns]
                prompt = build_measurement_prompt(
                    persona, items, variant=cfg["prompt_variant"], construct=construct
                )
                mock = "\n".join(f"ITEM {i} | score: 3" for i in range(1, len(items) + 1))
                ratings, _reasons, ok = parse_rating_response(mock, columns)
                assert ok and len(ratings) == len(columns)
                representative.setdefault(profile.tenure, len(prompt))
                calls += 1
            for item in config.adaptation_items_for(profile.tenure):
                prompt = build_adaptation_prompt(persona, item)
                assert prompt and parse_adaptation_response("3") == 3
                calls += 1

        reports.append(
            {
                "arm": arm,
                "instrument_questions": 37,
                "elicited_profiles_per_run": len(profiles),
                "analysis_profiles_per_run": len(analysed),
                "run_ids": list(range(1, RUNS + 1)),
                "base_order_seed": 42,
                "checkpoint_records_at_10_runs": len(profiles) * RUNS,
                "analysis_records_at_10_runs": len(analysed) * RUNS,
                "planned_calls_per_run_before_retries": calls,
                "checkpoint": cfg["checkpoint"],
                "prompt_chars_by_tenure_example": representative,
                "status": "DRY_RUN_ONLY_NO_BACKEND",
            }
        )

    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
