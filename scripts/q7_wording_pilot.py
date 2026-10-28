"""Paired, resumable Gemma pilot for the survey-Q7 persona interpretation.

This is a sensitivity diagnostic, not a replacement for either full-37 arm. It
asks only the threat-perception block and flood-insurance item. Each selected
survey row receives both wordings; everything else in the prompt is identical.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import random
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from floodllm import config
from floodllm.backends import OllamaBackend
from floodllm.elicit import call_llm
from floodllm.parsing import parse_rating_response
from floodllm.personas import _sentence_sfha, build_profile, load_survey
from floodllm.prompts import (
    build_adaptation_prompt,
    build_measurement_prompt,
    build_persona_prompt,
    parse_adaptation_response,
)


OUT = ROOT / "outputs" / "q7_wording_pilot_20260928"
MODEL = "gemma4:12b"
MODEL_ID = "4eb23ef187e2"  # Verified by `ollama list` on 2026-09-28.
VARIANT = "itemwise_nothink_fullscale"
N_PER_STRATUM = 2
REPEATS = (1, 2)
MEASURES = ("TP", "FI")
CONDITIONS = ("current", "survey_faithful")
Q7_WORDING = {
    "1": "You reported that you know whether your property is in a Special Flood Hazard Area or flood-prone area.",
    "2": "You reported that you do not know whether your property is in a Special Flood Hazard Area or flood-prone area.",
}


def _digest(value: str) -> str:
    return sha256(value.encode("utf-8")).hexdigest()


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def select_rows(survey):
    """Two random rows per MG/NMG × Q7 × prior-flood-experience cell."""
    chosen = []
    for group in ("MG", "NMG"):
        for q7 in ("1", "2"):
            for fe in ("1", "2"):
                rows = survey.index[
                    (survey["_group"] == group)
                    & (survey["Q7"] == q7)
                    & (survey[config.FE_COLUMN] == fe)
                ].tolist()
                if len(rows) < N_PER_STRATUM:
                    raise ValueError(f"too few profiles for {group}/{q7}/{fe}: {len(rows)}")
                chosen.extend(random.Random(f"q7-pilot-20260928:{group}:{q7}:{fe}").sample(
                    rows, N_PER_STRATUM
                ))
    if len(set(chosen)) != 8 * N_PER_STRATUM:
        raise AssertionError("sample rows are not unique")
    return chosen


def make_tasks(chosen):
    rng = random.Random(20260928)
    tasks = []
    for repeat in REPEATS:
        rows = chosen.copy()
        rng.shuffle(rows)
        for row_index in rows:
            for measure in MEASURES:
                conditions = list(CONDITIONS)
                rng.shuffle(conditions)
                for condition in conditions:
                    tasks.append((row_index, repeat, measure, condition))
    return tasks


def make_prompt(row, row_index, measure, condition):
    profile = build_profile(row, row["_group"], row_index)
    old = _sentence_sfha(row)
    q7 = str(row["Q7"])
    if old is None or q7 not in Q7_WORDING or profile.persona_lines.count(old) != 1:
        raise ValueError(f"Q7 mapping is not unambiguous at row {row_index}")
    if condition == "survey_faithful":
        profile = replace(
            profile,
            persona_lines=[Q7_WORDING[q7] if line == old else line
                           for line in profile.persona_lines],
        )
    persona = build_persona_prompt(profile)
    if measure == "TP":
        item_text = config.administered_item_text()
        columns = config.CONSTRUCT_ITEMS_FULL["TP"]
        items = [(column, item_text[column]) for column in columns]
        prompt = build_measurement_prompt(persona, items, variant=VARIANT, construct="TP")
    elif measure == "FI":
        columns = None
        prompt = build_adaptation_prompt(persona, "FI")
    else:
        raise ValueError(f"unsupported measure: {measure}")
    return prompt, columns, old, Q7_WORDING[q7]


def protocol(survey, chosen):
    source = Path(config.SURVEY_CSV)
    data = {
        "schema": 1,
        "purpose": "paired descriptive Q7 persona wording sensitivity, not a full-37 run",
        "survey_sha256": sha256(source.read_bytes()).hexdigest(),
        "selected_source_rows": chosen,
        "strata": "MG/NMG x Q7=1/2 x Q14=1/2, two randomly selected per cell",
        "model": MODEL,
        "model_id": MODEL_ID,
        "options": {"temperature": 0.7, "top_k": 64, "top_p": 0.95,
                    "num_predict": 256, "thinking": "disabled"},
        "prompt_variant": VARIANT,
        "repeats": list(REPEATS),
        "measures": list(MEASURES),
        "conditions": list(CONDITIONS),
        "q7_survey_faithful_wording": Q7_WORDING,
        "planned_calls_before_parse_retries": len(make_tasks(chosen)),
    }
    data["protocol_sha256"] = _digest(_json(data))
    return data


def load_existing(path, valid_keys):
    records = {}
    if path.exists():
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            record = json.loads(line)
            key = record["key"]
            if key not in valid_keys or key in records:
                raise ValueError(f"unexpected or duplicate checkpoint key at line {line_number}: {key}")
            records[key] = record
    if any(not record["parse_success"] for record in records.values()):
        raise ValueError("checkpoint contains a parse failure; inspect it before resuming")
    return records


def _interval(values, seed):
    rng = random.Random(seed)
    boot = [statistics.mean(rng.choices(values, k=len(values))) for _ in range(4000)]
    boot.sort()
    return [boot[100], boot[3899]]


def summarize(records, tasks, survey, chosen):
    if len(records) != len(tasks):
        raise ValueError(f"incomplete pilot: {len(records)}/{len(tasks)} records")
    result = {"n_profiles": len(chosen), "n_records": len(records), "measures": {}}
    for measure in MEASURES:
        per_profile = []
        for row_index in chosen:
            cell = {}
            for condition in CONDITIONS:
                vals = [records[f"{row_index}:{repeat}:{measure}:{condition}"]["score"]
                        for repeat in REPEATS]
                cell[condition] = statistics.mean(vals)
                cell[f"{condition}_repeat_abs_difference"] = abs(vals[0] - vals[1])
            cell["source_row"] = row_index
            cell["q7"] = str(survey.loc[row_index, "Q7"])
            cell["group"] = str(survey.loc[row_index, "_group"])
            cell["delta"] = cell["survey_faithful"] - cell["current"]
            per_profile.append(cell)
        deltas = [entry["delta"] for entry in per_profile]
        item = {
            "current_mean": statistics.mean(p["current"] for p in per_profile),
            "survey_faithful_mean": statistics.mean(p["survey_faithful"] for p in per_profile),
            "current_sd_across_profiles": statistics.stdev(p["current"] for p in per_profile),
            "survey_faithful_sd_across_profiles": statistics.stdev(
                p["survey_faithful"] for p in per_profile),
            "paired_mean_delta": statistics.mean(deltas),
            "paired_mean_delta_bootstrap_95pct_interval": _interval(deltas, 20260928),
            "median_absolute_paired_delta": statistics.median(abs(d) for d in deltas),
            "max_absolute_paired_delta": max(abs(d) for d in deltas),
            "fraction_profiles_with_nonzero_delta": sum(d != 0 for d in deltas) / len(deltas),
            "mean_within_condition_repeat_abs_difference": statistics.mean(
                p[f"{condition}_repeat_abs_difference"]
                for p in per_profile for condition in CONDITIONS),
            "paired_mean_delta_by_q7": {
                q7: statistics.mean(p["delta"] for p in per_profile if p["q7"] == q7)
                for q7 in ("1", "2")
            },
            "paired_mean_delta_by_group": {
                group: statistics.mean(p["delta"] for p in per_profile if p["group"] == group)
                for group in ("MG", "NMG")
            },
        }
        result["measures"][measure] = item
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="call local Ollama; default is dry-run")
    parser.add_argument("--max-new-records", type=int, default=None,
                        help="bounded smoke pass; resume later with --run")
    args = parser.parse_args()
    survey = load_survey()
    chosen = select_rows(survey)
    tasks = make_tasks(chosen)
    expected = protocol(survey, chosen)
    print(_json({"protocol_sha256": expected["protocol_sha256"],
                 "selected_profiles": len(chosen), "planned_calls": len(tasks),
                 "strata": expected["strata"], "model": MODEL}))

    for row_index in chosen:
        row = survey.loc[row_index]
        for measure in MEASURES:
            current, _, old, new = make_prompt(row, row_index, measure, "current")
            corrected, _, _, _ = make_prompt(row, row_index, measure, "survey_faithful")
            if current.count(old) != 1 or corrected != current.replace(old, new, 1):
                raise AssertionError("prompts differ beyond the Q7 sentence")
    if not args.run:
        print("DRY_RUN_ONLY_NO_MODEL_CALLS")
        return

    OUT.mkdir(parents=True, exist_ok=True)
    metadata_path = OUT / "protocol.json"
    if metadata_path.exists():
        saved = json.loads(metadata_path.read_text(encoding="utf-8"))
        if saved != expected:
            raise ValueError("existing protocol differs; refusing to mix pilot records")
    else:
        metadata_path.write_text(json.dumps(expected, indent=2, ensure_ascii=False), encoding="utf-8")

    keys = {f"{row_index}:{repeat}:{measure}:{condition}"
            for row_index, repeat, measure, condition in tasks}
    checkpoint = OUT / "responses.jsonl"
    records = load_existing(checkpoint, keys)
    backend = OllamaBackend(MODEL, temperature=0.7, top_p=0.95, top_k=64,
                            num_predict=256, thinking="disabled")
    new_count = 0
    with checkpoint.open("a", encoding="utf-8") as handle:
        for row_index, repeat, measure, condition in tasks:
            key = f"{row_index}:{repeat}:{measure}:{condition}"
            if key in records:
                continue
            row = survey.loc[row_index]
            prompt, columns, _, _ = make_prompt(row, row_index, measure, condition)
            rating = None
            raw = ""
            for attempt in range(1, config.MAX_RETRIES + 1):
                raw = call_llm(backend, prompt, label=f"Q7_PILOT_{measure}")
                if measure == "TP":
                    ratings, _, ok = parse_rating_response(raw, columns)
                    rating = statistics.mean(ratings.values()) if ok else None
                else:
                    value = parse_adaptation_response(raw)
                    ratings = {"FI": value} if value is not None else {}
                    rating = value
                if rating is not None:
                    break
            record = {
                "key": key, "source_row": row_index, "group": row["_group"],
                "q7": str(row["Q7"]), "fe": str(row[config.FE_COLUMN]),
                "repeat": repeat, "measure": measure, "condition": condition,
                "prompt_sha256": _digest(prompt), "attempts": attempt,
                "parse_success": rating is not None, "ratings": ratings,
                "score": rating, "raw_output": raw,
            }
            handle.write(_json(record) + "\n")
            handle.flush()
            records[key] = record
            new_count += 1
            print(f"{len(records)}/{len(tasks)} {key} parsed={record['parse_success']}", flush=True)
            if rating is None:
                raise RuntimeError(f"parse exhausted for {key}; inspect checkpoint")
            if args.max_new_records is not None and new_count >= args.max_new_records:
                print("BOUNDED_STOP; resume with --run")
                return
    summary = summarize(records, tasks, survey, chosen)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("COMPLETE_PAIRED_DESCRIPTIVE_PILOT_NOT_EQUIVALENCE_TEST")


if __name__ == "__main__":
    main()
