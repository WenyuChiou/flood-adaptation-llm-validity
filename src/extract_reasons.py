# =============================================================
# extract_reasons.py
# Flatten the raw elicitation JSON (llm_raw_<tag>.json) into a tidy,
# long-format CSV of reason traces for qualitative coding:
#   one row per (profile, run, construct/action item) with the
#   verbatim item text, the 1-5 rating, and the LLM's reason.
#
# Usage:
#   python extract_reasons.py --raw outputs/llm_raw_gemma3-4b.json --label gemma3-4b
#   python extract_reasons.py --raw outputs/llm_raw_gemma3-4b.json --label gemma3-4b --reasons-only
# =============================================================

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root on sys.path (config / run_elicitation live there)
import os
import json
import argparse

import pandas as pd

import config

FE_TEXT = "Has your household ever directly experienced flooding?"


def _item_text(section, construct, item):
    if section == "action":
        return config.ACTION_ITEMS.get(item, "")
    if construct == "FE":
        return FE_TEXT
    return config.ITEM_TEXT.get(item, "")


def flatten(raw_path):
    with open(raw_path, "r", encoding="utf-8") as f:
        responses = json.load(f)

    rows = []
    for r in responses:
        base = {
            "profile_id": r.get("profile_id"),
            "run_id": r.get("run_id"),
            "group": r.get("group"),
            "parse_success": r.get("parse_success"),
        }
        # Construct items
        ratings = r.get("ratings", {})
        reasons = r.get("reasons", {})
        for construct, item_ratings in ratings.items():
            item_reasons = reasons.get(construct, {}) or {}
            for item, rating in item_ratings.items():
                rows.append({
                    **base,
                    "section": "construct",
                    "construct": construct,
                    "item": item,
                    "item_text": _item_text("construct", construct, item),
                    "rating": rating,
                    "reason": item_reasons.get(item, ""),
                })
        # Actions
        a_ratings = r.get("action_ratings", {})
        a_reasons = r.get("action_reasons", {})
        for action, rating in a_ratings.items():
            rows.append({
                **base,
                "section": "action",
                "construct": "ACTION",
                "item": action,
                "item_text": _item_text("action", "ACTION", action),
                "rating": rating,
                "reason": a_reasons.get(action, ""),
            })

    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description="Extract reason traces to tidy CSV")
    ap.add_argument("--raw", required=True, help="llm_raw_<tag>.json path")
    ap.add_argument("--label", default=None, help="output tag")
    ap.add_argument("--reasons-only", action="store_true",
                    help="keep only rows that actually have a reason trace")
    args = ap.parse_args()

    label = args.label or os.path.splitext(os.path.basename(args.raw))[0]
    df = flatten(args.raw)

    has_reason = df["reason"].fillna("").str.strip().astype(bool)
    print(f"flattened {len(df)} item rows from {df['profile_id'].nunique()} "
          f"profiles x {df['run_id'].nunique()} run(s); "
          f"{int(has_reason.sum())} have a reason trace "
          f"({100*has_reason.mean():.0f}%)")

    if args.reasons_only:
        df = df[has_reason].reset_index(drop=True)

    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    out = os.path.join(config.OUTPUT_DIR, f"reason_traces_{label}.csv")
    df.to_csv(out, index=False, encoding="utf-8-sig")   # utf-8-sig for Excel
    print(f"  saved -> {out}  ({len(df)} rows)")


if __name__ == "__main__":
    main()
