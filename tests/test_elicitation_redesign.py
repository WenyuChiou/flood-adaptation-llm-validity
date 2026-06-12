"""Regression tests for the elicitation redesign.

Locks in the rigor fixes so they can't silently regress:
  - P0 measurement model = published CFA-purified item set (the same-model bug)
  - FE detail vs ablation columns are distinct (the Q17 collision landmine)
  - circularity remnants removed (sc_mean injection / neighborhood quality)
  - persona omits-on-NaN (never asserts a default) and never reads a construct col
  - FE is a survey pass-through value, not elicited
  - 1-to-1 sampling (one persona per respondent, no replacement)

Run:  python -m pytest tests/ -q
"""
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config                       # noqa: E402
import run_elicitation as R         # noqa: E402
from floodllm import paths as _paths  # noqa: E402


# ── P0: measurement model is the published CFA-purified set ──────────
def test_cp_purified_drops_self_efficacy():
    assert config.CONSTRUCT_ITEMS["CP"] == ["Q25_1", "Q25_2", "Q25_5", "Q25_7", "Q25_8"]
    flat = [c for items in config.CONSTRUCT_ITEMS.values() for c in items]
    for dropped in ("Q24_1", "Q24_2", "Q25_4",          # CP1,CP2 self-eff + CP5
                    "Q21_5", "Q21_6",                    # SC5,6
                    "Q21_12", "Q21_14", "Q21_15",        # PA6,8,9
                    "Q22_3", "Q22_4", "Q22_5", "Q22_6", "Q22_7"):  # TP3-7
        assert dropped not in flat, f"{dropped} must be dropped by CFA purification"


def test_purified_counts():
    counts = {k: len(v) for k, v in config.CONSTRUCT_ITEMS.items()}
    assert counts == {"SC": 4, "PA": 6, "TP": 6, "CP": 5, "SP": 3}


# ── P0: FE-detail columns and ablation columns must be distinct ──────
def test_fe_columns_correct_and_ablation_removed():
    # FE = the only factual-antecedent column set; the enrichment/permission
    # ablation arms (and their Q18-20 columns) were removed 2026-06-11.
    fe = {config.FE_COLUMN, config.FE_RECENCY_COL, config.FE_DAMAGE_COL,
          config.FE_FREQUENCY_COL}
    assert config.FE_COLUMN == "Q14" and config.FE_FREQUENCY_COL == "Q17"
    assert len(fe) == 4
    for dead in ("GOV_ASSIST_COL", "PAST_ACTIONS_COL", "NEIGHBOR_INFLUENCE_COL"):
        assert not hasattr(config, dead), f"removed ablation col {dead} leaked back"


def test_circularity_remnants_removed():
    assert not hasattr(config, "SC_DESC_ITEMS")
    assert not hasattr(R, "derive_neighborhood_description")
    assert not hasattr(R, "_sc_mean")
    assert not hasattr(R, "build_flood_experience_prompt")
    assert config.YESNO_NO == 2


# ── persona builder: structural-only, omit-on-NaN, FE pass-through ───
def _row(**over):
    base = {
        "Q43": "1", "Q41": "1", "Q39": "1", "Q8": "2", "Q5": "1", "Q4": "2",
        "Q6": "1", "Q7": "1", "Q10": "4", "Q13_1": "2", "Q13_2": "1",
        "Q13_3": "2", "Q9": "2", "Q11": "2",
        "Q14": "1", "Q15": "2", "Q16": "1", "Q16_1_TEXT": "2021", "Q17": "3",
    }
    for construct_col in ("Q21_1", "Q21_7", "Q22_1", "Q24_1", "Q25_1", "Q25_3"):
        base[construct_col] = "5"     # sentinel construct ratings — must NOT leak
    base.update(over)
    s = pd.Series(base)
    s.name = 0
    return s


def test_persona_is_structural_only():
    text = R.build_persona_prompt(R.build_profile(_row(), "MG", 0)).lower()
    for leak in ("neighbor", "social capital", "place attachment", "trust"):
        assert leak not in text, f"persona leaks a measured construct: {leak!r}"
    assert "income before tax" in text          # structural fact present
    assert "passaic river basin" in text


def test_nan_omits_sentence_not_default():
    text = R.build_persona_prompt(R.build_profile(_row(Q43=""), "MG", 0)).lower()
    assert "income before tax" not in text      # omitted entirely
    assert "unknown" not in text                 # never asserts a default


def test_fe_coding_q14_eq_2_is_flooded():
    # VERIFIED: Q14==2 = flooded (answered follow-ups), Q14==1 = never.
    # This is opposite to the other yes/no fields; guard against regressing it.
    assert config.FE_YES == 2
    assert R.build_profile(_row(Q14="2"), "MG", 0).fe_value == 1   # flooded
    assert R.build_profile(_row(Q14="1"), "MG", 0).fe_value == 0   # never


def test_fe_clause_branches_and_passthrough():
    flooded = R.build_fe_clause(_row(Q14="2"), True)
    never = R.build_fe_clause(_row(Q14="1"), False)
    assert "directly experienced flooding" in flooded and "2021" in flooded
    assert "never directly experienced" in never


def test_fe_not_in_elicited_constructs_loop():
    # FE must be skipped by elicitation (it is a factual antecedent).
    # build_profile carries it; CONSTRUCT_ITEMS has no "FE" key.
    assert "FE" not in config.CONSTRUCT_ITEMS
    assert "FE" in config.CONSTRUCTS            # still a SEM node


# ── 1-to-1 sampling: one persona per respondent, no replacement ──────
def test_one_to_one_no_replacement():
    df = pd.DataFrame([{**_row(), "_group": "MG"} for _ in range(5)])
    profs = R.build_profiles(df, "MG", cap=None)
    assert len(profs) == 5
    assert sorted(p.profile_id for p in profs) == [0, 1, 2, 3, 4]


def test_cap_subsets_without_exceeding():
    df = pd.DataFrame([{**_row(), "_group": "MG"} for _ in range(20)])
    profs = R.build_profiles(df, "MG", cap=8, rng=0)
    assert len(profs) == 8


# ── housing-burden three-way (the historically buggy P0-3 path) ──────
def test_housing_burden_three_way():
    omit = R.build_persona_prompt(R.build_profile(_row(Q41=""), "MG", 0)).lower()
    assert "30%" not in omit                        # NaN -> omit, never default
    no = R.build_persona_prompt(R.build_profile(_row(Q41="2"), "MG", 0)).lower()
    assert "less than 30%" in no
    yes = R.build_persona_prompt(R.build_profile(_row(Q41="1"), "MG", 0)).lower()
    assert "more than 30%" in yes


# ── per-construct pooling (P0-A: one bad construct must not drop a run) ──
def _resp(group, pid, run, fe, drop=None):
    r = R.AgentResponse(profile_id=pid, run_id=run, group=group, fe_value=fe)
    for c, cols in config.CONSTRUCT_ITEMS.items():
        r.ratings[c] = {} if c == drop else {col: 3 for col in cols}
    r.action_ratings = {a: 3 for a in config.ACTIONS}
    return r


def test_per_construct_pooling_survives_one_failed_construct():
    # run 1 has TP failed; run 2 clean -> profile KEPT, TP pooled from run 2.
    agg = R.aggregate_responses([_resp("MG", 0, 1, 1, drop="TP"),
                                 _resp("MG", 0, 2, 1)], n_runs=2)
    assert len(agg) == 1
    assert "Q22_1" in agg[0] and agg[0]["FE"] == 1.0


def test_profile_dropped_if_a_construct_never_parses():
    agg = R.aggregate_responses([_resp("MG", 0, 1, 0, drop="SP"),
                                 _resp("MG", 0, 2, 0, drop="SP")], n_runs=2)
    assert agg == []


# ── frozen-arm elicitation guard (the rail that protects the pinned data) ──
# run_experiment must refuse to elicit into a FROZEN checkpoint by BASENAME, for both
# resume (overwrite=False) and --fresh (overwrite=True). The basename match matters: the
# canonical path now lives in data/ while run_elicitation.py still builds an outputs/ literal,
# so an absolute-path compare would silently miss and a resume on a deleted original would
# restart from zero and overwrite frozen data (load_checkpoint treats missing == 'nothing done').
# Derive the frozen basenames from the registry so the test auto-covers EVERY frozen arm
# (think + nothink today, plus any future one) without hardcoding paths.
_FROZEN_BASENAMES = sorted(
    os.path.basename(a["checkpoint"]) for a in _paths.ARMS.values() if a.get("frozen"))


@pytest.mark.parametrize("frozen_base", _FROZEN_BASENAMES)
@pytest.mark.parametrize("overwrite", [False, True])
def test_run_experiment_refuses_frozen_checkpoint_by_basename(frozen_base, overwrite):
    # A re-elicitation driver builds an outputs/ literal (different dir, SAME basename as the
    # data/-canonical frozen arm). The guard must fire on the basename match, for resume + --fresh.
    outputs_literal = "outputs/" + frozen_base
    with pytest.raises(RuntimeError, match="FROZEN"):
        # survey_df/backend are unused: the guard fires before any data access.
        R.run_experiment(None, None, None, 1, checkpoint_path=outputs_literal, overwrite=overwrite)


def test_run_experiment_allows_new_tag_checkpoint():
    # A NEW tag (a future experiment) must NOT trip the frozen guard. It should get PAST the
    # guard and fail later on the dummy survey_df, i.e. with a non-FROZEN error.
    new_tag_literal = "outputs/llm_checkpoint_zzNEWTAG_itemwise.jsonl"
    with pytest.raises(Exception) as exc:
        R.run_experiment(None, None, None, 1, checkpoint_path=new_tag_literal,
                         prompt_variant="itemwise", overwrite=False)
    assert "FROZEN" not in str(exc.value)


# ── MEASUREMENT contract: itemwise 'ITEM n | [think: ...] | score: N' ──
def test_itemwise_parse_think_and_nothink():
    cols = ["a", "b", "c"]
    think = ("ITEM 1 | think: reason a | score: 4\n"
             "ITEM 2 | think: reason b | score: 2\n"
             "ITEM 3 | think: reason c | score: 5")
    r, rea, ok = R.parse_rating_response(think, cols)
    assert ok and r == {"a": 4, "b": 2, "c": 5}
    assert rea["a"] == "reason a"
    nothink = "ITEM 1 | score: 4\nITEM 2 | score: 2\nITEM 3 | score: 5"
    r2, _, ok2 = R.parse_rating_response(nothink, cols)
    assert ok2 and r2 == {"a": 4, "b": 2, "c": 5}


def test_itemwise_wrong_count_fails_no_silent_misalign():
    # 2 ITEM lines for a 3-item construct -> fail (caller retries), never partial
    _, _, ok = R.parse_rating_response("ITEM 1 | score: 4\nITEM 2 | score: 2", ["a", "b", "c"])
    assert not ok


# ── ACTION contract: comma-separated integers (_parse_csv_ratings) ──
def test_action_csv_parse_happy():
    cols = ["do_nothing", "insurance", "elevation", "elevation_plus_insurance", "relocation"]
    ratings, ok = R._parse_csv_ratings("1,5,2,3,4", cols)
    assert ok and ratings == dict(zip(cols, [1, 5, 2, 3, 4]))


def test_action_csv_with_surrounding_prose():
    cols = ["a", "b", "c"]
    ratings, ok = R._parse_csv_ratings("Sure — here are my answers: 5, 4, 2.", cols)
    assert ok and ratings == {"a": 5, "b": 4, "c": 2}


def test_action_csv_wrong_count_fails():
    # 5 numbers for a 4-item set must NOT be silently truncated to the first 4
    _, ok = R._parse_csv_ratings("3,2,4,5,1", ["a", "b", "c", "d"])
    assert not ok
