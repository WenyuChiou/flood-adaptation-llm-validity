# =============================================================
# run_elicitation.py
# Section 3.3 — LLM Agent Behavioral Elicitation (implementation).
#
# Mirrors the pseudocode modules 1-6, adapted to the real survey
# columns in processed_data_value_EY.csv. Backend = local Ollama
# (Gemma 3) with an offline mock for testing.
#
# Usage:
#   python run_elicitation.py --mock --smoke      # offline pipeline test
#   python run_elicitation.py --smoke             # tiny real Gemma run
#   python run_elicitation.py --full              # full 200x5 study
#   python run_elicitation.py --full --model gemma3:27b
# =============================================================

import os
import re
import json
import random
import argparse
from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd

import config
from llm_backends import get_backend, LLMCallError


# =============================================================
# DATA STRUCTURES
# =============================================================
@dataclass
class Profile:
    group: str
    profile_id: int
    source_row: int
    fe_value: int                # 0/1 survey flood-experience (SEM node; pass-through)
    persona_lines: list          # NaN-aware structural sentences (baseline persona body)
    # NOTE: no sc_mean / neighborhood social-quality / construct scores — those
    # are the circularity bug. SC/PA/TP/CP/SP are elicited, never injected.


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


# =============================================================
# Small helpers for safe label lookup / numeric coercion
# =============================================================
def _to_int(x):
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return None


def _label(mapping, value, default="unknown"):
    return mapping.get(_to_int(value), default)


def _household_size_label(v):
    n = _to_int(v)
    if n is None:
        return "an unknown number of"
    return "8 or more" if n >= 8 else str(n)


# =============================================================
# MODULE 1 — PROFILE CONSTRUCTION
# =============================================================
def load_survey(path=config.SURVEY_CSV):
    """Load the survey CSV and drop the Qualtrics label row (row 0)."""
    df = pd.read_csv(path, dtype=str)
    df = df.iloc[1:].reset_index(drop=True)      # first data row is text labels
    grp = pd.to_numeric(df[config.GROUP_COLUMN], errors="coerce")
    fe = pd.to_numeric(df[config.FE_COLUMN], errors="coerce")
    # GROUP and FE are load-bearing SEM nodes. A missing value must FAIL LOUD,
    # never be silently coerced to NMG / never-flooded (that would mislabel the
    # MG/NMG contrast and the FE->TP path — the study's primary outputs).
    bad_grp, bad_fe = int(grp.isna().sum()), int(fe.isna().sum())
    if bad_grp or bad_fe:
        raise ValueError(
            f"{bad_grp} rows missing {config.GROUP_COLUMN} (MG/NMG) and {bad_fe} "
            f"rows missing {config.FE_COLUMN} (flood experience). Resolve these "
            f"before elicitation — they are SEM nodes and must not be defaulted.")
    df["_group"] = np.where(grp == config.MG_VALUE, "MG", "NMG")
    return df


# ── NaN-aware structural-fact sentence builders ──────────────
# Each returns one plain-language sentence from a FACTUAL/structural survey
# column, or None if the value is missing — the persona then OMITS the
# sentence rather than asserting a default. NONE of these may read a
# measured-construct column (Q21_*/Q22_*/Q24_*/Q25_*); that is the
# circularity bug this redesign removes.
def _sentence_income(row):
    lab = _label(config.INCOME_LABELS, row.get("Q43"), default=None)
    return f"Your annual household income before tax is {lab}." if lab else None


def _sentence_housing_burden(row):
    v = _to_int(row.get("Q41"))
    if v == config.YESNO_YES:
        return ("More than 30% of your household income goes to rent, mortgage, "
                "and other housing costs.")
    if v == config.YESNO_NO:
        return "Housing costs take up less than 30% of your household income."
    return None


def _sentence_employment(row):
    lab = _label(config.EMPLOYMENT_LABELS, row.get("Q39"), default=None)
    return f"You are {lab}." if lab else None


def _sentence_vehicle(row):
    v = _to_int(row.get("Q8"))
    if v == config.YESNO_YES:
        return "Your household owns a vehicle."
    if v == config.YESNO_NO:
        return "Your household does not own a vehicle."
    return None


def _sentence_housing(row):
    tenure = _label(config.TENURE_LABELS, row.get("Q5"), default=None)
    dwelling = _label(config.DWELLING_LABELS, row.get("Q4"), default=None)
    if tenure and dwelling:
        return f"You are a {tenure} living in a {dwelling}."
    if dwelling:
        return f"You live in a {dwelling}."
    if tenure:
        return f"You are a {tenure}."
    return None


def _sentence_construction(row):
    lab = config.CONSTRUCTION_YEAR_LABELS.get(_to_int(row.get("Q6")))   # 7="not sure"->None
    return f"Your home was built {lab}." if lab else None


def _sentence_sfha(row):
    v = _to_int(row.get("Q7"))
    if v == config.YESNO_YES:
        return ("Your property is in a federally designated flood-prone area "
                "(Special Flood Hazard Area).")
    if v == config.YESNO_NO:
        return "Your property is not in a designated flood-prone area."
    return None


def _sentence_household(row):
    n = _to_int(row.get("Q10"))
    if n is None:
        return None
    lab = _household_size_label(row.get("Q10"))
    noun = "person" if lab == "1" else "people"
    return f"{lab} {noun} live in your household."


def _sentence_dependents(row):
    parts = []
    if _to_int(row.get("Q13_1")) == config.YESNO_YES:
        parts.append("a child under 6")
    if _to_int(row.get("Q13_2")) == config.YESNO_YES:
        parts.append("a school-age child (6 to 18)")
    if _to_int(row.get("Q13_3")) == config.YESNO_YES:
        parts.append("an adult over 65")
    return ("Your household includes " + ", ".join(parts) + ".") if parts else None


def _sentence_disability(row):
    if _to_int(row.get("Q9")) == config.YESNO_YES:
        return ("A member of your household has a physical challenge (for example "
                "in vision, mobility, hearing, or cognition).")
    return None


def _sentence_years(row):
    lab = _label(config.YEARS_RESIDENCE_LABELS, row.get("Q11"), default=None)
    return f"You have lived at this address for {lab}." if lab else None


def _sanitize_year(text):
    """Pull a 4-digit year from free-text Q16_1_TEXT, else None."""
    t = str(text or "").strip()
    if not t or t.lower() in ("none", "nan", "n/a", "na", "0"):
        return None
    m = re.search(r"(?:19|20)\d{2}", t)
    return m.group(0) if m else None


def build_fe_clause(row, flooded):
    """Graded, FACTUAL flood-history narrative (never dramatized; the agent's
    inference from it is what we measure). NaN-aware; No-branches are == NO."""
    if not flooded:
        return ("Your household has never directly experienced a flood at your "
                "current address.")
    parts = ["Your household has directly experienced flooding at your current "
             "address."]
    rec = _to_int(row.get(config.FE_RECENCY_COL))
    rec_lab = config.FLOOD_RECENCY_LABELS.get(rec)
    if rec_lab and rec != 7:
        parts.append(f"The most recent flooding was {rec_lab}.")
    dmg = _to_int(row.get(config.FE_DAMAGE_COL))
    if dmg == config.YESNO_YES:
        yr = _sanitize_year(row.get(config.FE_DAMAGE_YEAR))
        parts.append("Your household experienced financial loss from flooding"
                     + (f", in the year {yr}." if yr else "."))
    elif dmg == config.YESNO_NO:
        parts.append("Your household did not experience financial loss from it.")
    freq_lab = config.FLOOD_FREQUENCY_LABELS.get(_to_int(row.get(config.FE_FREQUENCY_COL)))
    if freq_lab:
        parts.append("Over the past ten years your household has been personally "
                     f"affected by flooding {freq_lab}.")
    return " ".join(parts)


# Ordered structural-fact builders (economic -> housing -> household).
_PERSONA_SENTENCE_BUILDERS = [
    _sentence_income, _sentence_housing_burden, _sentence_employment,
    _sentence_vehicle, _sentence_housing, _sentence_construction,
    _sentence_sfha, _sentence_household, _sentence_dependents,
    _sentence_disability, _sentence_years,
]


def build_profile(row, group, profile_id):
    """One persona from FACTUAL/structural columns only (no construct scores).
    flood_experience is a survey pass-through value (SEM node), not elicited."""
    flooded = _to_int(row.get(config.FE_COLUMN)) == config.FE_YES   # Q14==2 (verified)
    lines = [s for b in _PERSONA_SENTENCE_BUILDERS for s in (b(row),) if s]
    lines.append(build_fe_clause(row, flooded))
    return Profile(group=group, profile_id=profile_id, source_row=int(row.name),
                   fe_value=1 if flooded else 0, persona_lines=lines)


def build_enrichment_lines(row):
    """Non-circular STRUCTURAL enrichment for the 'enriched' prompt arm.

    Adds factual context + EXPLICIT ABSENCES ("what this household is NOT" — the
    llm-aimh lever that cut bias 61%) drawn ONLY from held-out structural columns
    (government assistance, prior protective actions, flood-experience detail).
    NEVER touches the measured constructs (SC/PA/TP/CP/SP), so it stays
    de-circularized. The baseline persona omits absences (NaN-aware), so these
    sentences are genuinely additive differentiation, not a restatement."""
    yes = getattr(config, "YESNO_YES", 1)
    no = getattr(config, "YESNO_NO", 2)
    lines = []
    gov = _to_int(row.get(config.GOV_ASSIST_COL))
    if gov == yes:
        lines.append("has previously received government assistance related to flooding.")
    elif gov == no:
        lines.append("has never received any government assistance related to flooding.")
    past = _to_int(row.get(config.PAST_ACTIONS_COL))
    if past == yes:
        lines.append("has taken flood-protection actions in the past.")
    elif past == no:
        lines.append("has taken no flood-protection actions in the past.")
    flooded = _to_int(row.get(config.FE_COLUMN)) == config.FE_YES
    if not flooded:
        lines.append("has never personally experienced a flood at this home.")
    else:
        dmg = _to_int(row.get(config.FE_DAMAGE_COL))
        if dmg == no:
            lines.append("experienced flooding but suffered no major financial loss.")
        elif dmg == yes:
            lines.append("experienced flooding and suffered financial loss.")
    return lines


def build_profiles(survey_df, group, cap=None, rng=None):
    """ONE persona per real respondent (1-to-1, no replacement). If `cap` is set
    (pilot subset), take an FE-stratified sample of ~cap rows WITHOUT replacement
    so the flooded / never-flooded mix matches the group (needed to read FE->TP).
    `cap=None` => use every respondent in the group (full 1-to-1)."""
    group_data = survey_df[survey_df["_group"] == group]
    if len(group_data) == 0:
        raise ValueError(f"No survey rows for group {group}")
    if cap is not None and cap < len(group_data):
        is_flood = (pd.to_numeric(group_data[config.FE_COLUMN], errors="coerce")
                    == config.FE_YES)            # Q14==2 = flooded (verified)
        flooded, unflooded = group_data[is_flood], group_data[~is_flood]
        n_f = int(round(cap * len(flooded) / len(group_data))) if len(flooded) else 0
        n_f = min(max(n_f, 1) if len(flooded) else 0, len(flooded))
        n_u = min(cap - n_f, len(unflooded))
        if n_f + n_u < cap:              # a stratum too small to fill the cap
            print(f"  [warn] {group}: FE-stratified cap target {cap} but only "
                  f"{n_f + n_u} available (flooded={n_f}, unflooded={n_u})")
        group_data = pd.concat([
            flooded.sample(n=n_f, random_state=rng) if n_f else flooded.iloc[0:0],
            unflooded.sample(n=n_u, random_state=rng) if n_u else unflooded.iloc[0:0],
        ])
    return [build_profile(row, group, i)
            for i, (_, row) in enumerate(group_data.iterrows())]


# =============================================================
# MODULE 2 — PROMPT CONSTRUCTION
# =============================================================
def build_persona_prompt(profile, extra_lines=None, permission=False):
    """Assemble the persona from the pre-rendered NaN-aware structural sentences.
    `extra_lines` (optional) appends enrichment sentences (the 'enriched' arm).
    `permission` (optional) adds an anti-modal framing line (the 'permission' arm)
    that licenses persona-specific, non-typical answers — a prompt lever tested
    for whether it raises between-household SD (reduces variance compression)."""
    lines = list(profile.persona_lines)
    if extra_lines:
        lines.extend(extra_lines)
    body = "\n".join(f"- {ln}" for ln in lines)
    perm = ("\nHouseholds in the PRB differ a great deal in how they see these "
            "issues. Answer as THIS specific household — give honest answers that "
            "fit its own situation, even when they differ from what a typical "
            "person would say.\n" if permission else "")
    return f"""
You are a household living in the Passaic River Basin (PRB), which spans
parts of New Jersey and New York. The PRB has experienced repeated major
flooding, including Hurricane Irene in 2011 and Hurricane Ida in 2021.

Your household:
{body}
{perm}
Please respond to the questions below as this household, using your
household's specific situation to inform your answers.
""".strip()


# Reason handling. In full mode every call asks for a reason. In --brief
# mode calls ask for ratings only (~3x faster). REASON_SAMPLE lets a brief
# run still capture reason traces for a random fraction of calls, so you
# keep a representative sample for qualitative analysis without paying the
# cost on every item block.
INCLUDE_REASONS = True          # default for full mode
REASON_SAMPLE = 0.0             # P(include reasons) for brief-mode calls
_reason_rng = random.Random(0)  # reseeded from --seed in main()


def _want_reasons():
    if INCLUDE_REASONS:
        return True
    return _reason_rng.random() < REASON_SAMPLE


def build_measurement_prompt(persona_prompt, items, variant="baseline", construct=None):
    """items: ordered list of (column, text). Returns the construct prompt.

    Output contract = comma-separated integers (mirrors the llm-aimh "suicide"
    template). Far more robust across models than JSON — no brace/quote/nesting
    failure modes — which removes the format-compliance confound from
    cross-model comparison (a thinking model that mangles JSON is no longer
    mis-scored as a task failure). `include_reasons` is accepted for call-site
    compatibility but IGNORED: the CSV contract carries ratings only.
    """
    item_block = ""
    for idx, (_col, text) in enumerate(items, start=1):
        item_block += f'\n{idx}. "{text}"'
    n = len(items)
    _ex = [3, 1, 5, 2, 4]
    example = ",".join(str(_ex[i % len(_ex)]) for i in range(n))
    # ── SD-recovery prompt levers (all non-circular; all keep the SAME final
    #    comma-separated answer line so the parser is unchanged). Return early. ──
    v = variant or "baseline"
    if "wagf" in v:
        scale = ("### RATING SCALE - use EXACTLY one code per statement:\n"
                 "SD = Strongly Disagree | D = Disagree | N = Neutral | A = Agree | SA = Strongly Agree")
        final = (f"Reply with ONLY {n} codes (each one of SD, D, N, A, SA), one per "
                 f"statement, in the same order, separated by commas, and nothing else.")
        return f"{persona_prompt}\n\n---\n\n{scale}\n\nRate each statement below:\n{item_block}\n\n{final}".strip()
    if any(k in v for k in ("verbalized", "rationale", "polarity")):
        scale = ("Based on your household situation above, rate each statement below "
                 "on a scale from 1 to 5 (1=Strongly Disagree, 2=Disagree, 3=Neutral, "
                 "4=Agree, 5=Strongly Agree):")
        final = (f"reply with ONLY {n} numbers from 1 to 5, one per statement, in the "
                 f"same order, separated by commas, and nothing after. ")
        if "verbalized" in v:
            extra = ("For each statement, this household's rating is uncertain. First, for "
                     "each statement list the two or three most plausible ratings (1-5) with "
                     "a rough probability for each, written as decimals with a leading 0. "
                     "(e.g. 0.5, 0.3, 0.2) summing to about 1. Then, on a NEW FINAL LINE, "
                     f"{final}")
        elif "rationale" in v:
            gloss = config.DOMAIN_GLOSS.get(construct, "its situation")
            extra = ("First, in ONE sentence, describe how this household's own circumstances "
                     "(its finances, housing, time in the area, and flood history) shape the "
                     f"way it thinks about {gloss}. Do not restate the statements. Then on a "
                     f"NEW FINAL LINE, {final}")
        else:  # polarity
            extra = ("Read the direction of each statement and answer so your ratings are "
                     "internally consistent for THIS household, even if some are high and "
                     f"some are low. Do not simply agree with every statement. Then {final}")
        return f"{persona_prompt}\n\n---\n\n{scale}\n{item_block}\n\n{extra}".strip()

    if "itemwise" in v:
        gloss = config.DOMAIN_GLOSS.get(construct, "its situation")
        lines = "".join(f'\n{i}) "{t}"' for i, (_c, t) in enumerate(items, start=1))
        return (
            f"{persona_prompt}\n\n---\n\n"
            f"The following {n} statements are about {gloss}. (This says WHAT they are "
            f"about; it does NOT suggest how to answer.)\n\n"
            f"Answer AS this household. For EACH statement, first THINK in one sentence: "
            f"reason about how YOUR specific situation leads you to see this statement. Do "
            f"NOT merely list your circumstances -- explain the inference. Then give your rating.\n\n"
            f"Output ONE line per statement, EXACTLY this (use no '|' character and do NOT write the word 'score' inside your reasoning):\n"
            f"ITEM <number> | think: <your one-sentence first-person reasoning> | score: "
            f"<integer 1-5; 1=Strongly Disagree, 5=Strongly Agree>\n\n"
            f"Statements:{lines}\n\n"
            f"Output exactly {n} lines (ITEM 1 .. ITEM {n}) in order. Nothing else."
        ).strip()

    prompt = f"""
{persona_prompt}

---

Based on your household situation described above, rate each statement
below on a scale from 1 to 5:
  1 = Strongly Disagree
  2 = Disagree
  3 = Neutral
  4 = Agree
  5 = Strongly Agree
{item_block}

Reply with ONLY {n} numbers from 1 to 5, one per statement, in the same
order, separated by commas. Example: {example}. Output nothing else.

""".strip()
    return prompt


# NOTE: flood experience (FE) is a FACTUAL antecedent stated in the persona and
# carried straight into the SEM (profile.fe_value); it is NOT elicited from the
# agent. The old build_flood_experience_prompt was removed — re-eliciting a fact
# we already gave the agent added noise without adding signal.


def build_action_prompt(persona_prompt, include_reasons=False):
    """Action-willingness prompt. Comma-separated integer contract, same
    rationale as build_measurement_prompt. `include_reasons` ignored."""
    item_block = ""
    for idx, action in enumerate(config.ACTIONS, start=1):
        item_block += f'\n{idx}. {action}: "{config.ACTION_ITEMS[action]}"'
    n = len(config.ACTIONS)
    _ex = [3, 1, 5, 2, 4]
    example = ",".join(str(_ex[i % len(_ex)]) for i in range(n))
    prompt = f"""
{persona_prompt}

---

Considering your household situation and how you think about flood risks
in your area, rate how willing your household is to take each of the
following actions within the next 12 months.

Scale: 1 = Not at all willing, 5 = Very willing
{item_block}

Reply with ONLY {n} numbers from 1 to 5, one per action, in the same
order, separated by commas. Example: {example}. Output nothing else.

""".strip()
    return prompt


# =============================================================
# MODULE 3 — LLM INVOCATION AND PARSING
# =============================================================
def call_llm(backend, prompt):
    return backend.complete(prompt)


def extract_json_block(text):
    """Extract the first {...} block from an LLM response."""
    match = re.search(r"\{[\s\S]*\}", text or "")
    return match.group(0) if match else "{}"


def _regex_extract_ratings(text, n_items):
    """Fallback for malformed JSON: anchor each rating to its item_N key so a
    stray digit in reasoning text or a quoted scale label can't be positionally
    misassigned. Handles both full ('item_1': {'rating': r}) and brief
    ('item_1': r) shapes. We deliberately do NOT fall back to bare \\b[1-5]\\b —
    that fabricates ratings from incidental digits."""
    ratings = {}
    for m in re.finditer(r'item[_\s]*(\d+)\D{0,40}?([1-5])', text or "", re.I):
        i = int(m.group(1))
        if 1 <= i <= n_items and i not in ratings:
            ratings[i] = int(m.group(2))
    return ratings


def _parse_csv_ratings(raw_text, keys):
    """Parse the prompted comma-separated format: a run of EXACTLY len(keys)
    integers in 1-5, mapped positionally to `keys`. Returns (ratings, ok).

    The exact-count guard means a wrong-length reply is never silently
    misaligned (we never take the first k of k+1), and an incidental digit
    pair in prose can't satisfy a 3+-item construct."""
    n = len(keys)
    matches = []
    for chunk in re.findall(r"[1-5](?:\s*,\s*[1-5])+", raw_text or ""):
        vals = [int(x) for x in re.split(r"\s*,\s*", chunk.strip())]
        if len(vals) == n:
            matches.append(vals)
    if matches:
        # take the LAST exact-N run: the verbalized/rationale levers put the answer
        # on the FINAL line, after a distribution/sentence preamble.
        vals = matches[-1]
        return {keys[i]: vals[i] for i in range(n)}, True
    return {}, False


_VERBAL_MAP = {"SD": 1, "D": 2, "N": 3, "A": 4, "SA": 5,
               "VL": 1, "L": 2, "M": 3, "H": 4, "VH": 5}


def _parse_verbal_ratings(raw_text, columns):
    """WAGF-style verbal labels VL/L/M/H/VH -> 1..5. Only EXACT label tokens
    count (split on commas/whitespace), so numeric responses fall through."""
    toks = [t.strip().upper() for t in re.split(r"[,\s]+", str(raw_text).strip()) if t.strip()]
    vals = [_VERBAL_MAP[t] for t in toks if t in _VERBAL_MAP]
    if len(vals) == len(columns):
        return {columns[i]: vals[i] for i in range(len(columns))}, True
    return {}, False


def _parse_itemwise_ratings(raw_text, keys):
    """Parse the per-item 'ITEM <n> | think: <reasoning> | score: <1-5>' format
    (itemwise variant). Greedy pre-score match anchors to the LAST 'score:' on each
    line (so a 'risk score:' inside the reasoning is never grabbed); (?!\\d) rejects
    malformed two-digit scores; the len==n guard fails (-> retry) rather than returning
    a partial/wrong mapping. Fast-exits on any text without an ITEM token."""
    if not raw_text or not re.search(r'\bITEM\s*\d', raw_text, re.I):
        return {}, {}, False
    n = len(keys)
    rat, rea = {}, {}
    for m in re.finditer(r'ITEM\s*(\d+)\b([^\n]*)\bscore\s*[:=]\s*([1-5])(?!\d)', raw_text or "", re.I):
        i = int(m.group(1))
        if 1 <= i <= n and i not in rat:
            rat[i] = int(m.group(3))
            rea[i] = re.sub(r'.*think\s*[:=]?\s*', '', m.group(2), flags=re.I).strip(' |')
    if len(rat) == n:
        return ({keys[i - 1]: rat[i] for i in range(1, n + 1)},
                {keys[i - 1]: rea.get(i, "") for i in range(1, n + 1)}, True)
    return {}, {}, False


def parse_rating_response(raw_text, columns):
    """Parse a construct response into dicts keyed by the construct's COLUMN
    names (in order). Tries WAGF verbal labels (VL/L/M/H/VH), then comma-separated
    integers (the prompted, llm-aimh-style contract), then a JSON / regex fallback.
    Returns (ratings_by_col, reasons_by_col, parse_success).
    """
    n = len(columns)

    # ── itemwise: per-item 'ITEM n | think: ... | score: N' ──
    ir, irea, iok = _parse_itemwise_ratings(raw_text, columns)
    if iok:
        return ir, irea, True

    # ── WAGF-style verbal labels (VL/L/M/H/VH) ──────────────
    vr, vok = _parse_verbal_ratings(raw_text, columns)
    if vok:
        return vr, {}, True

    # ── primary: comma-separated integers ───────────────────
    ratings, ok = _parse_csv_ratings(raw_text, columns)
    if ok:
        return ratings, {}, True

    # ── fallback: JSON object (legacy / accidental) ─────────
    try:
        parsed = json.loads(extract_json_block(raw_text))
        idx_ratings, idx_reasons = {}, {}
        for key, val in parsed.items():
            m = re.search(r"(\d+)", str(key))
            if not m:
                continue
            i = int(m.group(1))
            rating = int(val["rating"]) if isinstance(val, dict) else int(val)
            assert 1 <= rating <= 5
            idx_ratings[i] = rating
            idx_reasons[i] = val.get("reason", "") if isinstance(val, dict) else ""
        assert set(idx_ratings.keys()) == set(range(1, n + 1))
        ratings = {columns[i - 1]: idx_ratings[i] for i in range(1, n + 1)}
        reasons = {columns[i - 1]: idx_reasons.get(i, "") for i in range(1, n + 1)}
        return ratings, reasons, True

    except (json.JSONDecodeError, AssertionError, KeyError, ValueError, TypeError):
        idx_ratings = _regex_extract_ratings(raw_text, n)
        success = (len(idx_ratings) == n)
        ratings = {columns[i - 1]: idx_ratings[i]
                   for i in idx_ratings if 1 <= i <= n}
        return ratings, {}, success


# =============================================================
# MODULE 4 — MAIN EXPERIMENT LOOP
# =============================================================
def elicit_one_run(backend, profile, persona_prompt, run_id, prompt_variant="baseline"):
    resp = AgentResponse(profile_id=profile.profile_id, run_id=run_id,
                         group=profile.group, fe_value=profile.fe_value)

    # ── Stage 2: construct measurement ──────────────────────
    # FE is skipped — it is a factual antecedent (resp.fe_value), not elicited.
    for construct in config.CONSTRUCTS:

        if construct == "FE":
            continue

        columns = config.CONSTRUCT_ITEMS[construct]
        items = [(c, config.ITEM_TEXT[c]) for c in columns]
        prompt = build_measurement_prompt(persona_prompt, items,
                                          variant=prompt_variant, construct=construct)

        retries, success = 0, False
        ratings, reasons = {}, {}
        while not success and retries < config.MAX_RETRIES:
            raw = call_llm(backend, prompt)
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

    # ── Stage 3: action elicitation ─────────────────────────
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


# ── Checkpointing ────────────────────────────────────────────
# Each completed run is appended (one JSON object per line) to a JSONL
# checkpoint file as soon as it finishes. On restart we reload it and
# skip any (group, profile_id, run_id) already present, so an interrupt
# or crash never loses completed work.
#
# Resuming reproduces the SAME profiles only if --seed and --profiles
# are unchanged (profiles are a deterministic bootstrap of the seed).
def load_checkpoint(path):
    """Return (responses_list, done_set) from an existing JSONL checkpoint."""
    responses, done = [], set()
    if not path or not os.path.exists(path):
        return responses, done
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
                resp = AgentResponse(**d)
            except (json.JSONDecodeError, TypeError):
                continue            # skip a half-written trailing line
            responses.append(resp)
            done.add((resp.group, resp.profile_id, resp.run_id))
    return responses, done


def _append_checkpoint(path, resp):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(resp), ensure_ascii=False) + "\n")
        f.flush()


def run_experiment(survey_df, backend, cap, n_runs, seed=42,
                   checkpoint_path=None, prompt_variant="baseline"):
    rng = np.random.RandomState(seed)
    _enrich = "enriched" in prompt_variant
    _perm = "permission" in prompt_variant

    prior, done = load_checkpoint(checkpoint_path)
    if done:
        print(f"[resume] loaded {len(prior)} completed runs from checkpoint; "
              f"skipping those")
    all_responses = list(prior)

    # 1-to-1: one persona per real respondent. Groups have unequal sizes
    # (MG 148 / NMG 789), so iterate each group over its OWN profiles.
    profiles_by_group = {g: build_profiles(survey_df, g, cap, rng)
                         for g in config.GROUPS}

    for group in config.GROUPS:
        profs = profiles_by_group[group]
        print(f"  [{group}] {len(profs)} profiles x {n_runs} runs")
        for j, profile in enumerate(profs):
            _extra = (build_enrichment_lines(survey_df.loc[profile.source_row])
                      if _enrich else None)
            persona_prompt = build_persona_prompt(profile, extra_lines=_extra,
                                                  permission=_perm)
            for run in range(1, n_runs + 1):
                if (group, profile.profile_id, run) in done:
                    continue        # already done in a previous session
                resp = elicit_one_run(backend, profile, persona_prompt, run,
                                      prompt_variant=prompt_variant)
                all_responses.append(resp)
                if checkpoint_path:
                    _append_checkpoint(checkpoint_path, resp)
            if (j + 1) % 25 == 0:
                print(f"    [{group}: {j + 1}/{len(profs)} profiles]")

    return all_responses


# =============================================================
# MODULE 5 — AGGREGATION AND SEM PREPARATION
# =============================================================
def _all_item_columns():
    """Ordered list of every item column that should appear in the dataset."""
    cols = []
    for construct in config.CONSTRUCTS:
        if construct == "FE":
            cols.append("FE")
        else:
            cols.extend(config.CONSTRUCT_ITEMS[construct])
    return cols


def aggregate_responses(all_responses, n_runs):
    """Run-averaged item/action ratings per profile, KEEPING any profile with
    >=1 valid (fully-parsed) run. We do NOT require all n_runs: requiring all
    would drop specific real respondents non-randomly (parse failures correlate
    with long multi-clause FE personas), biasing the sample away from the
    flooded-MG cell that the FE->TP path and equity contrast depend on.

    NOTE: the between-household SD for the variance headline must be computed on
    a SINGLE representative run from llm_raw_*.json — run-averaging here shrinks
    between-household SD — and ICC needs the unaveraged runs. Both live in the
    raw JSON; this CSV is the run-averaged SEM input only."""
    from collections import defaultdict
    runs_by_profile = defaultdict(list)
    attempted = defaultdict(set)
    for r in all_responses:
        runs_by_profile[(r.group, r.profile_id)].append(r)
        attempted[(r.group, "flooded" if r.fe_value else "never-flooded")].add(
            r.profile_id)

    def _construct_ok(resp, construct):
        got = resp.ratings.get(construct, {})
        return all(col in got for col in config.CONSTRUCT_ITEMS[construct])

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
            for col in config.CONSTRUCT_ITEMS[construct]:
                obs[col] = float(np.mean([r.ratings[construct][col] for r in good]))
        if not complete:
            continue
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


def prepare_sem_dataset(aggregated):
    """Build the final per-profile DataFrame mirroring the survey structure."""
    df = pd.DataFrame(aggregated)
    df["MG_dummy"] = (df["group"] == "MG").astype(int)

    # Verify every expected item column is present.
    for col in _all_item_columns():
        assert col in df.columns, f"Missing item column {col}"

    # Descriptive check: LLM mean/SD per construct per group.
    for construct in config.CONSTRUCTS:
        cols = ["FE"] if construct == "FE" else config.CONSTRUCT_ITEMS[construct]
        for group in config.GROUPS:
            sub = df[df["group"] == group][cols]
            if len(sub):
                print(f"  {group} {construct}: mean={sub.values.mean():.2f} "
                      f"sd={sub.values.std():.2f}")
    return df


# =============================================================
# MODULE 6 — ENTRY POINT
# =============================================================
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
    ap.add_argument("--prompt-variant", default="baseline",
                    choices=["baseline", "itemwise", "wagf", "enriched", "permission", "enriched_permission",
                             "verbalized", "rationale", "polarity",
                             "enriched_verbalized", "enriched_rationale"],
                    help="persona prompt-design arm for the variance-compression "
                         "experiment (enriched=+non-circular structural facts/absences; "
                         "permission=anti-modal framing). Appended to the output tag.")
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
    INCLUDE_REASONS = not args.brief
    REASON_SAMPLE = 0.0 if not args.brief else max(0.0, min(1.0, args.reason_sample))
    _reason_rng = random.Random(args.seed)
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
        if args.prompt_variant != "baseline":
            tag = f"{tag}_{args.prompt_variant}"
        print(f"\n=== model={model} ({_backend_label(model).lower()}) "
              f"prompt={args.prompt_variant} ===")
        _temp_kw = {} if args.temperature is None else {"temperature": args.temperature}
        backend = get_backend(model, use_mock=args.mock, num_predict=num_predict,
                              thinking=args.thinking, **_temp_kw)

        checkpoint_path = os.path.join(config.OUTPUT_DIR, f"llm_checkpoint_{tag}.jsonl")
        if args.fresh and os.path.exists(checkpoint_path):
            os.remove(checkpoint_path)
            print(f"[fresh] removed existing checkpoint {checkpoint_path}")

        responses = run_experiment(survey_df, backend, cap, n_runs,
                                   args.seed, checkpoint_path=checkpoint_path,
                                   prompt_variant=args.prompt_variant)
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

        csv_path = os.path.join(config.OUTPUT_DIR, f"llm_sem_data_{tag}.csv")
        raw_path = os.path.join(config.OUTPUT_DIR, f"llm_raw_{tag}.json")
        sem_df.to_csv(csv_path, index=False)
        with open(raw_path, "w", encoding="utf-8") as f:
            json.dump([asdict(r) for r in responses], f, indent=2, ensure_ascii=False)

        results[model] = sem_df
        print(f"Done: model={model} n_obs={len(sem_df)} -> {csv_path}")
        _print_usage(backend)

    return results


def _print_usage(backend):
    """Print cumulative token usage + cost estimate if the backend tracks it."""
    if not hasattr(backend, "usage_summary"):
        return
    s = backend.usage_summary()
    cost = f"${s['est_cost_usd']}" if s["est_cost_usd"] is not None else "n/a"
    print(f"[usage] {s['calls']} calls | in={s['input_tokens']:,} "
          f"cache_write={s['cache_write_tokens']:,} "
          f"cache_read={s['cache_read_tokens']:,} "
          f"out={s['output_tokens']:,} | est. cost {cost}")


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


if __name__ == "__main__":
    main()
