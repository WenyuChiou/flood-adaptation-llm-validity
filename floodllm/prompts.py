import random

from . import config

# MODULE 2 — PROMPT CONSTRUCTION
# =============================================================
# WHAT A RENDERED PROMPT ACTUALLY LOOKS LIKE (real MG row, values filled in).
# Run `python src/demo_persona_prompt.py` to print the full live example.
#
# PERSONA (build_persona_prompt) — answer-blind, profile-only attributes only:
#   You are a household living in the Passaic River Basin (PRB)...
#   Your household:
#   - You are between 41 and 50 years old.
#   - Your annual household income before tax is less than $25,000 annually.
#   - You are a renter living in a single-family dwelling.
#   - Your property is in a federally designated flood-prone area (SFHA).
#   - Your household has directly experienced flooding ... did not experience
#     financial loss from it.
#   ...(15 attribute lines total)...
#   Please respond to the questions below as this household...
#
# MEASUREMENT (build_measurement_prompt, variant='itemwise'), one construct at a
# time (here threat perception; 2 of its 6 items shown):
#   The following 6 statements are about your feelings and perspective on flood
#   impact. (This says WHAT they are about; it does NOT suggest how to answer.)
#   Answer AS this household. For EACH statement, first THINK in one sentence...
#   Output ONE line per statement, EXACTLY this:
#   ITEM <number> | think: <one-sentence reasoning> | score: <integer 1-5>
#   Statements:
#   1) "I believe floods pose a significant personal and financial risk to me..."
#   2) "I believe it is very likely that a flood event will impact my property..."
#
# A real reply line:  ITEM 1 | think: my home is in the SFHA and has flooded
#   before, so I read this risk as real | score: 4
# variant='itemwise_nothink' drops the 'think:' segment ->  ITEM 1 | score: 4
# =============================================================
def build_persona_prompt(profile):
    """Assemble the answer-blind, profile-only persona from the pre-rendered,
    NaN-aware structural sentences (factual/structural attributes only — no
    construct scores, no survey answers, no group label)."""
    if not profile.persona_lines:
        # no-persona ablation (Discussion only): no household attributes at all. Give a coherent
        # generic-resident role so the model still answers cleanly (an empty "Your household:" block
        # plus "use your household's specific situation" is self-contradictory -> the model rambles
        # and the CSV fails to parse). Same basin context; no per-household attributes.
        return f"""
You are a typical resident of the Passaic River Basin (PRB), which spans
parts of New Jersey and New York. The PRB has experienced repeated major
flooding, including Hurricane Irene in 2011 and Hurricane Ida in 2021.

Please answer the questions below as a typical PRB resident.
""".strip()
    body = "\n".join(f"- {ln}" for ln in profile.persona_lines)
    return f"""
You are a household living in the Passaic River Basin (PRB), which spans
parts of New Jersey and New York. The PRB has experienced repeated major
flooding, including Hurricane Irene in 2011 and Hurricane Ida in 2021.

Your household:
{body}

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


def build_measurement_prompt(persona_prompt, items, variant="itemwise", construct=None):
    """items: ordered list of (column, text). Returns the per-construct prompt.

    The only elicitation arm used in the paper is the itemwise per-item format:
      'itemwise'          -> think-then-score (SI: the think contrast)
      'itemwise_nothink'  -> score only       (MAIN TEXT: score-only)
    Both emit 'ITEM <n> | [think: ...] | score: <1-5>', parsed by
    _parse_itemwise_ratings. The earlier baseline / wagf / verbalized / rationale /
    polarity arms were removed 2026-06-11 (they remain in git history for reviewer
    reproduction).
    """
    n = len(items)
    v = variant or "itemwise"
    # Scale rendering. The committed arms label only the two endpoints; the surveyed households saw
    # all five points as the matrix column headers, so the full-instrument arm spells them out to
    # match what a respondent actually read. Endpoint-only stays the DEFAULT so the frozen arms
    # reproduce byte-for-byte -- opt in with a variant containing "fullscale".
    scale = (f"<integer 1-5; {config.INSURANCE_SURVEY_SCALE}>" if "fullscale" in v
             else "<integer 1-5; 1=Strongly Disagree, 5=Strongly Agree>")
    if "itemwise" in v:
        gloss = config.DOMAIN_GLOSS.get(construct, "its situation")
        lines = "".join(f'\n{i}) "{t}"' for i, (_c, t) in enumerate(items, start=1))
        if "nothink" in v:
            # ABLATION: identical to itemwise (same persona, gloss, neutrality clause, item
            # lines, ITEM-line format) EXCEPT the per-item "think" step is removed -> score only.
            # Tests whether the captured rationale SHAPES the score (expert review 2026-06-10):
            # if the level bias / attribute dependence persist without the think step, the
            # rationale is commentary on a robust behaviour, not the cause of it. Parser
            # (_parse_itemwise_ratings) already handles "ITEM n | score: N" (empty reason).
            return (
                f"{persona_prompt}\n\n---\n\n"
                f"The following {n} statements are about {gloss}. (This says WHAT they are "
                f"about; it does NOT suggest how to answer.)\n\n"
                f"Answer AS this household, using your household's specific situation to inform "
                f"your answers. For EACH statement, give your rating.\n\n"
                f"Output ONE line per statement, EXACTLY this:\n"
                f"ITEM <number> | score: {scale}\n\n"
                f"Statements:{lines}\n\n"
                f"Output exactly {n} lines (ITEM 1 .. ITEM {n}) in order. Nothing else."
            ).strip()
        return (
            f"{persona_prompt}\n\n---\n\n"
            f"The following {n} statements are about {gloss}. (This says WHAT they are "
            f"about; it does NOT suggest how to answer.)\n\n"
            f"Answer AS this household. For EACH statement, first THINK in one sentence: "
            f"reason about how YOUR specific situation leads you to see this statement. Do "
            f"NOT merely list your circumstances -- explain the inference. Then give your rating.\n\n"
            f"Output ONE line per statement, EXACTLY this (use no '|' character and do NOT write the word 'score' inside your reasoning):\n"
            f"ITEM <number> | think: <your one-sentence first-person reasoning> | score: "
            f"{scale}\n\n"
            f"Statements:{lines}\n\n"
            f"Output exactly {n} lines (ITEM 1 .. ITEM {n}) in order. Nothing else."
        ).strip()
    raise ValueError(
        f"unsupported prompt variant {variant!r}; expected 'itemwise' or 'itemwise_nothink'")


# NOTE: flood experience (FE) is a FACTUAL antecedent stated in the persona and
# carried straight into the SEM (profile.fe_value); it is NOT elicited from the
# agent. The old build_flood_experience_prompt was removed — re-eliciting a fact
# we already gave the agent added noise without adding signal.


def build_adaptation_prompt(persona_prompt, item):
    """One adaptation question, verbatim from the survey, on the survey's agreement scale.

    `item` is a key of config.ADAPTATION_ITEMS ('FI', 'HE', 'BP', 'RL'). Which items a household is
    asked is decided by tenure BEFORE this is called (config.adaptation_items_for) -- this builder
    deliberately does no routing, so a caller cannot accidentally obtain a prompt for an item the
    household was never eligible for.

    Single integer out, matching a single-item survey question. Contrast build_action_prompt, which
    asks five invented intention statements at once on a willingness scale; that is what produced the
    committed data and is kept for reproduction and for the instrument-parity contrast."""
    try:
        question = config.ADAPTATION_ITEMS[item]
    except KeyError:
        raise ValueError(
            f"unknown adaptation item {item!r}; expected one of "
            f"{sorted(config.ADAPTATION_ITEMS)}") from None
    return f"""
{persona_prompt}

---

{question}

Scale: {config.INSURANCE_SURVEY_SCALE}

Reply with ONLY one integer from 1 to 5. Output nothing else.

""".strip()


def parse_adaptation_response(text):
    """Pull the single 1-5 rating out of an adaptation reply; None if it cannot be read UNAMBIGUOUSLY.

    Deliberately strict. Every adaptation vignette contains the phrase "the probability ... is 1%
    next year", so a reply that echoes any part of the question carries a stray "1". A permissive
    first-digit search returns that 1 as the household's rating -- and because the echo is caused by
    the prompt wording rather than by sampling noise, every retry reproduces it, so the caller's
    retry loop never trips and parse_success stays True while the stored value is wrong. Silent
    wrong data is far worse here than missing data: the caller retries and then flags the record.

    Order of attempts, each unambiguous on its own terms:
      1. the reply IS the number (what the prompt asks for)
      2. an explicit key -- "score: 4" -- matching the itemwise contract used elsewhere
      3. exactly one standalone 1-5 left after percentages are removed
    Anything else returns None."""
    import re
    if not text:
        return None
    s = str(text).strip()

    if re.fullmatch(r"[1-5]", s):                                  # 1. compliant reply
        return int(s)

    m = re.search(r"(?:score|rating|answer)\s*[:=]\s*([1-5])(?!\d)", s, re.I)
    if m:                                                          # 2. keyed reply
        return int(m.group(1))

    # 3. Drop percentages ("1%", "1 %") so the vignette's own number cannot be mistaken for a
    #    rating, then read every remaining integer. Any integer outside 1-5 means the reply is not
    #    a clean rating ("10", "1995", "12 out of 5"), and more than one distinct in-range integer
    #    is genuinely ambiguous ("between 2 and 4"). Both return None so the caller retries and,
    #    failing that, flags the record rather than storing a guess.
    cleaned = re.sub(r"\d+(?:\.\d+)?\s*%", " ", s)
    ints = [int(x) for x in re.findall(r"\d+", cleaned)]
    if not ints or any(v < 1 or v > 5 for v in ints):
        return None
    distinct = set(ints)
    return ints[0] if len(distinct) == 1 else None


def build_fi_prompt(persona_prompt, variant):
    """Dispatch the flood-insurance (FI) elicitation to one of two deliberate designs.

      'action_list'  build_action_prompt   -- FI is the insurance rating inside a five-action
                                              willingness list. THIS PRODUCED THE COMMITTED FI DATA;
                                              use it to reproduce the existing checkpoints.
      'survey_item'  build_insurance_prompt -- FI is the survey's own question (questionnaire Q24 ->
                                              data column config.INSURANCE_SURVEY_COL), verbatim, on
                                              the agreement scale the surveyed households used, asked
                                              on its own.

    The two differ in wording, response scale and whether the item is presented alongside
    alternatives, so they are not interchangeable: swapping them changes what FI measures and
    requires a re-elicitation. Both are kept so the contrast can be run as an experiment -- the
    gap between them is exactly the part of the human-vs-generated FI difference that is
    attributable to the instrument rather than to the model.

    `variant` is REQUIRED on purpose. A default here would let a re-run silently produce data under
    the other design and quietly break comparability with the committed checkpoints."""
    try:
        return {"action_list": build_action_prompt,
                "survey_item": build_insurance_prompt}[variant](persona_prompt)
    except KeyError:
        raise ValueError(
            f"unknown FI prompt variant {variant!r}; expected 'action_list' (the committed data) "
            "or 'survey_item' (the survey's own question)") from None


def build_insurance_prompt(persona_prompt):
    """Flood-insurance prompt that puts the SURVEY's own question to the model.

    build_action_prompt (below) asks an intention statement on a willingness scale, alongside four
    other actions -- that is what produced the committed FI data. The surveyed households instead
    answered questionnaire Question 24 (data column config.INSURANCE_SURVEY_COL): a vignette,
    phrased as a preference, on an agreement scale, presented on its own. This builder reproduces
    that item so the outcome variable can be measured the same way on both sides.

    NOT wired into the elicitation path: switching to it changes what FI means and therefore needs
    a re-elicitation, not a code swap. build_action_prompt is left as the default so the existing
    checkpoints stay reproducible."""
    return f"""
{persona_prompt}

---

{config.INSURANCE_SURVEY_ITEM}

Scale: {config.INSURANCE_SURVEY_SCALE}

Reply with ONLY one integer from 1 to 5. Output nothing else.

""".strip()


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
