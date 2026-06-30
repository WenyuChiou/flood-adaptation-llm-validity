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
                f"ITEM <number> | score: <integer 1-5; 1=Strongly Disagree, 5=Strongly Agree>\n\n"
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
            f"<integer 1-5; 1=Strongly Disagree, 5=Strongly Agree>\n\n"
            f"Statements:{lines}\n\n"
            f"Output exactly {n} lines (ITEM 1 .. ITEM {n}) in order. Nothing else."
        ).strip()
    raise ValueError(
        f"unsupported prompt variant {variant!r}; expected 'itemwise' or 'itemwise_nothink'")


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
