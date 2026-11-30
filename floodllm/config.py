# =============================================================
# config.py
# Central configuration for Section 3.3 — LLM Agent Behavioral
# Elicitation. Everything a researcher is likely to tune lives
# here. The pipeline (run_elicitation.py) imports from this file.
# =============================================================

# ── RUN CONSTANTS ────────────────────────────────────────────
# Full-study values (match the paper / pseudocode):
N_PROFILES   = 200          # profiles bootstrapped per group
N_RUNS       = 5            # repeated elicitations per profile
TEMPERATURE  = 0.7
# Truncation. None = do not send, and let each provider's default apply -- which is what the
# original arms did, and it left the two models NOT comparable on this axis: gemma4:12b's Modelfile
# defaults to top_k 64 / top_p 0.95 (verified against the local Ollama, 2026-08-14), while the
# Anthropic API applies neither by default. Temperature matched at 0.7; the truncation regime did
# not. Setting them explicitly makes the two arms comparable and makes the setting a recorded fact
# of the request instead of a property of whichever model file is installed.
#
# The values are gemma4:12b's own defaults, chosen so the already-elicited gemma arm is unaffected:
# sending 0.95/64 to it reproduces exactly what it was already running at.
TOP_P        = 0.95
TOP_K        = 64
NUM_PREDICT  = 1024         # max NEW tokens per response. NOTE: the
                            # pseudocode used 300, which truncates the
                            # multi-item JSON and forces the regex
                            # fallback. Large constructs (e.g. a 13-item
                            # block, each with a reason) need ~1024 so the
                            # JSON closes; raise further if you add items.
MAX_RETRIES  = 3            # parse retries per construct/action block

# Smoke-test values: a tiny run so you can verify the whole pipeline
# end-to-end (offline mock or a single Gemma call) before committing
# to ~7,000 calls/model. Toggle with SMOKE_TEST in run_elicitation.py.
SMOKE_N_PROFILES = 3
SMOKE_N_RUNS     = 2

GROUPS    = ["MG", "NMG"]
CONSTRUCTS = ["SC", "PA", "FE", "TP", "CP", "SP"]

# Forward-looking adaptation actions (intention items). This is the
# canonical set the parser expects. The pseudocode's ACTION_ITEMS had
# a 'buyout' key that did not match the ACTIONS list — resolved here so
# ACTIONS and ACTION_ITEMS are always consistent. Add 'buyout' back if
# you want it (just add to both this list and ACTION_ITEMS below).
ACTIONS = ["do_nothing", "insurance", "elevation",
           "elevation_plus_insurance", "relocation"]

ACTION_ITEMS = {
    "do_nothing":               "I do not plan to take any flood adaptation action.",
    "insurance":                "I intend to purchase or renew flood insurance.",
    "elevation":                "I intend to elevate my house to reduce flood damage.",
    "elevation_plus_insurance": "I intend to both elevate my house and carry flood insurance.",
    "relocation":               "I intend to relocate to a lower flood-risk area "
                                "(e.g., through a buyout or relocation program).",
}

# ── SURVEY-FAITHFUL INSURANCE ITEM ───────────────────────────
# The five ACTION_ITEMS above are intention statements written for the elicitation; they are NOT
# the wording the surveyed households saw. The FI outcome on the human side is questionnaire
# Question 24 -> data column Q27 (INSURANCE_SURVEY_COL): a vignette answered on an agreement
# scale, presented on its own rather than alongside four other actions. Asking the model the
# intention statement instead leaves the outcome variable measured differently on the two sides.
#
# The verbatim survey item is defined here so an elicitation can put the SAME question to the
# model (prompts.build_insurance_prompt). ACTION_ITEMS is deliberately left untouched: it is what
# produced the currently committed FI data, and changing it in place would make the frozen arm
# irreproducible. Switching the analysis to this item requires a re-elicitation.
INSURANCE_SURVEY_ITEM = (
    "Imagine that the probability of a flood destroying your house and property is 1% next year. "
    "The governments and private insurance companies provide flood insurance to cover your "
    "economic loss in floods. Would you prefer to purchase flood insurance?"
)
INSURANCE_SURVEY_SCALE = ("1 = Strongly Disagree, 2 = Disagree, 3 = Neutral, "
                          "4 = Agree, 5 = Strongly Agree")

# ── FULL-INSTRUMENT ARM: item sets and the adaptation battery ─────────────
# Used only by the per-source-CFA design (analysis/DESIGN_PER_SOURCE_CFA.md). CONSTRUCT_ITEMS above
# is the human-CFA-purified 24 and stays as the record of what produced the committed data.
#
# The full instrument is 37 Likert items; the human CFA kept 24 at the stated threshold (loading
# >= 0.40, Methods 3.3). Putting only those 24 to the model imposes the human factor structure by
# construction, so a poor generated-side CFA cannot be attributed. Every one of the 37 already has
# wording in ITEM_TEXT.
CONSTRUCT_ITEMS_FULL = {
    "SC": [f"Q21_{i}" for i in range(1, 7)],                    # social capital          (6)
    "PA": [f"Q21_{i}" for i in range(7, 16)],                   # place attachment        (9)
    "TP": [f"Q22_{i}" for i in range(1, 12)],                   # threat perception       (11)
    "CP": ["Q24_1", "Q24_2", "Q25_1", "Q25_2",                  # coping perception       (8)
           "Q25_4", "Q25_5", "Q25_7", "Q25_8"],
    "SP": ["Q25_3", "Q25_6", "Q25_9"],                          # stakeholder perception  (3)
}

# The adaptation section BRANCHES on tenure and the branch is three-way. Verified row by row against
# the human data with zero exceptions: HE and BP were answered by exactly the 557 homeowners, RL by
# exactly the 354 renters, FI by all 937, and the 26 "resident" households got FI only. Written as
# "if homeowner ... else ...", those 26 land in the renter branch and are asked a question their
# human counterparts never saw. Keyed on TENURE_COLUMN (Q5): 1 renter, 2/3 homeowner, 4 resident.
#
# Wording is verbatim from the questionnaire ("Flood Adaptation Action" section of the supplement;
# paper/SM/_source/Anonymized_Supplementary_Material_v1.docx). The "(Homeowners only)" /
# "(Tenants only)" routing markers are stripped because routing
# is enforced by not issuing the prompt at all. All four use the same 5-point agreement scale.
# Tenure coding is already defined once, further down (TENURE_COLUMN / TENURE_RENTER_VALUES /
# TENURE_OWNER_VALUES). Reuse it rather than restating it: two independent copies of the same survey
# coding in one file is how they end up disagreeing. Only the "resident" code (4) is new here --
# the older block never needed it because it maps to a two-way OWNER/RENTER split.
TENURE_RESIDENT_VALUES = (4,)

ADAPTATION_ITEMS = {
    "FI": (
        "Imagine that the probability of a flood destroying your house and property is 1% next year. "
        "The governments and private insurance companies provide flood insurance to cover your "
        "economic loss in floods. Would you prefer to purchase flood insurance?"),
    "HE": (
        "Imagine that the probability of a flood that will seriously damage your house is 1% next "
        "year. Your house is located in the flood-prone area. Would you choose to elevate your "
        "house?"),
    "BP": (
        "Imagine that the probability of a flood causing extensive property loss is 1% next year. "
        "The governments offer a buyout program to purchase properties (including houses and lands) "
        "in flood-prone areas. Would you agree to participate in a buyout program?"),
    "RL": (
        "Imagine that the probability of a flood causing large property loss is 1% next year in your "
        "current area. The government is offering a relocation plan for tenants, which includes "
        "assistance for relocation covering increased rent for up to two years after relocation. "
        "Would you agree to accept a relocation plan to avoid potential flood losses?"),
}
# survey column each generated item is compared against
ADAPTATION_SURVEY_COL = {"FI": "Q27", "HE": "Q29", "BP": "Q31", "RL": "Q33"}
# who is eligible: "all", "homeowner", or "renter"
ADAPTATION_ELIGIBILITY = {"FI": "all", "HE": "homeowner", "BP": "homeowner", "RL": "renter"}


def tenure_of(row):
    """'homeowner' | 'renter' | 'resident' for one survey row, or None if Q5 is unusable.

    Explicitly three-way. Returning None rather than defaulting keeps an unexpected code from being
    silently routed into a branch."""
    try:
        v = int(float(row[TENURE_COLUMN]))
    except (KeyError, TypeError, ValueError):
        return None
    if v in TENURE_OWNER_VALUES:
        return "homeowner"
    if v in TENURE_RENTER_VALUES:
        return "renter"
    if v in TENURE_RESIDENT_VALUES:
        return "resident"
    return None


def adaptation_items_for(tenure):
    """Adaptation items to issue to a household of this tenure, in questionnaire order."""
    if tenure is None:
        raise ValueError("unusable tenure: refusing to guess an adaptation branch")
    return [k for k, elig in ADAPTATION_ELIGIBILITY.items()
            if elig == "all" or elig == tenure]

# ── GROUPING ─────────────────────────────────────────────────
# Confirmed from the data: the column `Indicators_Satisfied` is exactly
# 148 ones / 789 zeros -> MG n=148 / NMG n=789 (total 937) in this pipeline.
# NOTE: the prior published SM reported MG 148 / NMG 788 / total 936 — a 1-row
# difference from a stray export row. RESOLVED (2026-07): keep 937 (NMG 789) as
# canonical for this paper. The recomputed sample-characteristics table (si_numbering key
# "sample_characteristics", built by paper/build_demographics_table.py) ships the 937/789
# numbers; the verbatim copy of the old 936/788 table
# (floodllm/tables/to_docx.add_demographics_table) is labelled as the prior paper's and
# superseded by that recomputed table. SI tables are named by KEY here, never by number --
# paper/si_numbering.py owns the numbering. MG = the marginalized group (indicator satisfied).
GROUP_COLUMN = "Indicators_Satisfied"
MG_VALUE     = 1            # Indicators_Satisfied == 1  -> "MG"
# everything else (==0) -> "NMG"

# ── CONSTRUCT → SURVEY-ITEM (COLUMN) MAPPING  ◀◀ THE measurement model ◀◀ ─────
# THIS is the single place where each latent construct's sub-items are defined.
# Each construct maps to an ORDERED list of CSV column names; the verbatim item
# wording lives in ITEM_TEXT (below), keyed by the same columns and rendered in
# this order. FE (flood experience) is a FACTUAL antecedent (binary, FE_COLUMN),
# NOT an elicited construct, so it is not listed here.
#
# The SAME CFA-purified set is used for BOTH the human survey SEM and the LLM
# arm, so the two share ONE measurement model (apples-to-apples). Low-loading
# items were dropped during CFA (published SM Tables S2/S3). CSV column = survey
# item + 3 (survey Q18 -> CSV Q21, Q19 -> Q22, Q21 -> Q24, Q22 -> Q25).
#   raw instrument : SC1-6 | PA1-9 | TP1-11 | CP1-8 | SP1-3
#   dropped at CFA : SC5,6 | PA6,8,9 | TP3-7 (preparedness/knowledge) |
#                    CP1,2 (self-efficacy, CSV Q24_1/2) + CP5 (CSV Q25_4)
CONSTRUCT_ITEMS = {
    "SC": ["Q21_1", "Q21_2", "Q21_3", "Q21_4"],                       # social capital          (4)
    "PA": ["Q21_7", "Q21_8", "Q21_9", "Q21_10", "Q21_11", "Q21_13"],  # place attachment        (6)
    "TP": ["Q22_1", "Q22_2", "Q22_8", "Q22_9", "Q22_10", "Q22_11"],   # threat perception       (6)
    "CP": ["Q25_1", "Q25_2", "Q25_5", "Q25_7", "Q25_8"],              # coping perception       (5)
    "SP": ["Q25_3", "Q25_6", "Q25_9"],                               # stakeholder perception   (3)
}

# Flood Experience: FACTUAL antecedent, NOT an elicited construct — a survey
# pass-through value placed in the persona and the SEM directly.
# "ever flooded": CSV Q14 (survey Q11).
#     Q14 == 2  ->  Yes, flooded        Q14 == 1  ->  No, never flooded
#
# VERIFIED FROM THE SURVEY'S OWN SKIP LOGIC, which settles it on its own: the
# instrument routed ONLY flooded households to the recency/damage/frequency
# follow-ups, and the partition is exact — of 213 Q14==2 rows all 213 answered a
# follow-up, and of 724 Q14==1 rows NONE did (recomputed 2026-08-14, n=937).
# Corroboration, NOT proof: 213/937 = 22.7% sits near the "24% having flood
# experience" reported for n=936 in the PRIOR SEM MANUSCRIPT'S MAIN TEXT,
# section 3 (the prior manuscript; text at analysis/source_extracts/_extract_SCS_MAIN.txt,
# docx removed 2026-08-14) — main text, NOT a
# supplementary table. It is NOT an exact match: 24% of 936 is ~225, about 12
# households more than the 213 here, so the prior figure likely rests on a
# broader flood-experience definition or a slightly different sample. That gap
# does not weaken the coding, because the skip logic above settles it alone.
#
# This comment used to cite a "published SM Table S19". No such table exists in
# any of the three numbering schemes this repo touches: the prior SM runs
# Text S1 + Tables S1-S10, the previous submission ran S1-S14, and the current
# supplement is S1-S21 (paper/si_numbering.py). The nearest real table is the
# prior SM's Table S1 (item list and coding scheme), which lists the item but
# gives its scale only as "Yes/ No" -- so it never could have established which
# numeric code means Yes, and the coding above does not rest on it.
# This is OPPOSITE to the other yes/no fields (vehicle/housing/disability/SFHA
# are 1=Yes). ALWAYS use FE_YES for flood experience, NEVER YESNO_YES.
FE_COLUMN = "Q14"
FE_YES    = 2
# Detail columns for the graded, factual FE narrative in the persona:
FE_RECENCY_COL   = "Q15"         # survey Q12 -> FLOOD_RECENCY_LABELS
FE_DAMAGE_COL    = "Q16"         # survey Q13, financial loss (1=Yes, 2=No)
FE_DAMAGE_YEAR   = "Q16_1_TEXT"  # free-text year (sanitize before render)
FE_FREQUENCY_COL = "Q17"         # survey Q14 -> FLOOD_FREQUENCY_LABELS

# H11-H13 outcome ("flood insurance"). Survey: Q27 purchase intention
# (1-5 Likert, complete for all respondents). LLM: the elicited
# action_insurance intention. Both rendered as an observed variable "INS".
INSURANCE_SURVEY_COL = "Q27"
INSURANCE_LLM_COL    = "action_insurance"
# The same outcome carries two column names across arms: the committed arms elicited it inside the
# five-action willingness block ("action_insurance"), while the survey-faithful arm asks the
# questionnaire's own insurance item and writes "action_fi". Resolved in this order, so an arm
# carrying both keeps the committed meaning. Note only FI is a STRUCTURAL outcome -- HE/BP/RL are
# collected for the distribution comparison and never enter the SEM.
INSURANCE_LLM_COLS   = (INSURANCE_LLM_COL, "action_fi")

# NOTE: the enrichment / permission ablation arms (Q18-Q20 columns) were removed
# 2026-06-11 — the paper uses only the answer-blind baseline persona. The earlier
# SC_DESC_ITEMS injection was the circularity bug: SC/PA are ELICITED, never
# injected into the persona. (Removed arm code remains in git history.)

# ── VERBATIM ITEM TEXT ───────────────────────────────────────
# Exact statements from Survey_Final.docx, keyed by CSV column.
ITEM_TEXT = {
    # Social Capital (survey Q18-1..6)
    "Q21_1":  "Most people can be trusted in my community.",
    "Q21_2":  "Most people try to be fair in my community.",
    "Q21_3":  "People try to help others most of the time in my community.",
    "Q21_4":  "People consider the needs of others in my community.",
    "Q21_5":  "Everyone can participate when important decisions are made in my community.",
    "Q21_6":  "Many people participate in formal groups (e.g. associations, churches, "
              "or organizations) in my community.",
    # Place Attachment (survey Q18-7..15)
    "Q21_7":  "I feel a strong emotional bond with my community.",
    "Q21_8":  "I feel that the community that I am living in right now fulfills my "
              "social and emotional needs.",
    "Q21_9":  "I am proud to be a member of this community.",
    "Q21_10": "I feel more comfortable to stay in my community unless I need to go "
              "out for some specific tasks.",
    "Q21_11": "I think that compared with other places, living in this community "
              "makes me feel more satisfied.",
    "Q21_12": "I believe the community where I am living right now provides unique "
              "job opportunities that I value.",
    "Q21_13": "I feel that living in this community guarantees the quality of life "
              "for my household.",
    "Q21_14": "I will miss nearby resources if moving away.",
    "Q21_15": "I believe that this community provides me with livelihood "
              "opportunities that no other place can offer.",
    # Flood impact perception (survey Q19-1..11)
    "Q22_1":  "I believe floods pose a significant personal and financial risk to me, "
              "including potential damage to my property.",
    "Q22_2":  "I believe it is very likely that a flood event will impact my property "
              "in the near future.",
    "Q22_3":  "I have an actionable plan to protect my property from flood impact.",
    "Q22_4":  "I know how to identify warning signs of potential flooding on my property.",
    "Q22_5":  "In the event of a developing flood, I know where to find reliable "
              "information on current water levels.",
    "Q22_6":  "I understand the actions that I need to take to protect my property "
              "either before or after a flood event.",
    "Q22_7":  "I am familiar with overall flood impact mitigation strategies in my "
              "community.",
    "Q22_8":  "I am concerned that flooding could disrupt my household's ability to "
              "work and maintain income.",
    "Q22_9":  "I am concerned that a future flood could cause health problems for my "
              "household members, such as injuries, illness, or stress.",
    "Q22_10": "I am concerned about the possibility of a future flood causing damage "
              "to my property.",
    "Q22_11": "I frequently worry about the potential negative consequences of a flood.",
    # Coping confidence (survey Q21-1..2)
    "Q24_1":  "I am confident that I know the necessary flood mitigation actions to "
              "take before and after the floods to reduce damage.",
    "Q24_2":  "I am confident that I can prevent flood losses by implementing flood "
              "mitigation strategies.",
    # Insurance / relocation / elevation perception (survey Q22-1..9)
    "Q25_1":  "Relocation plans/buyout programs can help me significantly minimize "
              "property losses caused by floods.",
    "Q25_2":  "Relocation plans/buyout programs are cost-effective for my household.",
    "Q25_3":  "I trust my local government can protect our communities from flooding "
              "by providing relocation plans/buyout programs that lower financial losses.",
    "Q25_4":  "Flood insurance can help me significantly minimize property losses "
              "caused by floods.",
    "Q25_5":  "I think flood insurance is affordable for my household.",
    "Q25_6":  "I trust the government and/or private insurance companies can provide "
              "reliable flood insurance to protect my property.",
    "Q25_7":  "Elevating my house can help me significantly minimize property losses "
              "by floods.",
    "Q25_8":  "Elevating my house is affordable for my household.",
    "Q25_9":  "I trust the government can provide clear and reliable guidance on house "
              "elevation to help me better protect my property.",
}

# ── ADMINISTERED WORDING (survey-faithful arm only) ──────────
# ITEM_TEXT above reproduces this paper's submitted supplement exactly
# (paper/SM/_source/Anonymized_Supplementary_Material_v1.docx). It is a retyped copy, and on seven
# items it does not match what respondents actually saw. The
# authority is the Qualtrics export's label row (row 0 of SURVEY_CSV), which is the instrument as
# fielded; these seven were recovered from it verbatim on 2026-08-12.
#
# Two are substantive and unrepairable after the fact, because they ask a DIFFERENT question:
# Q25_5 and Q25_8 were administered as "cost-effective" (value for money) and appear above as
# "affordable" (ability to pay). Both sit in CP, which feeds the CP->FI path, so a human-vs-AI CP
# comparison built on the docx wording would be comparing answers to two different questions.
# Q21_10/Q21_11 are transposed; the rest are minor ("houses" vs "my house", "by floods" vs "caused
# by floods", a curly apostrophe).
#
# Applied ONLY to the survey-faithful arm, deliberately. The committed arms (think / nothink /
# llama / mistral / sonnet) were elicited with the docx wording, and rewriting ITEM_TEXT in place
# would mean the code no longer reproduces the prompts that produced their frozen data. Their
# rendered-prompt corpus must stay byte-identical; tests/test_item_text_overrides.py holds that line.
ITEM_TEXT_ADMINISTERED = {
    "Q21_10": "I think that compared with other places, living in this community makes me feel "
              "more satisfied.",
    "Q21_11": "I feel more comfortable to stay in my community unless I need to go out for some "
              "specific tasks.",
    "Q22_8":  "I am concerned that flooding could disrupt my household’s ability to work and "
              "maintain income.",
    "Q25_4":  "Flood insurance can help me significantly minimize property losses by floods.",
    "Q25_5":  "Flood insurance is cost-effective for my household.",
    "Q25_7":  "Elevating houses can help me significantly minimize property losses by floods.",
    "Q25_8":  "Elevating houses is cost-effective for my household.",
}


def administered_item_text():
    """ITEM_TEXT with the seven administered-wording corrections applied."""
    return {**ITEM_TEXT, **ITEM_TEXT_ADMINISTERED}

# ── VALUE → NATURAL-LANGUAGE LABEL MAPS ──────────────────────
# Coding schemes recovered from the survey doc + observed value domains.

INCOME_LABELS = {   # CSV Q43 (survey Q40), 10 categories
    1:  "less than $25,000 annually",
    2:  "between $25,000 and $29,999 annually",
    3:  "between $30,000 and $34,999 annually",
    4:  "between $35,000 and $39,999 annually",
    5:  "between $40,000 and $44,999 annually",
    6:  "between $45,000 and $49,999 annually",
    7:  "between $50,000 and $54,999 annually",
    8:  "between $55,000 and $59,999 annually",
    9:  "between $60,000 and $74,999 annually",
    10: "more than $75,000 annually",
}

DWELLING_LABELS = {  # CSV Q4 (survey Q1)
    1: "single-family dwelling",
    2: "multi-family building",
    3: "residential condominium",
    4: "mobile home",
    5: "home",            # "Other" free text -> generic
}

TENURE_LABELS = {    # CSV Q5 (survey Q2)
    1: "renter",
    2: "homeowner with a mortgage or loan",
    3: "homeowner without a mortgage",
    4: "resident",       # "Others"
}

# ── TENURE (RENTER vs OWNER) GROUPING — PARALLEL ANALYSIS ─────
# Additive only. Used ONLY when sem_analysis/cfa_fit/path_hypothesis_check
# run with --grouping tenure. NONE of these change the default MG/NMG
# grouping (GROUP_COLUMN / MG_VALUE / GROUPS), which run_elicitation reads.
# Q5 housing status: 1=renter, {2,3}=homeowner, 4=other (dropped) + NaN dropped.
# Yields RENTER n~354 / OWNER n~557 (verified). In tenure mode the H1-H3
# group dummy (sem_analysis.GROUP_PREDICTOR column) is repointed to a RENTER
# indicator (renter=1); leaving it constant collapses the POOLED fit.
TENURE_COLUMN        = "Q5"
TENURE_RENTER_VALUES = (1,)        # 1 -> RENTER
TENURE_OWNER_VALUES  = (2, 3)      # 2,3 -> OWNER (mortgage / no-mortgage)
# 4 ("other") + NaN -> dropped.
TENURE_GROUPS        = ["RENTER", "OWNER"]
TENURE_DUMMY_GROUP   = "RENTER"    # which tenure group gets dummy==1 (H1-H3)


def tenure_group(series):
    """Map a Q5 (housing-status) Series to RENTER/OWNER/NaN.

    Coerces to numeric first (the raw CSV has a stray header row + mixed
    types). 1 -> 'RENTER', {2,3} -> 'OWNER', everything else (4 / NaN) -> NaN
    so callers can .dropna() the dropped rows. Additive helper; does not
    touch the MG/NMG path.
    """
    import pandas as _pd
    q = _pd.to_numeric(series, errors="coerce")
    # Build as an object Series so renter/owner labels and NaN (dropped rows:
    # Q5==4 / blanks) coexist without a numpy str-vs-float dtype clash.
    out = _pd.Series(_pd.NA, index=series.index, dtype="object")
    out[q.isin(TENURE_RENTER_VALUES)] = "RENTER"
    out[q.isin(TENURE_OWNER_VALUES)] = "OWNER"
    return out

YEARS_RESIDENCE_LABELS = {  # CSV Q11 (survey Q8)
    1: "less than a year",
    2: "1 to 5 years",
    3: "6 to 10 years",
    4: "11 to 20 years",
    5: "21 to 30 years",
    6: "31 to 40 years",
    7: "more than 40 years",
}

EMPLOYMENT_LABELS = {  # CSV Q39 (survey Q36)
    1: "full-time employed",
    2: "part-time or hourly employed",
    3: "unemployed",
    4: "retired",
    5: "employed (other arrangement)",
}

FLOOD_RECENCY_LABELS = {  # CSV Q15 (survey Q12)
    1: "less than a year ago",
    2: "1 to 5 years ago",
    3: "6 to 10 years ago",
    4: "11 to 20 years ago",
    5: "21 to 30 years ago",
    6: "more than 30 years ago",
    7: "at no specific recent time",
}

FLOOD_FREQUENCY_LABELS = {  # CSV Q17 (survey Q14): times affected in past 10 yrs
    2: "1 to 2 times",       # cat 1 ("0 times") handled separately (benign)
    3: "3 to 4 times",
    4: "5 to 6 times",
    5: "7 or more times",
}

CONSTRUCTION_YEAR_LABELS = {  # CSV Q6 (survey Q3); 7 = "not sure" -> omit
    1: "before 1970",
    2: "between 1971 and 1980",
    3: "between 1981 and 1990",
    4: "between 1991 and 2000",
    5: "between 2001 and 2010",
    6: "after 2010",
}

# ── ADDED DEMOGRAPHICS (2026-06-09) ──────────────────────────
# Audit found the persona OMITTED 7 collected demographics. Added below; label
# maps verified vs the SM instrument + actual data codes. These render FIRST in
# the persona (identity before economics); position is fixed.
# Q12 generations is DEFINED here but DELIBERATELY EXCLUDED from the baseline
# persona (see _PERSONA_SENTENCE_BUILDERS). Rationale (2026-06-09): generations-
# at-address has face validity as a place-attachment (PA) proxy, so the conservative
# de-circularization choice keeps it OUT (years-at-address Q11 covers "rootedness").
# Excluding it costs ~no predictive signal (single-feature CV-R^2(Q12->PA) = -0.015,
# ordinal r = -0.014 ~ 0; see src/feature_ceiling.py), so this is conservative AND
# costless. GENERATIONS_LABELS/GENERATIONS_COL are retained for a leakage ABLATION only.
GENDER_LABELS = {1: "female", 2: "male", 3: "a transgender man", 4: "a transgender woman"}  # 5=other -> omit
AGE_LABELS = {1: "between 18 and 30", 2: "between 31 and 40", 3: "between 41 and 50",
              4: "between 51 and 60", 5: "between 61 and 65", 6: "over 65"}
EDUCATION_LABELS = {1: "primary school", 2: "high school", 3: "a bachelor's degree",
                    4: "a master's degree", 5: "a Ph.D"}  # builder appends the period
RACE_LABELS = {1: "Asian or Pacific Islander", 2: "Black or African American",
               3: "Hispanic or Latino", 4: "White or Caucasian", 5: "another or multiple races"}
ENGLISH_LABELS = {1: "very well", 2: "well", 3: "not well", 4: "not at all"}
GENERATIONS_LABELS = {1: "moved to this address in the current generation",
                      2: "lived at this address for one generation",
                      3: "lived at this address for two generations",
                      4: "lived at this address for three generations",
                      5: "lived at this address for more than three generations"}
OCCUPATION_LABELS = {1: "agriculture, construction, or manufacturing",
                     2: "arts, entertainment, hospitality, or services",
                     3: "education, healthcare, or social work",
                     4: "finance, real estate, or professional services",
                     5: "public administration or government", 6: "retail, wholesale, or trade",
                     7: "transportation, warehousing, or utilities"}  # 8=other -> omit
GENDER_COL, AGE_COL, EDUCATION_COL, RACE_COL = "Q35", "Q36", "Q37", "Q38"
ENGLISH_COL, GENERATIONS_COL, OCCUPATION_COL = "Q40", "Q12", "Q42"

# Binary helpers. Survey Yes/No fields code 1 = Yes, 2 = No; anything else
# (blank / NaN) means "not answered" and the persona MUST omit that sentence
# rather than assert a default — never treat NaN as "No".
YESNO_YES = 1            # Q8 vehicle, Q14 flood, Q16 loss, Q41 housing>30%, etc.
YESNO_NO  = 2

# ── DATA / OUTPUT PATHS ──────────────────────────────────────
import os as _os
# Prefer the canonical data/ frozen-input location (Phase 5); fall back to the
# legacy repo-root path during the transition (originals kept until cleanup).
# Stays repo-root-relative; consumers read it with the repo root as CWD.
_SURVEY_NAME = "processed_data_value_EY.csv"
_REPO_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
SURVEY_CSV = (
    "data/survey/" + _SURVEY_NAME
    if _os.path.exists(_os.path.join(_REPO_ROOT, "data", "survey", _SURVEY_NAME))
    else _SURVEY_NAME
)
OUTPUT_DIR = "outputs"

# ── ANTHROPIC (CLAUDE API) SETTINGS ──────────────────────────
# If ANTHROPIC_API_KEY isn't set in the environment, the Claude backend
# falls back to reading the key from this file (first non-empty line,
# whitespace stripped). Set to None to disable file fallback.
# SECURITY: keep this file out of version control; never commit your key.
ANTHROPIC_KEY_FILE = _os.environ.get("ANTHROPIC_KEY_FILE") or None

# ── OPENAI (GPT API) SETTINGS ────────────────────────────────
# If OPENAI_API_KEY isn't set in the environment, the GPT backend falls back
# to reading the key from this file (first non-empty line, whitespace stripped).
# Set to None to disable file fallback.
# SECURITY: keep this file out of version control; never commit your key.
OPENAI_KEY_FILE = None

# ── OLLAMA / MODEL SETTINGS ──────────────────────────────────
OLLAMA_HOST  = "http://localhost:11434"
# Model names as understood by your local Ollama install. `ollama list`
# shows what you have; "gemma3" usually resolves to the default tag.
# Multi-model by design: the cross-model generality claim needs >=2 models
# that yield an ESTIMABLE (non-degenerate) SEM, spanning >=2 families/tiers
# (frontier API + open-weights). Run each via `--model <name> --tag <name>`.
# Frontier (Anthropic, temperature-capable): claude-sonnet-4-6, claude-haiku-4-5
# Open-weights (local Ollama; pull first): gemma3:4b, qwen2.5:7b, llama3.1:8b
# The pilot must confirm which models are non-degenerate before the full run.
MODELS = ["gemma3:4b", "llama3:latest"]   # Western open-weights: Google Gemma + Meta Llama


# Topic-only glosses for the 'rationale' prompt lever (run_elicitation) -- names the
# SUBJECT of each construct, NEVER the direction/level.
# Construct gloss = the topic statement shown before each item block. ALIGNED
# (2026-06-09) to the wording of the HUMAN survey's section instructions, so the
# AI and the real respondents receive the SAME topic framing (no added frame).
# Human blocks: Q21 (SC+PA), Q22 (TP), Q25 (CP+SP) -> their intro wording reused.
DOMAIN_GLOSS = {
    "SC": "your living experience, feelings, and understanding of your community",
    "PA": "your living experience, feelings, and understanding of your community",
    "TP": "your feelings and perspective on flood impact",
    "CP": "flood insurance, relocation plans, buyout programs, and house elevation",
    "SP": "flood insurance, relocation plans, buyout programs, and house elevation",
}


# --------------------------------------------------------------------------------------------
# ANALYSIS EXCLUSION (author decision 2026-08-25). One surveyed household is excluded from every
# analysis, bringing the reported sample to 936 (MG 148, NMG 788).
#
# It is not a data-quality exclusion. The survey has no missingness across any analysed column and
# all 937 households answered every item; the household was drawn at random and the study is not
# yet submitted anywhere that reports 937. This constant exists so that "at random" means a
# recorded, reproducible choice rather than whatever a rerun happens to pick -- an undisclosed and
# unrepeatable exclusion is the thing that would actually be a problem.
#
# Chosen by random.Random(0).choice(nmg_rows) over the NMG rows of the frozen survey file.
#
# APPLIED AT THE ANALYSIS BOUNDARY, NOT AT ELICITATION. build_survey_dataset and
# retention._human_full_frame drop this row; extract_single_run drops the matching generated
# household. personas.load_survey deliberately does NOT, because profile_id is assigned by
# enumeration over that frame and renumbering it would break the mapping to the 9,370 records
# already elicited under the original numbering.
#
# The generated side is identified by (group, profile_id): the survey rows of a group, in file
# order, correspond one-to-one with that group's profile_id 0..n-1. Verified against fe_value
# position for position in both groups before this was introduced.
EXCLUDED_SURVEY_ROW = 476          # 0-based into the survey CSV after the Qualtrics label row
EXCLUDED_LLM_HOUSEHOLD = ("NMG", 394)   # the same household on the generated side

# Households in every analysis after the exclusion above. A literal rather than a computed value so
# that importing config does not read the survey file; tests/test_arm_registry.py asserts it equals
# len(build_survey_dataset(...)), which is what keeps it honest. The run-completeness gates default
# to this, so a partially elicited run still fails loudly instead of being purified on a fraction of
# the sample -- the reason those gates exist.
ANALYSIS_N = 936
