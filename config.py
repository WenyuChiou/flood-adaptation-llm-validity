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

# ── GROUPING ─────────────────────────────────────────────────
# Confirmed from the data: the column `Indicators_Satisfied` is exactly
# 148 ones / 789 zeros -> MG n=148 / NMG n=789 (total 937) in this pipeline.
# NOTE: the published SM reports MG 148 / NMG 788 / total 936 — a 1-row
# difference from a stray export row. RECONCILE before submission (decide
# whether to drop the stray row to match the published 936, or keep 937 and
# note the difference). MG = the marginalized group (indicator satisfied).
GROUP_COLUMN = "Indicators_Satisfied"
MG_VALUE     = 1            # Indicators_Satisfied == 1  -> "MG"
# everything else (==0) -> "NMG"

# ── CONSTRUCT → ITEM (COLUMN) MAPPING  ◀◀ EDIT THIS ◀◀ ─────────
# This is the one block you said you would correct. Each construct maps
# to an ORDERED list of CSV column names. Item text is rendered verbatim
# from ITEM_TEXT (below) in this same order. FE is handled specially
# (binary, single column) and is NOT listed here.
#
# Current values are the INFERRED default — adjust freely.
# ◀◀ CFA-PURIFIED item sets (published SM Tables S2/S3; low-loading items
# dropped during CFA). The SAME purified set is used for BOTH the survey
# baseline and the LLM arm, so the two SEMs share one measurement model
# (see analysis/PIVOT_ANALYSIS.md §C-NEW). CSV columns map to survey items
# via a +3 offset (survey Q18 -> CSV Q21, Q19 -> Q22, Q21 -> Q24, Q22 -> Q25).
#   SC=SC1-4  PA=PA1-5,7  TP=TP1,2,8,9,10,11  CP=CP3,4,6,7,8  SP=SP1,2,3
# Dropped vs raw instrument: SC5,6 / PA6,8,9 / TP3-7 (preparedness/knowledge)
# / CP1,2 (self-efficacy, CSV Q24_1/2) + CP5 (CSV Q25_4). FE is factual,
# handled separately (never an elicited construct).
CONSTRUCT_ITEMS = {
    "SC": ["Q21_1", "Q21_2", "Q21_3", "Q21_4"],
    "PA": ["Q21_7", "Q21_8", "Q21_9", "Q21_10", "Q21_11", "Q21_13"],
    "TP": ["Q22_1", "Q22_2", "Q22_8", "Q22_9", "Q22_10", "Q22_11"],
    "CP": ["Q25_1", "Q25_2", "Q25_5", "Q25_7", "Q25_8"],
    "SP": ["Q25_3", "Q25_6", "Q25_9"],
}

# Flood Experience: FACTUAL antecedent, NOT an elicited construct — a survey
# pass-through value placed in the persona and the SEM directly.
# "ever flooded": CSV Q14 (survey Q11). VERIFIED CODING (vs published SM Table
# S19 + skip-logic: ONLY Q14==2 rows answered the recency/damage/frequency
# follow-ups — n=213 = 22.7% ~ the paper's "24% flood experience"):
#     Q14 == 2  ->  Yes, flooded        Q14 == 1  ->  No, never flooded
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

# ── ABLATION-ARM COLUMNS ─────────────────────────────────────
# All baseline-OUT. Rendered into the persona ONLY when the matching
# ablation flag is on; NEVER in the baseline persona (they back-door
# measured constructs). See analysis/ELICITATION_REDESIGN_SPEC.md.
GOV_ASSIST_COL         = "Q18"   # survey Q15 (1=Yes,2=No)      -> protection arm
PAST_ACTIONS_COL       = "Q19"   # survey Q16 past adaptation    -> protection arm
NEIGHBOR_INFLUENCE_COL = "Q20"   # survey Q17 decision influence -> social arm
# NOTE: SC_DESC_ITEMS removed — deriving any neighborhood description from the
# SC items was the circularity bug. SC/PA are elicited, never injected.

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

# NOTE: generations (CSV Q12) is deliberately NOT given a baseline render —
# the rigor audit found tenure/generations near-deterministically drive PA
# (place attachment), so injecting them re-creates readback. Years-residence
# (CSV Q11) is retained as a defensible structural fact; generations is left
# to an optional ablation / leakage-diagnostic only.

# Binary helpers. Survey Yes/No fields code 1 = Yes, 2 = No; anything else
# (blank / NaN) means "not answered" and the persona MUST omit that sentence
# rather than assert a default — never treat NaN as "No".
YESNO_YES = 1            # Q8 vehicle, Q14 flood, Q16 loss, Q41 housing>30%, etc.
YESNO_NO  = 2

# ── DATA / OUTPUT PATHS ──────────────────────────────────────
SURVEY_CSV = "processed_data_value_EY.csv"
OUTPUT_DIR = "outputs"

# ── ANTHROPIC (CLAUDE API) SETTINGS ──────────────────────────
# If ANTHROPIC_API_KEY isn't set in the environment, the Claude backend
# falls back to reading the key from this file (first non-empty line,
# whitespace stripped). Set to None to disable file fallback.
# SECURITY: keep this file out of version control; never commit your key.
ANTHROPIC_KEY_FILE = r"***************************************************"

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
DOMAIN_GLOSS = {
    "SC": "its relationships with neighbors and people in the community",
    "PA": "its sense of belonging and attachment to where it lives",
    "TP": "how it views the flood risk it faces",
    "CP": "its ability to deal with and pay for flood protection",
    "SP": "its dealings with government and insurers about flooding",
}
