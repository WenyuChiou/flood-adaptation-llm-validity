import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config

@dataclass
class Profile:
    group: str
    profile_id: int
    source_row: int
    fe_value: int                # 0/1 survey flood-experience (SEM node; pass-through)
    persona_lines: list          # NaN-aware structural sentences (baseline persona body)
    tenure: str = None           # 'homeowner' | 'renter' | 'resident' from Q5, or None if Q5 is
                                 # unusable. Read-only pass-through: it never enters the persona
                                 # text (housing is already a persona sentence), and it is used
                                 # ONLY by the full-instrument arm to decide which adaptation
                                 # questions this household is eligible for, exactly as the
                                 # survey's own skip-logic did.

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

def _sanitize_year(text):
    """Pull a 4-digit year from free-text Q16_1_TEXT, else None."""
    t = str(text or "").strip()
    if not t or t.lower() in ("none", "nan", "n/a", "na", "0"):
        return None
    m = re.search(r"(?:19|20)\d{2}", t)
    return m.group(0) if m else None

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
    noun, verb = ("person", "lives") if lab == "1" else ("people", "live")
    return f"{lab} {noun} {verb} in your household."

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

def _sentence_age(row):
    lab = config.AGE_LABELS.get(_to_int(row.get(config.AGE_COL)))
    return f"You are {lab} years old." if lab else None

def _sentence_gender(row):
    lab = config.GENDER_LABELS.get(_to_int(row.get(config.GENDER_COL)))
    return f"You identify as {lab}." if lab else None

def _sentence_race(row):
    lab = config.RACE_LABELS.get(_to_int(row.get(config.RACE_COL)))
    return f"Your race or ethnicity is {lab}." if lab else None

def _sentence_education(row):
    lab = config.EDUCATION_LABELS.get(_to_int(row.get(config.EDUCATION_COL)))
    return f"Your highest level of education is {lab}." if lab else None

def _sentence_english(row):
    lab = config.ENGLISH_LABELS.get(_to_int(row.get(config.ENGLISH_COL)))
    return f"You speak English {lab}." if lab else None

def _sentence_occupation(row):
    lab = config.OCCUPATION_LABELS.get(_to_int(row.get(config.OCCUPATION_COL)))
    return f"Your main occupation is in {lab}." if lab else None

def _sentence_generations(row):
    lab = config.GENERATIONS_LABELS.get(_to_int(row.get(config.GENERATIONS_COL)))
    return f"Your family has {lab}." if lab else None

_PERSONA_SENTENCE_BUILDERS = [
    _sentence_age, _sentence_gender, _sentence_race, _sentence_education,
    _sentence_english, _sentence_occupation,
    _sentence_income, _sentence_housing_burden, _sentence_employment,
    _sentence_vehicle, _sentence_housing, _sentence_construction,
    _sentence_sfha, _sentence_household, _sentence_dependents,
    _sentence_disability, _sentence_years,
]

def build_profile(row, group, profile_id, ablation=None):
    """One persona from FACTUAL/structural columns only (no construct scores).
    flood_experience is a survey pass-through value (SEM node), not elicited.
    ablation (Discussion-only arms; default None = MAIN arm, byte-unchanged):
      "no_persona" -> empty persona body (LLM answers as a generic basin resident);
      "no_flood"   -> drop the SFHA (flood-zone) sentence AND the flood-experience
                      clause, so the LLM sees NO supplied flood-risk cue. fe_value
                      (the SEM node) stays the TRUE survey value."""
    flooded = _to_int(row.get(config.FE_COLUMN)) == config.FE_YES   # Q14==2 (verified)
    builders = _PERSONA_SENTENCE_BUILDERS
    if ablation == "no_flood":
        builders = [b for b in builders if b is not _sentence_sfha]
    lines = [s for b in builders for s in (b(row),) if s]
    if ablation != "no_flood":
        lines.append(build_fe_clause(row, flooded))
    if ablation == "no_persona":
        lines = []
    return Profile(group=group, profile_id=profile_id, source_row=int(row.name),
                   fe_value=1 if flooded else 0, persona_lines=lines,
                   tenure=config.tenure_of(row))

def build_profiles(survey_df, group, cap=None, rng=None, ablation=None):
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
    return [build_profile(row, group, i, ablation=ablation)
            for i, (_, row) in enumerate(group_data.iterrows())]
