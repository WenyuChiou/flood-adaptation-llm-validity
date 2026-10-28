"""The supplementary table numbering, in one place, as data.

Every SI number used to be a literal spread across eight builders, their docstrings, their output
filenames, the captions that cross-reference each other, and the README roster. Reordering the
supplement therefore meant hunting 112 references by hand, and the failure mode is silent: old and
new numbers overlap almost completely, so a missed "(Table S1)" does not error -- it points at a
real table that is now a different table.

So the order lives here and nowhere else. A builder asks for its label and filename by KEY, never
by number, and reordering is an edit to ORDER alone.

    from paper.si_numbering import label, stem, docx
    label("config")   # "Table S5"
    stem("config")    # "Table_S5_config"
    docx("config")    # <repo>/paper/SM/tables/Table_S5_config.docx
    label("survey_instrument")   # "Text S1" -- a different series, see TEXT_ORDER

THE ORDER IS NOT INVENTED HERE. It follows the submitted supplement,
paper/SM/_source/Anonymized_Supplementary_Material_v1.docx: Text S1-S3 then Table S1-S14, design
and sample first, then the model settings, then measurement, then results. Read the document before
changing ORDER -- an earlier pass in this repo inferred a design-first order from the code instead,
got the principle right and almost every position wrong, and had to be redone.

FIVE tables are NEW in this revision and have no counterpart in that document: retention and the
four across-run robustness tables. They are numbered S15-S19, AFTER the submitted set, because the
manuscript cites Table S12/S13/S14 by number -- anything inserted ahead of those shifts them, and a
shifted citation lands on the next table along instead of failing. SI_CROSSWALK records what a
reader holding the submitted document should map each one to.
"""
from floodllm.paths import ROOT

OUT = ROOT / "paper" / "SM" / "tables"

# The supplement has TWO independent series, Text S<n> and Table S<n>, each numbered from 1. That
# is the submitted document's own structure, not a choice made here: the questionnaire and the two
# methodological descriptions are Text items, everything else is a Table. A single list numbered
# straight through would put the questionnaire at Table S1 and push every real table down one --
# which is exactly the mistake this file was carrying before 2026-08-14.
TEXT_ORDER = [
    ("survey_instrument", "Flood adaptation household survey instrument"),
    ("reliability_indicators",
     "Description and thresholds of reliability and validity indicators"),
    ("modelfit_indices", "Description and thresholds of model-fit indices"),
]

# (key, title) in reading order. The number is the 1-based position -- never write one down.
#
# S1-S14 ARE the submitted Anonymized_Supplementary_Material_v1, position for position: design and
# sample first, then the model settings, then measurement, then results. Everything new goes after
# S14 -- see the block-E comment below for why that is load-bearing rather than tidy.
ORDER = [
    # -- A. study design, instrument, sample ---------------------------------
    ("item_coding_scheme", "Survey question list and coding scheme"),
    ("sample_characteristics",
     "Sociodemographic attributes, household conditions, and housing status, MG vs NMG"),
    ("poverty_thresholds", "Federal poverty guidelines by household size"),
    ("marginalization_indicators",
     "Distribution of marginalization indicators in the human survey sample"),
    # -- B. models and elicitation parameters --------------------------------
    ("config",
     "Model settings, computational environment, response protocol, and computational workload"),
    # -- C. measurement -------------------------------------------------------
    ("measurement_human",
     "Measurement model, reliability, and convergent validity, human survey responses"),
    ("htmt_human", "HTMT ratios for the human survey responses"),
    ("modelfit_human", "CFA and SEM model-fit indices for the human survey responses"),
    ("measurement_LLM", "Reliability and convergent validity for the LLM-generated responses"),
    ("htmt_LLM", "HTMT ratios for the LLM-generated responses"),
    ("modelfit_LLM", "CFA and SEM model-fit indices for the LLM-generated responses"),
    # New in this revision, and placed HERE rather than after the submitted set because item
    # retention is one of the comparison's dimensions, not an appendix to it: these two report the
    # same thing S9-S11 report -- how the generated measurement model behaves -- and belong in the
    # paragraph that discusses it. The cost is that the three tables below shift by two, which the
    # manuscript's citations were updated for in the same change.
    ("measurement_LLM_items",
     "Measurement model of the LLM-generated constructs, item level"),
    ("retention", "Per-source item retention: what each measurement model keeps"),
    # -- D. distribution and structural results -------------------------------
    ("distribution_LLM",
     "Full-population response distributions of decision variables and flood insurance willingness"),
    ("structure",
     "Standardized coefficients for the twelve decision-making paths, human vs LLM-generated"),
    ("structure_bygroup",
     "Group-specific standardized coefficients for the twelve decision-making paths"),
    # -- E. across-run robustness, new in this revision ------------------------------------------
    # ONE table, not four. Three of the original four reported a statistic that already has its own
    # exhibit -- reliability, model fit and the response distributions -- with the across-run range
    # attached, so the supplement carried each of those numbers twice and a reader had to match
    # "alpha = 0.874" in one table to "[0.852, 0.877]" in another. Those ranges now sit inline in
    # the tables they belong to, and the duplicate exhibits are retired.
    #
    # Verdict stability survives because it is not a range: it reports how many of the ten runs
    # agree on a path's SIGN-AND-EXISTENCE verdict, which is a count of categorical agreements and
    # cannot be expressed as [min, max] on a coefficient.
    #
    # A NOTE ON MOVING ANYTHING ABOVE THIS LINE. The manuscript cites SI tables by number, and a
    # shifted citation does not fail -- it lands on the next table along and reads plausibly. The
    # 2026-08-16 insertion of the two LLM measurement tables at S12/S13 moved distribution_LLM,
    # structure and structure_bygroup from S12/S13/S14 to S14/S15/S16, and the manuscript's three
    # citations were updated in the same change. Do the same, or do not move them.
    # Measurement first, then structure -- the same order the supplement uses everywhere above.
    ("cfa_stability",
     "Stability of the LLM-generated measurement model across the ten runs"),
    ("verdict_stability", "Agreement of the pathway comparisons across the ten runs"),
    # Two summaries of the measurement comparison, placed after the cited range like everything
    # else new in this revision. They answer the two questions the measurement tables above
    # raise but do not close: do the two sources agree on the QUALITY VERDICT, and does the
    # retained-set disagreement depend on where the retention bar is put.
    ("quality_verdicts",
     "Measurement-quality verdicts, surveyed households vs LLM-generated"),
    ("threshold_sensitivity",
     "Retained-set agreement across loading thresholds from 0.30 to 0.60"),
    # -- F. group-comparison inference added for the professor-comment revision ---------
    # Appended after S20 so every existing S1-S20 citation remains stable.
    ("group_level_contrasts",
     "MG-NMG contrasts in decision-variable scores and flood insurance willingness"),
    ("human_mga",
     "Formal multigroup SEM tests of MG-NMG differences in the human survey pathways"),
]

# NOT in either list: the persona / measurement / insurance prompts. They move to the MAIN TEXT
# (author direction 2026-08-14, "prompt 是要放在正文"), so their number is owned by the manuscript,
# not by the supplement. paper/build_prompts_table.py writes it as a main-text exhibit.

_NUM = {key: i for i, (key, _) in enumerate(ORDER, start=1)}
_TEXT_NUM = {key: i for i, (key, _) in enumerate(TEXT_ORDER, start=1)}
TITLE = dict(ORDER) | dict(TEXT_ORDER)

# What moved, for a reader holding an earlier version.
#
#   "submitted" = SUBMITTED_SM below -- the anonymized supplement, Text S1-S3 + Table S1-S14. This
#                 is the document collaborators and reviewers actually hold. Read from the file, not
#                 inferred: every entry was checked against its caption.
#   "repo"      = the numbering this repository used up to 2026-08-14, which was never published and
#                 was reconstructed from the code rather than from the document. It is recorded only
#                 so a stale reference found in an old branch or note can still be resolved.
#
# Blank in the "submitted" column means the table is NEW in this revision and no reviewer has seen
# it: retention, and the four across-run robustness tables.
#
# Reading this document settled a question the code could only guess at. Two retired docstrings said
# the across-run tables "extend the submitted supplement's reliability table (S9) and fit table
# (S11)" and "slot after the existing Table S12", which is easy to misread as the across-run tables
# HAVING those numbers. The document shows they belong to the single-run originals -- v1 S9 is
# "Reliability and convergent validity results for the LLM-generated responses", S11 is "CFA and SEM
# model-fit indices for the LLM-generated responses", S12 is "Overall response distributions".
SUBMITTED_SM = "Anonymized_Supplementary_Material_v1 (Text S1-S3 + Table S1-S14)"

SI_CROSSWALK = [
    # key,                         submitted,  repo-until-2026-08
    ("item_coding_scheme",         "S1",       "S13"),
    ("sample_characteristics",     "S2",       "S11"),
    ("poverty_thresholds",         "S3",       "S14"),
    ("marginalization_indicators", "S4",       "S15"),
    ("config",                     "S5",       "S10"),
    ("measurement_human",          "S6",       "S1"),
    ("htmt_human",                 "S7",       "S3"),
    ("modelfit_human",             "S8",       "S2"),
    ("measurement_LLM",            "S9",       "S4"),
    ("htmt_LLM",                   "S10",      "S6"),
    ("modelfit_LLM",               "S11",      "S5"),
    ("measurement_LLM_items",      "",         ""),
    ("retention",                  "",         "S16"),
    ("distribution_LLM",           "S12",      "S7"),
    ("structure",                  "S13",      "S8"),
    ("structure_bygroup",          "S14",      "S9"),
    ("cfa_stability",              "",         ""),
    ("verdict_stability",          "",         "SW"),
    ("quality_verdicts",           "",         ""),
    ("threshold_sensitivity",      "",         ""),
    ("group_level_contrasts",      "",         ""),
    ("human_mga",                  "",         ""),
]

TEXT_CROSSWALK = [
    # key,                          submitted,   repo-until-2026-08
    ("survey_instrument",      "Text S1",   "Table S12"),   # was wrongly a TABLE in the repo
    ("reliability_indicators", "Text S2",   ""),
    ("modelfit_indices",       "Text S3",   ""),
]

# Not in either list: the persona / measurement / insurance prompts. The repo briefly carried them
# as an SI table (and the retired addendum document as "Table S6"); they belong to the MAIN TEXT.


def number(key):
    """"S5" for the 5th TABLE, or "S1" for the 1st TEXT item.

    The two series are numbered independently, so a key must belong to exactly one of them -- which
    is why a text key raises here rather than silently continuing the table count."""
    if key in _NUM:
        return f"S{_NUM[key]}"
    if key in _TEXT_NUM:
        return f"S{_TEXT_NUM[key]}"
    raise KeyError(
        f"{key!r} is not an SI item; tables: {', '.join(_NUM)}; text: {', '.join(_TEXT_NUM)}")


def is_text(key):
    """True for a Text S<n> item, False for a Table S<n>. Raises on an unknown key."""
    if key in _TEXT_NUM:
        return True
    if key in _NUM:
        return False
    raise KeyError(f"{key!r} is not an SI item")


def label(key):
    """"Table S5", or "Text S1" for an item in the Text series."""
    return f"{'Text' if is_text(key) else 'Table'} {number(key)}"


def stem(key):
    """"Table_S5_config" / "Text_S1_survey_instrument" -- the DOCX basename.

    The series prefix is part of the name so the two independent countings cannot collide on disk:
    without it Text S1 and Table S1 would both want "S1_"."""
    return f"{'Text' if is_text(key) else 'Table'}_{number(key)}_{key}"


def docx(key):
    return OUT / f"{stem(key)}.docx"


def csv(key):
    """"SI_config.csv" -- the backing CSV, deliberately WITHOUT a number.

    A backing CSV has no caption and nobody cites it, so a number in its name buys nothing and costs
    a rename of all 21 files every time the order changes -- the exact churn this module exists to
    end. Numbering only the DOCX means a reorder touches the artifacts a reader actually sees and
    leaves the data files alone. (This also happens to be the convention build_si_tables.py already
    used for its eleven tables, so the two halves of the set now agree.)"""
    return OUT / "_data" / f"SI_{key}.csv"


def expected_filenames():
    """Every basename the full SI build should produce -- DOCX and backing CSV.

    Renumbering renames files. Rebuilding writes the new names but cannot remove the old ones, so
    without this the directory ends up holding two files that both claim to be the same table with
    different numbers -- and the stale one still carries its old number baked into its caption.

    The CSVs are included because they were the half that got missed: five builders used to mint
    numbered CSV basenames, so a reorder left stale numbered CSVs in _data/ that no DOCX matched."""
    every = [k for k, _ in TEXT_ORDER] + [k for k, _ in ORDER]
    return {f"{stem(k)}.docx" for k in every} | {csv(k).name for k in every}


def roster():
    """The numbered reading order -- Text series then Table series, as the document presents them."""
    return ([(label(k), t) for k, t in TEXT_ORDER]
            + [(label(k), t) for k, t in ORDER])
