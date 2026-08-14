"""The supplementary table numbering, in one place, as data.

Every SI number used to be a literal spread across eight builders, their docstrings, their output
filenames, the captions that cross-reference each other, and the README roster. Reordering the
supplement therefore meant hunting 112 references by hand, and the failure mode is silent: old and
new numbers overlap almost completely, so a missed "(Table S1)" does not error -- it points at a
real table that is now a different table.

So the order lives here and nowhere else. A builder asks for its label and filename by KEY, never
by number, and reordering is an edit to ORDER alone.

    from paper.si_numbering import label, stem, docx
    label("config")   # "Table S7"
    stem("config")    # "Table_S7_config"
    docx("config")    # <repo>/paper/SM/tables/Table_S7_config.docx

ORDER is the reading order the supplement is presented in, chosen 2026-08-14: the reader meets the
study design, the instrument and the sample first, then the models and elicitation parameters, and
only then any result. Within the results, the measurement model comes before what is computed under
it -- retention (S11) precedes the LLM reliability, fit and HTMT (S12-S14) because it is what
defines the item set those three are computed on.

Renumbering was authorized on 2026-08-14: the S1-S14 supplement held by reviewers belongs to the
previous, rejected submission, and this manuscript goes to a different venue. SI_CROSSWALK below
records what moved, so a reader holding either earlier set can follow. Do not delete it.
"""
from floodllm.paths import ROOT

OUT = ROOT / "paper" / "SM" / "tables"

# (key, title) in reading order. The number is the 1-based position -- never write one down.
ORDER = [
    # -- A. study design, instrument, sample ---------------------------------
    ("survey_instrument", "Survey instrument: the questionnaire as administered"),
    ("item_coding_scheme", "Item list and coding scheme"),
    ("poverty_thresholds", "Federal poverty thresholds by household size"),
    ("marginalization_indicators", "Marginalization indicators and their distribution"),
    ("sample_characteristics", "Sample characteristics of the surveyed households, MG vs NMG"),
    # -- B. models and elicitation parameters --------------------------------
    ("prompts", "Persona, measurement and flood-insurance prompts"),
    ("config", "Model configuration and elicitation protocol"),
    # -- C. measurement -------------------------------------------------------
    ("measurement_human", "Measurement model of the surveyed constructs"),
    ("modelfit_human", "Model fit, surveyed households"),
    ("htmt_human", "Discriminant validity of the surveyed constructs (HTMT)"),
    ("retention", "Per-source item retention: what each measurement model keeps"),
    ("measurement_LLM", "Measurement reliability and convergent validity, LLM-generated"),
    ("modelfit_LLM", "Model fit, LLM-generated households"),
    ("htmt_LLM", "Discriminant validity of the LLM-generated constructs (HTMT)"),
    # -- D. distribution and structural results -------------------------------
    ("distribution_LLM", "Construct-level distribution of the LLM-generated households"),
    ("structure", "Standardized structural path coefficients, pooled"),
    ("structure_bygroup", "Standardized structural path coefficients by group"),
    # -- E. across-run robustness ---------------------------------------------
    ("reliability_runs", "Reliability and convergent validity across all ten runs"),
    ("modelfit_runs", "Model fit across all ten runs"),
    ("run_range", "Run-to-run stability of the response distributions"),
    ("verdict_stability", "Agreement of the pathway comparisons across the ten runs"),
]

_NUM = {key: i for i, (key, _) in enumerate(ORDER, start=1)}
TITLE = dict(ORDER)

# What moved, for a reader holding an earlier version. "submitted" = the supplement attached to the
# previous (rejected) submission; "repo" = the numbering this repository used up to 2026-08-14.
# Blank means the table did not exist under that scheme.
#
# THE SUBMITTED SUPPLEMENT RAN S1-S14 AND NO FURTHER. That extent is what the "submitted" column is
# expressed against, so a blank there means "not in the reviewers' S1-S14 set" rather than "unknown".
# The S18-S21 numbers (and the S2/S6 replacements) in the decommissioned paper/build_new_si_doc.py
# were a provisional continuation of that set, were never published, and are not this supplement's.
#
# The four across-run tables are blank ON PURPOSE, and getting this wrong is easy: they are NEW, and
# the numbers they sit near belong to the SINGLE-RUN tables they extend. The retired docstrings said
# so in as many words -- build_run_measurement_fit "extend[s] the submitted supplement's reliability
# table (S9) and fit table (S11)", build_runrange_table "slots after the existing Table S12". So
# submitted S9/S11/S12 are measurement_LLM / modelfit_LLM / distribution_LLM, not their across-run
# successors. Crediting a new table with its predecessor's number would tell a reviewer holding the
# submitted set that they had already seen an exhibit that did not exist.
SI_CROSSWALK = [
    # key,                        submitted, repo-until-2026-08
    ("survey_instrument",         "",        "S12"),
    ("item_coding_scheme",        "",        "S13"),
    ("poverty_thresholds",        "",        "S14"),
    ("marginalization_indicators", "",       "S15"),
    ("sample_characteristics",    "S2",      "S11"),
    ("prompts",                   "",        "S6 (addendum)"),
    ("config",                    "",        "S10"),
    ("measurement_human",         "",        "S1"),
    ("modelfit_human",            "",        "S2"),
    ("htmt_human",                "",        "S3"),
    ("retention",                 "",        "S16"),
    ("measurement_LLM",           "S9",      "S4"),
    ("modelfit_LLM",              "S11",     "S5"),
    ("htmt_LLM",                  "",        "S6"),
    ("distribution_LLM",          "S12",     "S7"),
    ("structure",                 "",        "S8"),
    ("structure_bygroup",         "",        "S9"),
    ("reliability_runs",          "",        "SY / S19 (addendum)"),
    ("modelfit_runs",             "",        "SZ / S20 (addendum)"),
    ("run_range",                 "",        "SX / S18 (addendum)"),
    ("verdict_stability",         "",        "SW / S21 (addendum)"),
]


def number(key):
    """"S7" for the 7th table in ORDER."""
    try:
        return f"S{_NUM[key]}"
    except KeyError:
        raise KeyError(f"{key!r} is not an SI table; known keys: {', '.join(_NUM)}") from None


def label(key):
    """"Table S7" -- the caption label rendered into the DOCX."""
    return f"Table {number(key)}"


def stem(key):
    """"Table_S7_config" -- the DOCX basename, which carries the number a reader cites."""
    return f"Table_{number(key)}_{key}"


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
    return ({f"{stem(k)}.docx" for k, _ in ORDER}
            | {csv(k).name for k, _ in ORDER})


def roster():
    """The numbered reading order, for a README or a docstring that would otherwise drift."""
    return [(number(k), t) for k, t in ORDER]
