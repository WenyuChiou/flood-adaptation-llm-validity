"""Build the config, measurement, fit, distribution, structure and retention SI tables:
compute -> CSV -> Elsevier DOCX.

Reproducible source for the measurement / fit / discriminant-validity / distribution /
structure supplementary tables (previously built by ad-hoc scripts). Run:

    PYTHONPATH=. python -m paper.build_si_tables

Writes CSVs to paper/SM/tables/_data/ and DOCX to paper/SM/tables/.

The eleven tables built here, in the reading order they are presented in. Their NUMBERS are
deliberately absent: a number is a position in ORDER in paper/si_numbering.py, which is the one
place the supplement's order is defined. A roster repeated here with the numbers written in would
be stale the first time that order changed, and it would be stale silently -- old and new numbers
overlap almost completely, so a wrong one still points at a real table.

  config              model settings, environment, response protocol, computational workload
  measurement_human   item loadings + item mean/SD + construct alpha/CR/AVE (CFA-purified)
  htmt_human          discriminant-validity matrix
  modelfit_human      CFA + SEM x overall/MG/NMG
  retention           per-source item retention, human vs gemma (the per-source CFA exhibit)
  measurement_LLM     construct alpha/CR/AVE, gemma | sonnet
  htmt_LLM            pairwise, gemma | sonnet
  modelfit_LLM        CFA + SEM x overall/MG/NMG, gemma & sonnet
  distribution_LLM    construct + FI median/SD, gemma | sonnet (LLM only)
  structure           standardized path betas P1-P12, human | gemma | sonnet
  structure_bygroup   path betas by MG/NMG, human | gemma | sonnet

The remaining SI tables (instrument, sample, and the across-run robustness set) are built by their
own modules; si_numbering.ORDER lists the whole supplement.

Main text carries one table (the prompts, paper/build_prompts_table.py); every other
table lives in the supplement.

gemma = the survey-faithful "gemma_full37" arm: every item as fielded, tenure-routed, and scored
on the set its OWN CFA retains. sonnet = "sonnet46_nothink", elicited earlier on the 24 human-
retained items and not re-run, so it stays under the human measurement model. That asymmetry is
deliberate and is stated in the footnote of every table it affects -- see _items_note().

The gemma tables require a COMPLETE arm (all 10 runs); the retained set is a strict majority across
runs, so a partial arm yields a measurement model the finished arm does not reproduce. Set
SI_ALLOW_PARTIAL=1 to build provisional tables for inspection; do not commit them.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from floodllm.determinism import require_deterministic_hashing
require_deterministic_hashing()   # BEFORE the heavy imports; re-execs once

import csv as csvmod
import itertools
import os
import warnings

import numpy as np
import pandas as pd
from semopy import Model, calc_stats

from floodllm import config
from floodllm import reliability as R
from floodllm.personas import load_survey
from floodllm.datasets import build_survey_dataset, load_llm_dataset
from floodllm.analysis.stats_providers import (
    STRUCTURE_MODELS, _fit_columns, model_spec, ARMS, FI, compute_levels_spread,
    compute_structure_runs,
)
from floodllm.paths import ROOT
from paper.build_table_docx import make_table, _edge
# The SI numbering lives in ONE place. Ask for a label or a filename by KEY, never by number.
from paper.si_numbering import OUT, TITLE, docx, expected_filenames, label, number

warnings.filterwarnings("ignore")

CONS, ITEMS, FULL = R.CONS, R.ITEMS, R.FULL
# R.FULL is the 86-item CANDIDATE POOL the instrument was drawn from, not the instrument.
# ASKED is what was actually fielded and what an LLM arm can be asked; conflating the two
# reports the elicitation as covering 86 items when it covers 37.
ASKED = config.CONSTRUCT_ITEMS_FULL
# existing pipeline CSVs backing the structure / structure_bygroup tables
DATA = ROOT / "outputs" / "cross_model_si"
OUTD = ROOT / "paper" / "SM" / "tables" / "_data"   # CSV side; the DOCX side is si_numbering.OUT
GEMMA, SONNET = "gemma_full37", "sonnet46_nothink"
# Display names EXACTLY as the manuscript writes them: it says "Gemma 4:12B" ten times and
# "Sonnet 4.6" eight, and never the technical identifiers. A reader matching a table to the text
# should not have to work out that gemma4:12b and Gemma 4:12B are the same model. The identifiers
# survive in one place -- the configuration table -- where the identifier IS the datum.
GEMMA_NAME, SONNET_NAME = "Gemma 4:12B", "Sonnet 4.6"
CONSTRUCT_LABEL = {c: f"{FULL[c][0].lower() + FULL[c][1:].lower()} ({c})" for c in CONS}
RUNS_REQUIRED = 10

# gemma is reported from the survey-faithful arm: all 37 items as fielded, tenure-routed, purified
# on its OWN responses. sonnet stays on the 24-item arm -- it was elicited under the earlier
# instrument and has not been re-run, so its tables keep the human set and are unchanged.


def _arm_items(arm):
    """The item set THIS arm's measurement tables are built from.

    Every table below defaults to the human-purified set and filters it with `if i in df.columns`.
    That leniency is fine while both sources answer the same 24 items, and silently wrong for a
    full-instrument arm: a 37-column frame would be scored on the human items and the SI would
    report the model's reliability, fit and HTMT under the human measurement model -- the exact
    circularity the per-source design removes.

    Returns None for a committed arm, so its tables are byte-identical to what they always were."""
    if not ARMS.get(arm, {}).get("full_instrument"):
        return None
    from floodllm.analysis.retention import retained_items      # deferred: imports semopy

    _require_complete(arm)
    return retained_items(arm)


def _require_complete(arm):
    """Refuse to build a full-instrument arm's tables before every run has landed.

    The retained set is a strict majority across COMPLETE runs, so deriving it from a partially
    elicited arm gives a set the finished arm does not reproduce -- and every number in the LLM
    measurement, model-fit, HTMT and distribution tables, and in the retention table, would
    silently inherit it while looking entirely plausible.

    retention() calls this directly rather than relying on _arm_items: it goes to retention_table,
    not to retained_items, so it would otherwise be the one table buildable from a partial arm.

    (Tables are named by key here, not by number -- see paper/si_numbering.py.)"""
    from floodllm.analysis.stats_providers import _complete_runs

    if not ARMS.get(arm, {}).get("full_instrument"):
        return
    complete = _complete_runs(ARMS[arm]["checkpoint"], 937)
    if len(complete) < RUNS_REQUIRED and not os.environ.get("SI_ALLOW_PARTIAL"):
        raise RuntimeError(
            f"{arm} has {len(complete)} complete run(s) of {RUNS_REQUIRED} ({complete}). The "
            f"retained item set is a strict majority across complete runs, so tables built now "
            f"would report a measurement model the finished arm does not reproduce. Re-run when "
            f"the arm is complete, or set SI_ALLOW_PARTIAL=1 to build provisional tables that "
            f"must NOT be committed.")


SON_NOTE = f" {SONNET_NAME} is directional only (measurement below the validity thresholds)."


def _star(p):
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return ""
    return "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ""


def _cell(b, p):
    return "n.e." if (b is None or (isinstance(b, float) and np.isnan(b))) else f"{b:+.3f}{_star(p)}"


def _write(stem, header, rows):
    if not rows:
        raise ValueError(f"No data rows for {stem!r}")  # fail loud rather than a header-only table
    OUTD.mkdir(parents=True, exist_ok=True)
    p = OUTD / f"{stem}.csv"
    with open(p, "w", newline="", encoding="utf-8") as fh:  # close before make_table re-opens it (Windows)
        csvmod.writer(fh).writerows([header] + rows)
    return p


def _fit(desc, cols, df):
    """(chi2/df, CFI, TLI, RMSEA) for a model fit on df[cols]; 'n.c.' if it fails."""
    try:
        sub = df[cols].apply(pd.to_numeric, errors="coerce").dropna()
        m = Model(desc); m.fit(sub); s = calc_stats(m)
        g = lambda k: float(s[k].iloc[0]) if k in s.columns else float("nan")
        c2, do = g("chi2"), g("DoF")
        return [f"{c2/do:.2f}" if do else "n.a.", f"{g('CFI'):.3f}", f"{g('TLI'):.3f}", f"{g('RMSEA'):.3f}"]
    except Exception as exc:   # single-group non-convergence is expected; log so real bugs stay visible
        import sys
        print(f"  [_fit] failed on n={len(df)}: {exc}", file=sys.stderr)
        return ["n.c.", "n.c.", "n.c.", "n.c."]


def _cfa(df, items=None):
    """Fit the 5-factor measurement model on df; return (fitted model, std-loading lookup).

    `items` names the measurement model. None keeps the human-purified set every committed arm is
    reported under; a full-instrument arm passes its own retained set, because scoring a 37-column
    frame on the human items would report the model's reliability and fit under the HUMAN
    measurement model -- the circularity the per-source design exists to remove."""
    items = ITEMS if items is None else items
    cols = [i for c in CONS for i in items[c] if i in df.columns]
    sub = df[cols].apply(pd.to_numeric, errors="coerce").dropna()
    desc = "\n".join(f"{c} =~ {' + '.join([i for i in items[c] if i in cols])}" for c in CONS)
    m = Model(desc); m.fit(sub)
    ins = m.inspect(std_est=True)
    scol = next(c for c in ["Est. Std", "Estimate Std", "est_std"] if c in ins.columns)
    load = ins[ins["op"] == "~"]

    def loading(item, c):
        r = load[((load.lval == item) & (load.rval == c)) | ((load.lval == c) & (load.rval == item))]
        return float(pd.to_numeric(r[scol], errors="coerce").iloc[0]) if len(r) else np.nan

    return m, sub, cols, loading


# ---------------- human measurement, fit and HTMT ----------------
def measurement_human():
    df = load_survey()
    m, sub, cols, loading = _cfa(df)
    met, _ = R.metrics(df)
    rows = []
    for c in CONS:
        items = [i for i in ITEMS[c] if i in cols]
        a, cr, ave = met[c]
        for it in items:
            # Construct name and reliability are repeated on EVERY row, as the submitted
            # supplement has them. Putting them only on a construct's first row reads better in
            # one piece and breaks the moment the table splits across pages: the continued half
            # opens with blank construct and alpha columns and the reader cannot tell what they
            # are looking at. The repetition is what makes each row self-contained.
            # "Social capital (SC)", as the submitted supplement writes it. The abbreviation is
            # what every other exhibit and the manuscript itself use for the construct, so dropping
            # it here made this the one table a reader had to translate.
            rows.append([f"{FULL[c][0].upper() + FULL[c][1:].lower()} ({c})", it,
                         f"{loading(it, c):.2f}",
                         f"{sub[it].mean():.2f}", f"{sub[it].std(ddof=1):.2f}",
                         f"{a:.3f}", f"{cr:.3f}", f"{ave:.3f}"])
    _write("SI_measurement_human", ["Construct", "Survey item", "Loading", "Mean", "SD", "alpha", "CR", "AVE"], rows)
    # Split where the submitted supplement splits it -- after the 20th item -- so the two versions
    # align row for row and the difference between them can be shown as revisions.
    _render_split(rows, docx("measurement_human"), label("measurement_human"),
                      "Measurement model of the surveyed constructs: standardized factor loadings, item mean and SD, and construct reliability (n = 937).",
                      "Loadings from confirmatory factor analysis after removing low-loading items; alpha = Cronbach's alpha, CR = composite reliability, AVE = average variance extracted. Coping perception AVE (0.40) is below the 0.50 convergent-validity threshold; its coefficients are read with that caveat.",
                      left_cols=["Construct", "Survey item"],
                      top_groups=[("Item statistics", ["Loading", "Mean", "SD"]),
                                  ("Construct reliability", ["α", "CR", "AVE"])],
                      split_after=20)


def measurement_llm_items():
    """The item-level counterpart of the human measurement table, for the LLM side.

    The supplement reported the human measurement model item by item -- loading, mean, SD -- and
    the LLM side only at construct level. So a reader could see WHICH human items carry each
    construct and only that the LLM's constructs were reliable, never on what. This closes that
    asymmetry, on the items gemma's own CFA retains.

    gemma only. sonnet was elicited on the human 24 and never re-purified, so an item-level table
    for it would show the human measurement model's loadings computed on generated responses --
    the circularity the per-source design exists to remove, reintroduced one table later."""
    items = _arm_items(GEMMA)
    df = load_llm_dataset(ARMS[GEMMA]["singlerun_csv"])
    m, sub, cols, loading = _cfa(df, items=items)
    met, _ = R.metrics(df, items_by_con=items)

    dropped = {c: [i for i in ASKED[c] if i not in items[c]] for c in CONS}
    rows = []
    for c in CONS:
        keep = [i for i in items[c] if i in cols]
        a, cr, ave = met[c]
        for it in keep:
            # Row construction copied from measurement_human deliberately, because this table is
            # read against that one. It used to write the construct and its reliability only on a
            # block's first row and leave the rest blank, which is the layout that table's own
            # comment argues against -- a split across pages opens the continued half with blank
            # construct and alpha columns -- and it labelled the construct "Social Capital" where
            # every other exhibit and the manuscript write "Social capital (SC)". Two tables meant
            # to be compared row for row disagreed on both.
            rows.append([f"{FULL[c][0].upper() + FULL[c][1:].lower()} ({c})", it,
                         f"{loading(it, c):.2f}",
                         f"{sub[it].mean():.2f}", f"{sub[it].std(ddof=1):.2f}",
                         f"{a:.3f}", f"{cr:.3f}", f"{ave:.3f}"])
    _write("SI_measurement_LLM_items",
           ["Construct", "Survey item", "Loading", "Mean", "SD", "alpha", "CR", "AVE"], rows)

    n_keep = sum(len(v) for v in items.values())
    n_drop = sum(len(v) for v in dropped.values())
    per_con = "; ".join(f"{c} {len(dropped[c])}" for c in CONS if dropped[c])
    _render_two_level(rows, docx("measurement_LLM_items"), label("measurement_LLM_items"),
                      "Measurement model of the LLM-generated constructs: standardized factor "
                      "loadings, item mean and SD, and construct reliability (gemma4:12b, "
                      "n = 937).",
                      f"The counterpart of the surveyed households' measurement table, computed on "
                      f"the {n_keep} of {len(ASKED[CONS[0]]) and sum(len(v) for v in ASKED.values())} "
                      f"fielded items that gemma4:12b's OWN confirmatory factor analysis retains "
                      f"under the criterion the manuscript states (standardized loading >= 0.40, "
                      f"iteratively dropping the lowest sub-threshold item). {n_drop} items were "
                      f"dropped ({per_con}); which items, and how they compare with the surveyed "
                      f"households' retained set, is reported separately. alpha = Cronbach's alpha, "
                      f"CR = composite reliability, AVE = average variance extracted. Reliability "
                      f"here EXCEEDS the surveyed households' on four of five constructs, which is "
                      f"not a quality advantage: unusually high internal consistency is what "
                      f"compressed, more uniform responding produces, and it sits alongside a "
                      f"measurement model that does not fit. Shown for gemma4:12b only -- "
                      f"claude-sonnet-4-6 was elicited on the human-retained items and never "
                      f"re-purified, so an item-level table for it would report the human "
                      f"measurement model rather than its own.",
                      left_cols=["Construct", "Survey item"],
                      top_groups=[("Item statistics", ["Loading", "Mean", "SD"]),
                                  ("Construct reliability", ["α", "CR", "AVE"])])


def modelfit_human():
    hs = build_survey_dataset(grouping="mgnmg")
    mdesc = "\n".join(f"{c} =~ {' + '.join([i for i in ITEMS[c] if i in hs.columns])}" for c in CONS)
    icols = [i for c in CONS for i in ITEMS[c] if i in hs.columns]
    fcols = _fit_columns("fe", hs)
    groups = [("Overall", hs), ("MG", hs[hs.group == "MG"]), ("NMG", hs[hs.group == "NMG"])]
    rows = []
    for mlab, desc, cols in [("Measurement (CFA)", mdesc, icols), ("Structural (SEM)", STRUCTURE_MODELS["fe"]["desc"], fcols)]:
        for glab, d in groups:
            r = _fit(desc, cols, d)
            rows.append([mlab, f"{glab} (n={len(d[cols].apply(pd.to_numeric, errors='coerce').dropna())})"] + r)
    _write("SI_modelfit_human", ["Model", "Group", "chi2/df", "CFI", "TLI", "RMSEA"], rows)
    _render_two_level(rows, docx("modelfit_human"), label("modelfit_human"),
                      "Model fit of the measurement and structural models, overall and by group (surveyed households).",
                      "CFA = measurement model, SEM = structural (12-path) model; MG = marginalized, NMG = non-marginalized. Acceptable fit: CFI/TLI > 0.90, RMSEA < 0.08. MG chi-square/df is lower because chi-square scales with sample size.",
                      left_cols=["Model", "Group"], top_groups=[("Model fit", ["χ²/df", "CFI", "TLI", "RMSEA"])])


# HTMT IS REPORTED AS AN ABSOLUTE VALUE, matching the submitted supplement and the convention the
# 0.85 criterion is stated against -- HTMT is a redundancy test, and a wrong-signed trait
# correlation passes it trivially rather than meaningfully. The sign is NOT discarded: it is
# substantive here, because gemma relates threat perception to the other constructs in the opposite
# direction from the surveyed households, and a bare magnitude hides that. _negative_pairs names
# them for the footnote so the criterion and the finding can both be reported.
def _negative_pairs(h, name):
    neg = [(a, b, v) for (a, b), v in h.items() if v == v and v < 0]
    if not neg:
        return ""
    neg.sort(key=lambda t: t[2])
    listed = ", ".join(f"{a}-{b} ({v:+.2f})" for a, b, v in neg)
    return (f" The underlying ratio is NEGATIVE for {name} on {listed}: the criterion is a "
            f"redundancy bound and is met trivially at a wrong-signed correlation, so those pairs "
            f"are not evidence of discriminant validity.")


def _htmt_matrix_rows(df):
    h = R.htmt(df)
    rows = []
    for i, ci in enumerate(CONS):
        row = [ci]
        for j, cj in enumerate(CONS):
            v = h.get((cj, ci), h.get((ci, cj), float("nan")))
            row.append(f"{abs(v):.2f}" if j < i else ("1.00" if j == i else ""))
        rows.append(row)
    return rows, h


def htmt_human():
    rows, h = _htmt_matrix_rows(load_survey())
    _write("SI_htmt_human", [""] + CONS, rows)
    _render_two_level(rows, docx("htmt_human"), label("htmt_human"),
                      "Discriminant validity of the surveyed constructs: heterotrait-monotrait (HTMT) ratios (n = 937).",
                      "HTMT below 0.85 indicates discriminant validity; the maximum is 0.76 (social capital with place attachment). Diagonal = 1.",
                      left_cols=[""], top_groups=[("HTMT ratios", CONS)])


# ---------------- LLM measurement, fit and HTMT ----------------
def _llm_dfs():
    return {"gemma": load_llm_dataset(ARMS[GEMMA]["singlerun_csv"]),
            "sonnet": load_llm_dataset(ARMS[SONNET]["singlerun_csv"])}


def _llm_items():
    """{key: item set} for the LLM-side tables -- None where the arm keeps the human set."""
    return {"gemma": _arm_items(GEMMA), "sonnet": _arm_items(SONNET)}


def _items_note():
    """State which measurement model each column is under. Without this the two columns look
    comparable item-for-item, and they are not: gemma answered all 37 items and is scored on the
    set its own CFA retains, sonnet answered the human-purified 24 and is scored on those."""
    it = _llm_items()
    part = []
    # NB: the loop variable is `name`, not `label` -- `label` is si_numbering.label() here.
    for key, name in (("gemma", GEMMA_NAME), ("sonnet", SONNET_NAME)):
        if it[key] is None:
            part.append(f"{name} was elicited on the {sum(len(v) for v in ITEMS.values())} "
                        f"human-retained items and is scored on those")
        else:
            n = sum(len(v) for v in it[key].values())
            full = sum(len(v) for v in ASKED.values())
            part.append(f"{name} was elicited on all {full} fielded items and is scored on the "
                        f"{n} its own CFA retains ({label('retention')})")
    return "Item sets differ by design: " + "; ".join(part) + "."


# The footnotes below are COMPUTED from the rows, not written from memory. They used to assert
# specific numbers ("coping AVE 0.43 the exception", "maximum 0.62"), which were true of the
# 24-item arm and silently false the moment the arm's own retained set changed the fit. A footnote
# that contradicts the table above it is the kind of error a reviewer finds and an author does not.
#  (`name`, not `label`: `label` is si_numbering.label() at module scope and must not be shadowed.)
def _validity_note(met, name):
    bad = [c for c in CONS if met[c][0] < 0.60 or met[c][1] < 0.60 or met[c][2] < 0.50]
    if not bad:
        return f"{name} meets every threshold on all {len(CONS)} constructs"
    detail = "; ".join(f"{c} (α {met[c][0]:.2f}, CR {met[c][1]:.2f}, AVE {met[c][2]:.2f})" for c in bad)
    return (f"{name} misses a threshold on {len(bad)} of {len(CONS)} construct"
            f"{'s' if len(bad) > 1 else ''}: {detail}")


def _htmt_note(h, name):
    # max() over values containing NaN returns whatever the iteration order puts first, and
    # `nan < 0.85` is False, so an unfiltered NaN would print "fails (maximum nan)" in a
    # published footnote. Drop non-finite pairs and say so rather than assert a verdict.
    finite = {k: v for k, v in h.items() if v == v and abs(v) != float("inf")}
    if not finite:
        return f"{name} could not be evaluated (no HTMT ratio was estimable)"
    # The maximum must be by ABSOLUTE value, because that is what the table prints and what the
    # 0.85 criterion is applied to. Taking the signed maximum would name a different pair from the
    # largest number in the table above it.
    (a, b), v = max(finite.items(), key=lambda kv: abs(kv[1]))
    v = abs(v)
    note = f"{name} {'holds' if v < 0.85 else 'fails'} (maximum {v:.2f}, {a} with {b})"
    return note if len(finite) == len(h) else f"{note}; {len(h) - len(finite)} pair(s) not estimable"


def _fit_note(rows, name):
    """The Overall-group CFA and SEM fit for one model, read back off the rendered rows.

    `name` is matched against the FIRST COLUMN of the rendered rows, which holds the display label
    the table's own header uses. Called with the raw model identifier instead, the lookup matched
    nothing and the footnote rendered as the bare sentence "gemma4:12b overall: ." -- an empty
    claim in a published supplement, which no test could catch because the string was non-empty."""
    got = {r[1]: r for r in rows if r[0] == name and r[2] == "Overall"}
    if not got:
        raise ValueError(
            f"no Overall rows for {name!r}; the rendered rows label the models "
            f"{sorted({r[0] for r in rows})}. Match the label the table prints, or the footnote "
            f"reports fit for a model that is not in it.")
    parts = []
    for mlab in ("CFA", "SEM"):
        r = got.get(mlab)
        if r:
            parts.append(f"{mlab} CFI {r[4]}, RMSEA {r[6]}" if r[4] != "n.c."
                         else f"{mlab} did not converge")
    return f"{name} overall: " + "; ".join(parts)


def _runs_band(arm):
    """({construct: {stat: (min, max)}}, {(model, group): {stat: (min, max)}}) across the arm's runs.

    The reported number stays the single run the whole supplement reports; this supplies its band.
    Three separate exhibits used to carry these ranges, which meant every reliability and fit value
    appeared twice in the supplement -- once bare, once bracketed -- and the reader had to match
    them up by name. Inline is the same information in one place."""
    from floodllm.analysis.run_stability import compute_measurement_fit_runs

    meas, fit = compute_measurement_fit_runs(arm, "fe", items_by_con=_arm_items(arm))
    m = {r.construct: {"alpha": (r.alpha_min, r.alpha_max), "cr": (r.cr_min, r.cr_max),
                       "ave": (r.ave_min, r.ave_max)} for r in meas.itertuples(index=False)}
    f = {(r.model, r.group): {"chi2df": (r.chi2df_min, r.chi2df_max), "CFI": (r.CFI_min, r.CFI_max),
                              "TLI": (r.TLI_min, r.TLI_max), "RMSEA": (r.RMSEA_min, r.RMSEA_max)}
         for r in fit.itertuples(index=False)}
    return m, f


def _banded(v, band, fmt="{:.3f}", tol=5e-4):
    """"0.874 [0.852, 0.877]", or a bare value where the ten runs agreed to the printed precision.

    A bracket that repeats the value adds a column of noise and hides the rows where the runs
    genuinely disagreed, so it is only printed when it says something."""
    if band is None or band[0] != band[0] or abs(band[1] - band[0]) < tol:
        return fmt.format(v)
    return f"{fmt.format(v)} [{fmt.format(band[0])}, {fmt.format(band[1])}]"


def measurement_llm(dfs):
    it = _llm_items()
    met = {k: R.metrics(d, items_by_con=it[k] or ITEMS)[0] for k, d in dfs.items()}
    gb, _ = _runs_band(GEMMA)
    sb, _ = _runs_band(SONNET)
    rows = []
    for c in CONS:
        g, s = met["gemma"][c], met["sonnet"][c]
        gbc, sbc = gb.get(c, {}), sb.get(c, {})
        rows.append([CONSTRUCT_LABEL[c],
                     _banded(g[0], gbc.get("alpha")), _banded(g[1], gbc.get("cr")),
                     _banded(g[2], gbc.get("ave")),
                     _banded(s[0], sbc.get("alpha")), _banded(s[1], sbc.get("cr")),
                     _banded(s[2], sbc.get("ave"))])
    _write("SI_measurement_LLM", ["Construct", "Gemma alpha", "Gemma CR", "Gemma AVE",
                                  "Sonnet alpha", "Sonnet CR", "Sonnet AVE"], rows)
    _render_two_level(rows, docx("measurement_LLM"), label("measurement_LLM"),
                      "Measurement reliability and convergent validity of the LLM-generated constructs (construct level).",
                      "alpha = Cronbach's alpha, CR = composite reliability, AVE = average "
                      "variance extracted; thresholds alpha/CR >= 0.60, AVE >= 0.50. Each value is "
                      "from the single generated dataset reported throughout, with the [minimum, "
                      "maximum] across the ten independent runs where those differed at the printed "
                      "precision; a bare value took the same figure in all ten. "
                      + _validity_note(met["gemma"], GEMMA_NAME) + ". "
                      + _validity_note(met["sonnet"], SONNET_NAME) + ". "
                      + _items_note() + SON_NOTE,
                      left_cols=["Construct"], top_groups=[(GEMMA_NAME, ["α", "CR", "AVE"]), (SONNET_NAME, ["α", "CR", "AVE"])])


def modelfit_llm(dfs):
    it = _llm_items()
    rows = []
    name = {"gemma": GEMMA_NAME, "sonnet": SONNET_NAME}
    for k, d in dfs.items():
        items = it[k] or ITEMS
        mdesc = "\n".join(f"{c} =~ {' + '.join([i for i in items[c] if i in d.columns])}" for c in CONS)
        icols = [i for c in CONS for i in items[c] if i in d.columns]
        fcols = _fit_columns("fe", d, items_by_con=it[k])
        # The SEM description carries a measurement half too, so it has to follow the arm's item
        # set as well. Passing the human desc alongside the arm's columns fails outright
        # ("Variables ... are missing from data") and every SEM row silently becomes "n.c.".
        sdesc = model_spec("fe", items_by_con=it[k])["desc"]
        _, fb = _runs_band(GEMMA if k == "gemma" else SONNET)
        for mlab, desc, cols in [("CFA", mdesc, icols), ("SEM", sdesc, fcols)]:
            for glab, sub in [("Overall", d), ("MG", d[d.group == "MG"]), ("NMG", d[d.group == "NMG"])]:
                b = fb.get((mlab, glab), {})
                cells = []
                for v, stat, f in zip(_fit(desc, cols, sub),
                                      ("chi2df", "CFI", "TLI", "RMSEA"),
                                      ("{:.2f}", "{:.3f}", "{:.3f}", "{:.3f}")):
                    cells.append(v if v == "n.c." else
                                 _banded(float(v), b.get(stat), f,
                                         tol=5e-3 if stat == "chi2df" else 5e-4))
                rows.append([name[k], mlab, glab] + cells)
    _write("SI_modelfit_LLM", ["LLM", "Model", "Group", "chi2/df", "CFI", "TLI", "RMSEA"], rows)
    _render_two_level(rows, docx("modelfit_LLM"), label("modelfit_LLM"),
                      "Model fit of the LLM-generated measurement and structural models, overall and by group.",
                      "CFA = measurement model, SEM = structural model; MG = marginalized, NMG = non-marginalized. "
                      f"Acceptable fit: CFI/TLI > 0.90, RMSEA < 0.08; the surveyed reference is "
                      f"CFI 0.934, RMSEA 0.058 ({label('modelfit_human')}). Each index is from the "
                      f"single generated dataset reported throughout, bracketed with the [minimum, "
                      f"maximum] across the ten independent runs where those differed at the "
                      f"printed precision. "
                      + _fit_note(rows, GEMMA_NAME) + ". " + _fit_note(rows, SONNET_NAME) + ". "
                      + _items_note() + SON_NOTE,
                      left_cols=["LLM", "Model", "Group"], top_groups=[("Model fit", ["χ²/df", "CFI", "TLI", "RMSEA"])])


def htmt_llm(dfs):
    it = _llm_items()
    hg = R.htmt(dfs["gemma"], items_by_con=it["gemma"] or ITEMS)
    hs = R.htmt(dfs["sonnet"], items_by_con=it["sonnet"] or ITEMS)
    rows = [[f"{a}-{b}", f"{abs(hg[(a, b)]):.2f}", f"{abs(hs[(a, b)]):.2f}"]
            for a, b in itertools.combinations(CONS, 2)]
    _write("SI_htmt_LLM", ["Pair", "gemma", "sonnet"], rows)
    _render_two_level(rows, docx("htmt_LLM"), label("htmt_LLM"),
                      "Discriminant validity of the LLM-generated constructs: heterotrait-monotrait (HTMT) ratios.",
                      "HTMT below 0.85 indicates discriminant validity; ratios are reported as "
                      "absolute values. "
                      + _htmt_note(hg, GEMMA_NAME) + "; " + _htmt_note(hs, SONNET_NAME) + "."
                      + _negative_pairs(hg, GEMMA_NAME) + _negative_pairs(hs, SONNET_NAME)
                      + " " + _items_note() + SON_NOTE,
                      left_cols=["Construct pair"], top_groups=[("HTMT ratio", [GEMMA_NAME, SONNET_NAME])])


# ---------------- LLM distribution ----------------
def _human_levels():
    """{construct: (median, SD)} for the surveyed households, on the human-retained items.

    The reference the LLM columns are compared against. Computed from the same survey frame the
    measurement tables use, so the two cannot disagree about what the human distribution is."""
    df = build_survey_dataset(grouping="mgnmg")
    out = {}
    for c in CONS:
        cols = [i for i in ITEMS[c] if i in df.columns]
        sc = df[cols].apply(pd.to_numeric, errors="coerce").mean(axis=1).dropna()
        out[c] = (float(np.median(sc)), float(sc.std(ddof=1)))
    fi = pd.to_numeric(df[FI], errors="coerce").dropna() if FI in df.columns else None
    if fi is None or fi.empty:
        raise RuntimeError(f"the human frame has no usable {FI} column, so the reference "
                           f"distribution for flood insurance cannot be reported")
    out[FI] = (float(np.median(fi)), float(fi.std(ddof=1)))
    return out


def distribution_llm():
    def per_model(arm):
        # ai_items is NOT optional for a full-instrument arm. Omitting it scores the model's
        # construct composites on the HUMAN item set while the measurement tables next to it are
        # scored on the arm's own retained set -- so this table and those would describe different
        # constructs under the same names, and this one would carry the circularity the per-source
        # design exists to remove. It was omitted; passing it also (correctly) puts this table
        # behind the completeness gate, since its numbers now depend on the retained set.
        items = _arm_items(arm)
        ls = compute_levels_spread(arm, ai_items=items)
        # MEAN, not median (author direction 2026-08-20). The manuscript compares the surveyed and
        # generated responses on means and standard deviations, and Fig. 7 draws a mean line with a
        # mean +/- 1 SD whisker; a table of medians beside that prose and that figure makes the
        # reader convert between two centre statistics to check one claim.
        med = {r.construct: (r.ai_mean, r.ai_sd) for r in ls.itertuples(index=False)}
        # The reported number is the run the whole supplement reports; the ten runs give it a
        # band. The path tables already carry theirs inline and this one did not, so the same
        # class of statistic was presented two different ways and its band lived in a separate
        # exhibit a reader had to match up by eye.
        from floodllm.analysis.stats_providers import compute_levels_spread_runs
        # Mean and SD only. The SD ratio was carried here too and rendered nowhere -- the
        # manuscript compares the two sources on means and standard deviations, not on a ratio
        # (author direction), so a ratio computed beside them invites a later edit to print a
        # statistic the paper does not use.
        band = {r.construct: {"mean": (r.ai_mean_min, r.ai_mean_max),
                              "sd": (r.ai_sd_min, r.ai_sd_max)}
                for r in compute_levels_spread_runs(arm, ai_items=items).itertuples(index=False)}
        ai = pd.read_csv(ARMS[arm]["singlerun_csv"])
        # arms disagree on the outcome column name; presence is not enough (an all-NaN column
        # of the preferred name would win and the mean would be computed on nothing)
        fi_col = next(c for c in config.INSURANCE_LLM_COLS
                      if c in ai.columns and ai[c].notna().any())
        fi = pd.to_numeric(ai[fi_col], errors="coerce").dropna()
        med[FI] = (float(np.mean(fi)), float(np.std(fi, ddof=1)))
        return med, band
    (g, gband), (s, sband) = per_model(GEMMA), per_model(SONNET)
    # The surveyed households are deliberately NOT tabulated here (author decision 2026-08-16):
    # Fig. 7 plots both sources together and is where the comparison is made, so this table carries
    # the generated values to a precision the figure cannot be read to. Their SDs are still quoted
    # in the footnote -- without them the compression claim has no referent on the page at all, and
    # the reader would have to hold the figure in mind to read a column of bare numbers.
    hum = _human_levels()

    def cell(v, arm_band, c, stat):
        """A statistic with its ten-run [min, max], ALWAYS shown.

        An earlier version omitted the bracket where the ten runs agreed, to keep
        "3.75 [3.75, 3.75]" from filling a column. That made absence carry meaning, which only
        works if the reader knows the convention -- and a missing bracket reads as "not computed"
        at least as readily as "did not vary". Printing it every time says the same thing without
        requiring the footnote to be read first.

        FI is the one exception and keeps a bare value: it is a single elicited item rather than a
        construct composite, so it is not refitted per run and has no range to report."""
        b = (arm_band.get(c) or {}).get(stat)
        if b is None or b[0] != b[0]:
            return f"{v:.2f}"
        return f"{v:.2f} [{b[0]:.2f}, {b[1]:.2f}]"

    rows = []
    for c in CONS + [FI]:
        gm, gs = g[c]; sm, ss = s[c]
        rows.append([CONSTRUCT_LABEL.get(c, "flood insurance willingness (FI)"),
                     cell(gm, gband, c, "mean"), cell(gs, gband, c, "sd"),
                     cell(sm, sband, c, "mean"), cell(ss, sband, c, "sd")])
    # How far the reported mean could have moved had a different run been reported. COMPUTED, not
    # asserted: the sentence this feeds used to say the medians were identical in all ten runs,
    # which was true of medians and would have been quietly false the moment the statistic changed.
    widest = max((b[1] - b[0]) for arm_band in (gband, sband)
                 for b in (v["mean"] for v in arm_band.values()))
    _write("SI_distribution_LLM",
           ["Variable", "Gemma mean", "Gemma SD", "Sonnet mean", "Sonnet SD"], rows)
    _render_two_level(rows, docx("distribution_LLM"), label("distribution_LLM"),
                      "Overall response distributions of the decision factors and flood insurance "
                      "willingness in the LLM-generated households, with the across-run range.",
                      f"Mean and SD of each generated household's construct composite, computed "
                      f"on the item set each model's own measurement model retains. The surveyed "
                      f"households are plotted alongside these in Fig. 7, which is where the "
                      f"comparison is made; this table supplies the generated values to a "
                      f"precision the figure cannot be read to. For reference, the surveyed SDs "
                      f"are {', '.join(f'{hum[c][1]:.2f} ({c})' for c in CONS)} and "
                      f"{hum[FI][1]:.2f} (FI): the generated responses vary far less between "
                      f"households on four of five constructs, most sharply on social capital. "
                      f"Each bracket is the smallest and largest value that statistic took across "
                      f"the ten independent runs, so neither the levels nor the spreads depend on "
                      f"which run is reported: no mean moves by more than {widest:.2f} of a scale "
                      f"point across all ten. Flood insurance willingness carries no bracket "
                      f"because it is a single elicited item rather than a construct composite and "
                      f"is not refitted per run. " + _items_note() + SON_NOTE,
                      left_cols=["Variable"],
                      top_groups=[(GEMMA_NAME, ["mean [min, max]", "SD [min, max]"]),
                                  (SONNET_NAME, ["mean [min, max]", "SD [min, max]"])])


# ---------------- structural paths, pooled and by group ----------------
def _runs_betas(arm):
    """{path_num: row} for an arm: the RUN-1 estimate plus the [min, max] across all ten runs.

    The ten runs exist to characterise the model's stochastic uncertainty, not to be pooled into
    an estimator. So the reported number is one run's -- the same run the distributional tables
    report -- and the ten give it an uncertainty band. That keeps every LLM exhibit describing ONE
    dataset: the distributions in the levels tables and the paths here come from the same 937
    generated households. A median across runs would not; it corresponds to no dataset that was
    ever generated, and "which run produced this table?" would have no answer.

    The band is doing real work. On FE -> SP run 1 draws -0.027 and reports the path as absent,
    while the other nine runs are stronger and the range reaches -0.136. Reporting run 1 WITH the
    range says exactly that; reporting the median would have hidden that run 1 disagreed with the
    rest. The per-path count of agreeing runs is in the verdict-stability table."""
    runs = compute_structure_runs(arm, "fe").set_index("path_num")
    from floodllm.analysis.stats_providers import _with_ins, fit_structure_betas

    df = _with_ins(load_llm_dataset(ARMS[arm]["singlerun_csv"]))
    betas, pvals, _ = fit_structure_betas(df, "fe", items_by_con=_arm_items(arm))
    runs["run1_beta"] = [betas.get((r.iv, r.dv), np.nan) for r in runs.itertuples()]
    runs["run1_p"] = [pvals.get((r.iv, r.dv), np.nan) for r in runs.itertuples()]
    return runs


def _beta_and_range(row, src):
    """('-0.027', '[-0.136, -0.027]') -- the reported run's estimate and the ten-run band."""
    if src == "human":
        return _cell(row.human_beta, row.human_p), ""
    return (_cell(row.run1_beta, row.run1_p),
            f"[{row.ai_beta_min:+.3f}, {row.ai_beta_max:+.3f}]")


def structure_pooled():
    paths = STRUCTURE_MODELS["fe"]["paths"]
    g, s = _runs_betas(GEMMA), _runs_betas(SONNET)
    n_runs = int(g["n_runs"].iloc[0])
    rows = []
    for pn in range(1, len(paths) + 1):
        iv, dv = paths[pn - 1]
        gb, gr = _beta_and_range(g.loc[pn], "ai")
        sb, sr = _beta_and_range(s.loc[pn], "ai")
        hb, _ = _beta_and_range(g.loc[pn], "human")     # the human fit is the same in either frame
        rows.append([f"P{pn}", f"{iv} → {dv}", hb, gb, gr, sb, sr])
    _write("SI_structure", ["Path", "Relation", "Human", "gemma", "gemma range",
                            "sonnet", "sonnet range"], rows)
    _render_two_level(rows, docx("structure"), label("structure"),
                      "Standardized structural path coefficients, surveyed versus LLM-generated households (pooled 12-path model).",
                      f"beta = standardized coefficient; *** p<.001, ** p<.01, * p<.05. Human "
                      f"n = 937. Each LLM beta is from the SAME single generated dataset the "
                      f"distributional tables report, so every LLM exhibit describes one set of "
                      f"937 generated households. The bracket is the [minimum, maximum] of that "
                      f"path across all {n_runs} independently generated runs, which is what the "
                      f"repeated runs were generated to establish: how far a coefficient moves "
                      f"under the model's own stochasticity. A path whose range crosses zero is "
                      f"not established by any one run; the per-path count of runs agreeing on the "
                      f"verdict is reported separately. Read by sign and existence; the human and "
                      f"LLM scales are not directly comparable." + SON_NOTE,
                      left_cols=["Path", "Relation"],
                      top_groups=[("Human", ["β"]),
                                  (GEMMA_NAME, ["β", f"[min, max] of {n_runs}"]),
                                  (SONNET_NAME, ["β", f"[min, max] of {n_runs}"])])


def _render_split(rows, out_path, table_label, caption, footnote, left_cols, top_groups,
                  split_after):
    """Two tables under one caption, the second repeating the header and marked "(continued)".

    Renders each half with the existing single-table renderer and splices the second document's
    body into the first, rather than restructuring that renderer. It is the one piece of table
    plumbing every exhibit depends on; a long table paginating badly is not worth the risk of
    breaking it, and an attempt to thread a split through it left the function half-indented.

    The break point matches the submitted supplement's, so the two versions stay comparable row for
    row -- which is what makes a tracked-changes diff possible at all."""
    import tempfile
    from copy import deepcopy
    from pathlib import Path

    from docx import Document

    head, tail = rows[:split_after], rows[split_after:]
    with tempfile.TemporaryDirectory() as td:
        a = Path(td) / "a.docx"
        b = Path(td) / "b.docx"
        _render_two_level(head, a, table_label, caption, "", left_cols, top_groups)
        _render_two_level(tail, b, f"{table_label} (continued)", caption, footnote,
                          left_cols, top_groups)
        doc, second = Document(str(a)), Document(str(b))
        doc.add_paragraph()
        for child in second.element.body.iterchildren():
            if child.tag.endswith("}sectPr"):
                continue
            doc.element.body.append(deepcopy(child))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        doc.save(out_path)
    return out_path.name


def _render_two_level(rows, out_path, table_label, caption, footnote, left_cols, top_groups):
    """Elsevier 3-line DOCX with a TWO-LEVEL column header: row 0 = group names
    (each spanning its sub-columns, with a straddle rule), row 1 = sub-labels.
    left_cols are vertically merged across both header rows. top_groups =
    [(name, [sub, sub]), ...]. rows = data rows aligned to left_cols + flattened subs.

    table_label is the rendered caption label, e.g. si_numbering.label("config"). It is a
    positional argument (other builders import this function and pass it positionally); it is NOT
    named `label` so that si_numbering.label stays reachable inside this module."""
    from docx import Document
    from docx.shared import Pt, Inches
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.table import WD_TABLE_ALIGNMENT

    nL = len(left_cols)
    ncols = nL + sum(len(s) for _, s in top_groups)
    doc = Document()
    sec = doc.sections[0]; sec.page_width = Inches(8.5); sec.page_height = Inches(11)
    for m in ("top_margin", "bottom_margin", "left_margin", "right_margin"):
        setattr(sec, m, Inches(1))
    doc.styles["Normal"].font.name = "Times New Roman"; doc.styles["Normal"].font.size = Pt(9)
    cap = doc.add_paragraph()
    r = cap.add_run(f"{table_label}. "); r.bold = True; r.font.size = Pt(9)
    cap.add_run(caption).font.size = Pt(9)

    t = doc.add_table(rows=2 + len(rows), cols=ncols); t.alignment = WD_TABLE_ALIGNMENT.CENTER
    # header row 0: left cols (merged down) + group names (merged across subs)
    ci = 0
    left_cells = []
    for name in left_cols:
        c = t.cell(0, ci).merge(t.cell(1, ci)); c.text = name; left_cells.append(ci); ci += 1
    group_starts = []
    for name, subs in top_groups:
        c = t.cell(0, ci)
        if len(subs) > 1:
            c = c.merge(t.cell(0, ci + len(subs) - 1))
        c.text = name; group_starts.append((ci, len(subs)))
        for k, sub in enumerate(subs):
            t.cell(1, ci + k).text = sub
        ci += len(subs)
    # data
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            t.cell(2 + i, j).text = str(v)
    # style + 3-line borders (top rule, straddle rules under group names, rule under sub-labels, bottom rule)
    last = len(t.rows) - 1
    for ri, rowcells in enumerate(t.rows):
        for ci2, cell in enumerate(rowcells.cells):
            for p in cell.paragraphs:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if ci2 < nL else WD_ALIGN_PARAGRAPH.CENTER
                for run in p.runs:
                    run.font.size = Pt(8.5); run.font.name = "Times New Roman"
                    if ri <= 1:
                        run.bold = True
            _edge(cell, 'left', False); _edge(cell, 'right', False)
    for ci_ in left_cells:            # left header cells: top rule + rule under header
        _edge(t.cell(0, ci_), 'top', True); _edge(t.cell(0, ci_), 'bottom', True)
    for gc, span in group_starts:     # group-name cells: top rule + straddle rule
        _edge(t.cell(0, gc), 'top', True); _edge(t.cell(0, gc), 'bottom', True)
    for j in range(nL, ncols):        # sub-label row: rule under the header
        _edge(t.cell(1, j), 'top', False); _edge(t.cell(1, j), 'bottom', True)
    for i in range(len(rows)):        # data rows: only the last gets a bottom rule
        for j in range(ncols):
            _edge(t.cell(2 + i, j), 'top', False); _edge(t.cell(2 + i, j), 'bottom', 2 + i == last)
    if footnote:
        # PiDS/Elsevier: table footnotes are labelled "Notes: ..." (below the table, italic).
        note = footnote if footnote.lower().lstrip().startswith("note") else f"Notes: {footnote}"
        fp = doc.add_paragraph(); fr = fp.add_run(note); fr.italic = True; fr.font.size = Pt(8)
    out_path.parent.mkdir(parents=True, exist_ok=True); doc.save(out_path)
    return out_path.name


def structure_bygroup():
    """Per-group betas, on the same median-across-runs basis as the pooled table.

    It read a pipeline CSV holding one run's estimate and NO range. The estimate stays the
    reported run's; what was missing is the band. Within MG that band matters more than it does
    pooled: n = 148 is power-limited and a path can be non-estimable in some runs, so a lone
    number there is the least reliable in the supplement and the widest range is the honest way
    to say so."""
    from floodllm.analysis.stats_providers import compute_equity_runs

    paths = {i + 1: (iv, dv) for i, (iv, dv) in enumerate(STRUCTURE_MODELS["fe"]["paths"])}

    from floodllm.analysis.stats_providers import compute_equity

    def by_group(arm):
        """(run-1 point estimates, across-run range) keyed by (group, path_num).

        Two sources on purpose: the reported number is the single dataset reported everywhere
        else, and the band comes from the ten runs. compute_equity_runs' own ai_beta is the
        median across runs and is deliberately NOT used as the estimate here."""
        items = _arm_items(arm)
        one = compute_equity(arm, "fe", ai_items=items)
        one = one[one["section"].eq("structure") & one["path_num"].notna()]
        band = compute_equity_runs(arm, "fe", ai_items=items)
        band = band[band["section"].eq("structure") & band["path_num"].notna()]
        return ({(r.group, int(r.path_num)): r for r in one.itertuples(index=False)},
                {(r.group, int(r.path_num)): r for r in band.itertuples(index=False)})

    (g1, gb), (s1, sb) = by_group(GEMMA), by_group(SONNET)
    n_runs = max((int(r.n_runs) for r in list(gb.values()) + list(sb.values())), default=1)

    def cell(one, band, pn, grp, src):
        r = one.get((grp, pn))
        if r is None:
            return "n.e."
        if src == "human":
            return _cell(r.human_beta, r.human_p)
        base = _cell(r.ai_beta, r.ai_p)
        b = band.get((grp, pn))
        if base == "n.e." or b is None or b.ai_beta_min != b.ai_beta_min:
            return base
        return f"{base} [{b.ai_beta_min:+.3f}, {b.ai_beta_max:+.3f}]"

    rows = []
    for pn in range(1, 13):
        iv, dv = paths[pn]
        rows.append([f"P{pn}", f"{iv} → {dv}",
                     cell(g1, gb, pn, "MG", "human"), cell(g1, gb, pn, "NMG", "human"),
                     cell(g1, gb, pn, "MG", "ai"), cell(g1, gb, pn, "NMG", "ai"),
                     cell(s1, sb, pn, "MG", "ai"), cell(s1, sb, pn, "NMG", "ai")])
    _write("SI_structure_bygroup", ["Path", "Relation", "Human_MG", "Human_NMG",
                                    "gemma_MG", "gemma_NMG", "sonnet_MG", "sonnet_NMG"], rows)
    _render_two_level(rows, docx("structure_bygroup"), label("structure_bygroup"),
                      "Standardized structural path coefficients by group (marginalized MG vs non-marginalized NMG), surveyed versus LLM-generated households.",
                      f"beta = standardized coefficient; *** p<.001, ** p<.01, * p<.05; n.e. = "
                      f"non-estimable. Each LLM beta is from the single generated dataset reported "
                      f"throughout; the bracket is the [minimum, maximum] across the {n_runs} runs "
                      f"in which the path estimated. Read by sign and existence. MG (n = 148) is "
                      f"power-limited, so its coefficients are indicative only and its ranges are "
                      f"correspondingly wider -- which is visible in the brackets rather than only "
                      f"asserted here." + SON_NOTE,
                      left_cols=["Path", "Relation"],
                      top_groups=[("Human", ["MG", "NMG"]), (GEMMA_NAME, ["MG", "NMG"]),
                                  (SONNET_NAME, ["MG", "NMG"])])


# ---------------- model configuration ----------------
# `config_table`, not `config`: `config` is the imported floodllm.config module.
def _render_config(settings, workload, per_run, n_full):
    """Two three-line tables under one caption, matching the submitted supplement's layout."""
    from docx import Document
    from docx.shared import Pt, Inches
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.table import WD_TABLE_ALIGNMENT

    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Inches(8.5), Inches(11)
    for m in ("top_margin", "bottom_margin", "left_margin", "right_margin"):
        setattr(sec, m, Inches(1))
    doc.styles["Normal"].font.name = "Times New Roman"
    doc.styles["Normal"].font.size = Pt(9)

    cap = doc.add_paragraph()
    r = cap.add_run(f"{label('config')}. "); r.bold = True; r.font.size = Pt(9)
    cap.add_run("Model settings, computational environment, response protocol, and "
                "computational workload.").font.size = Pt(9)

    def block(sub, header, rows):
        p = doc.add_paragraph()
        rr = p.add_run(sub); rr.italic = True; rr.font.size = Pt(9)
        t = doc.add_table(rows=1 + len(rows), cols=len(header))
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for j, h in enumerate(header):
            t.cell(0, j).text = h
        for i, row in enumerate(rows):
            for j, v in enumerate(row):
                t.cell(1 + i, j).text = str(v)
        last = len(t.rows) - 1
        for ri, rowcells in enumerate(t.rows):
            for cj, cell in enumerate(rowcells.cells):
                for para in cell.paragraphs:
                    para.alignment = (WD_ALIGN_PARAGRAPH.LEFT if cj == 0
                                      else WD_ALIGN_PARAGRAPH.CENTER)
                    para.paragraph_format.space_after = Pt(1)
                    for run in para.runs:
                        run.font.size = Pt(8)
                        run.font.name = "Times New Roman"
                        if ri == 0:
                            run.bold = True
                _edge(cell, "left", False); _edge(cell, "right", False)
                _edge(cell, "top", ri == 0)
                _edge(cell, "bottom", ri == 0 or ri == last)
        return t

    block("Model settings and response protocol.", ["Parameter", "gemma4:12b", "Frontier model"],
          settings)
    doc.add_paragraph()
    block("Computational workload.",
          ["Model", "Scope", "Total wall-clock runtime", "Total tokens (input + output)",
           "Total model calls"], workload)

    note = doc.add_paragraph()
    nr = note.add_run(
        f"Notes: Elicitation is profile-only and item-by-item (Fig. 4). Each response set is "
        f"assembled from {per_run:,} model calls per run rather than a fixed count per household, "
        f"because the protection-action items are tenure-routed exactly as the survey routed them: "
        f"every household is asked about flood insurance, homeowners about elevation and buyout, "
        f"renters about relocation. Each call returns 1-5 ratings with no reasoning text and is "
        f"parsed by a fixed routine; flood experience is taken from the household profile, not "
        f"elicited. Top-p and top-k are NOT set in any request, so each provider's default applies "
        f"-- for gemma4:12b those are the model file's 0.95 and 64, verified against the local "
        f"Ollama; they are reported as unset rather than as settings, because the run did not "
        f"choose them. Temperature IS set, overriding the model file's 1. The frontier-model column "
        f"is left blank pending its re-run on this instrument: it was elicited on the "
        f"{sum(len(v) for v in ITEMS.values())} human-retained items under the earlier wording, and "
        f"carrying those figures here would describe an elicitation that did not happen. Workload "
        f"figures are read from the run metadata (outputs/full37/run_meta), not transcribed.")
    nr.italic = True; nr.font.size = Pt(8)

    doc.save(docx("config"))


def _recorded_workload(arm):
    """(runs, calls, wall-clock hours, input tokens, output tokens) from the arm's run metadata.

    Read from outputs/<arm>/run_meta rather than written down, so the table cannot drift from the
    run. Returns None when no metadata records completed work -- an arm that has not been re-run
    should leave the row EMPTY rather than inherit the previous arm's figures."""
    import glob
    import json

    calls = wall = tin = tout = 0
    runs = set()
    for f in sorted(glob.glob(str(ROOT / "outputs" / "full37" / "run_meta" / "*.json"))):
        d = json.load(open(f, encoding="utf-8"))
        # identity.arm carries the arm name AND the prompt variant
        # ("gemma_full37_itemwise_nothink_fullscale"), so this is a prefix match. An equality test
        # silently matched nothing and produced an empty workload block that looked deliberate.
        if not str(d.get("identity", {}).get("arm", "")).startswith(arm):
            continue
        made = d.get("coverage", {}).get("calls_made") or 0
        if not made:
            continue
        runs.add(d.get("identity", {}).get("run_id"))
        calls += made
        c = d.get("cost", {})
        wall += c.get("wall_clock_s") or 0
        tin += c.get("input_tokens") or 0
        tout += c.get("output_tokens") or 0
    return (len(runs), calls, wall / 3600, tin, tout) if runs else None


def config_table():
    """Two blocks, as the submitted supplement has it: decoding settings, then workload.

    Rebuilt from ARMS and the run metadata rather than transcribed. The previous version was a
    single wide table whose figures described the earlier 24-item arms -- 1,024 max tokens against
    the 256 this arm runs at, and 6 calls per record against the tenure-routed 7,090 per run -- and
    it reported top-p and top-k that no request ever carried."""
    from floodllm import config as C

    n_full = sum(len(v) for v in ASKED.values())
    g = ARMS[GEMMA]
    tenure = C.ADAPTATION_ELIGIBILITY
    n_owner, n_renter, n_all = 557, 354, 937
    per_run = 5 * n_all + n_all + 2 * n_owner + n_renter          # 5 blocks + FI + HE/BP + RL

    # --- block 1: model settings and response protocol -------------------------------
    # The frontier model is deliberately BLANK: it has not been re-run on this instrument, and
    # carrying its old settings across would describe an elicitation that never happened.
    settings = [
        ["Model identifier", "gemma4:12b", ""],
        ["Access path", "Ollama (local GPU)", ""],
        ["Temperature", str(g.get("temperature", C.TEMPERATURE)), ""],
        ["Top-p", "not set (model default 0.95)", ""],
        ["Top-k", "not set (model default 64)", ""],
        ["Maximum generated tokens", f"{g.get('num_predict', C.NUM_PREDICT)} (num_predict)", ""],
        ["Thinking", "Disabled", ""],
        ["Survey items asked", f"{n_full} (all fielded items)", ""],
        ["Model calls per run", f"{per_run:,} (tenure-routed)", ""],
        ["Independent runs", str(RUNS_REQUIRED), ""],
        ["Response sets", f"{n_all * RUNS_REQUIRED:,}", ""],
    ]

    # --- block 2: computational workload, read from the run metadata ------------------
    w = _recorded_workload(GEMMA)
    workload = [["gemma4:12b", f"Full study ({w[0]} runs)" if w else "",
                 f"{w[2]:.1f} h" if w else "",
                 f"{(w[3] + w[4]) / 1e6:.1f} M ({w[3] / 1e6:.1f} M + {w[4] / 1e6:.2f} M)" if w else "",
                 f"{w[1]:,}" if w else ""],
                ["", "", "", "", ""]]                    # frontier model row, left blank

    _write("SI_config", ["Parameter", "gemma4:12b", "Frontier model"], settings)
    _render_config(settings, workload, per_run, n_full)


# ---------------- retained-set comparison ----------------
def retention():
    """Item-by-item: what the human measurement model keeps, and what the model's own keeps.

    This is the exhibit the per-source design exists to produce. Every other LLM-side table reports
    a source under one measurement model; only this one shows WHERE the two models disagree, which
    is the difference the earlier design could not express because the human's retained set was
    imposed on the LLM."""
    from floodllm.analysis.retention import retention_table       # deferred: imports semopy

    _require_complete(GEMMA)
    table, _ = retention_table(GEMMA)
    n_runs = int(table["n_runs"].iloc[0])
    rows = []
    for r in table.itertuples(index=False):
        lam_h = "—" if r.human_loading != r.human_loading else f"{r.human_loading:.3f}"
        lam_g = "n.e." if r.gen_loading_median != r.gen_loading_median else (
            f"{r.gen_loading_median:.3f}")
        # The frontier-model columns are present and EMPTY. It has not been elicited on the full
        # instrument, so it has no retained set of its own; leaving the columns out would mean
        # restructuring the exhibit when it is, and filling them from its 24-item arm would report
        # a retained set that is the human's by construction -- every human item trivially "kept",
        # which is the circularity this table exists to expose.
        rows.append([r.construct, r.item,
                     lam_h, "kept" if r.human_kept else "dropped",
                     lam_g, f"{int(r.gen_kept_runs)}/{n_runs}",
                     "", "",
                     r.verdict])
    _write("SI_retention", ["Construct", "Item", "human loading", "human verdict",
                            "LLM loading (median)", "LLM runs retained",
                            "frontier loading (median)", "frontier runs retained",
                            "Agreement"], rows)

    agree = int((table.verdict == "both").sum())
    h_only = int((table.verdict == "human only").sum())
    m_only = int((table.verdict == "model only").sum())
    neither = int((table.verdict == "neither").sum())
    unstable = int(((table.gen_kept_runs > 0) & (table.gen_kept_runs < n_runs)).sum())
    _render_two_level(rows, docx("retention"), label("retention"),
                      f"Per-source item retention: which of the {len(table)} fielded items each measurement "
                      "model keeps (surveyed households vs. gemma4:12b).",
                      f"Each source is purified on its OWN responses under identical, "
                      f"pre-specified criteria (standardized loading >= 0.40, iteratively dropping "
                      f"the lowest sub-threshold item, no construct below two indicators); alpha, "
                      f"CR, AVE and HTMT are outcomes and were never used to select items. The "
                      f"human column is the published measurement model ({label('measurement_human')}) and is not "
                      f"re-derived. The LLM column reports the median standardized loading across "
                      f"{n_runs} independent runs and how many of them retained the item; an item "
                      f"counts as retained by the LLM only under a strict majority, so an item "
                      f"kept in exactly half the runs is reported as dropped with its split shown. "
                      f"Of {len(table)} items, {agree} are kept by both, {h_only} by the surveyed "
                      f"households only, {m_only} by the LLM only, and {neither} by neither; "
                      f"{unstable} were retained in some runs and not others. A dropped item's "
                      f"loading is the value it was estimated at when the criterion dropped it, "
                      f"which is why it was dropped; n.e. = the loading could not be estimated at "
                      f"all. The frontier-model columns are left blank: it has not been elicited "
                      f"on the full instrument, so it has no measurement model of its own to "
                      f"report here, and its 24-item arm would return the surveyed households' "
                      f"retained set by construction. The Agreement column compares the surveyed "
                      f"households with gemma4:12b only.",
                      left_cols=["Construct", "Item"],
                      top_groups=[("Surveyed households", ["λ", "Verdict"]),
                                  (GEMMA_NAME, ["λ (median)", "Runs retained"]),
                                  ("Frontier model", ["λ (median)", "Runs retained"]),
                                  # a group name is rendered with a straddle rule under it, so an
                                  # empty name would print a rule under a blank header cell
                                  ("Comparison", ["Agreement"])])


def _warn_stale():
    """Name every DOCX in the output directory that the current numbering does not account for.

    Renumbering RENAMES files, and a rebuild cannot remove what it no longer writes: it drops each
    table under its new name beside the copy an earlier build left under the old one, and the stale
    copy still has its old number baked into its own caption. The directory then holds two files
    that each claim to be the same table under a different number, and whichever one gets pasted
    into the supplement looks entirely plausible.

    Nothing is deleted here -- which file to remove is the author's call, and a stray may equally
    be a hand-made exhibit that simply is not in ORDER. Absent files are NOT reported: this module
    builds eleven of the tables and the rest have their own builders, so "missing" is normal.

    It scans the backing CSVs as well as the DOCX. The CSVs were the half that got missed: five
    builders used to mint NUMBERED csv basenames, so a reorder stranded numbered CSVs in _data/
    that no table claimed."""
    expected = expected_filenames()
    # skip Word's ~$ lock files -- flagging one just because a table is open would be noise
    found = list(OUT.glob("*.docx")) + list((OUT / "_data").glob("*.csv"))
    stray = sorted(f.name for f in found
                   if not f.name.startswith("~$") and f.name not in expected)
    if not stray:
        return
    bar = "!" * 79
    print(f"\n{bar}")
    print(f"!! STALE ARTIFACTS: {len(stray)} file(s) in {OUT}")
    print("!! do not match any table in the current numbering (paper/si_numbering.py):")
    for n in stray:
        print(f"!!     {n}")
    print("!! Each still carries its OLD number in its own caption, so the directory now offers")
    print("!! two files for the same table under two numbers. Nothing was deleted -- check each")
    print("!! one and remove it by hand, or add it to ORDER if it belongs in the supplement.")
    print(bar)


def _build_all():
    """Build every table this module owns, skipping the ones the arm is not ready for.

    A gated table used to abort the whole run, so one incomplete arm cost four tables that do not
    depend on it at all -- the structural ones read pipeline CSVs, not the arm. Only the gate's own
    RuntimeError is caught, and every skip is printed, so this cannot quietly hide a real failure:
    an unbuildable table is named, with the reason, and the exit is non-zero."""
    built, skipped = [], []

    def done(key):
        built.append(key)
        print(f"  {number(key):<4} {TITLE[key]}")

    def attempt(fn, key, *a):
        try:
            fn(*a)
        except RuntimeError as exc:
            if "complete run(s) of" not in str(exc):
                raise                              # a real failure, not the completeness gate
            skipped.append((key, str(exc).split(".")[0]))
            print(f"  {number(key):<4} SKIPPED -- {str(exc).split('.')[0]}")
            return
        done(key)

    # Build order follows the reading order in si_numbering.ORDER.
    config_table();       done("config")
    measurement_human();  done("measurement_human")
    htmt_human();         done("htmt_human")
    modelfit_human();     done("modelfit_human")
    dfs = _llm_dfs()      # loaded late: the tables above do not need the LLM arms
    attempt(measurement_llm, "measurement_LLM", dfs)
    attempt(htmt_llm,        "htmt_LLM", dfs)
    attempt(modelfit_llm,    "modelfit_LLM", dfs)
    # In ORDER position: these two are measurement exhibits and belong with the three above, not
    # appended after the results. attempt() means a partial arm still yields every table that does
    # not depend on the retained set rather than aborting here.
    attempt(measurement_llm_items, "measurement_LLM_items")
    attempt(retention, "retention")
    attempt(distribution_llm, "distribution_LLM")
    structure_pooled();   done("structure")          # pipeline CSVs, not the arm
    structure_bygroup();  done("structure_bygroup")  # pipeline CSVs, not the arm
    return built, skipped


def main():
    """Build, then ALWAYS report stale artifacts.

    The stale scan sits in a finally: deliberately. It used to be the last statement of the build,
    which made it unreachable in exactly the situation it exists for -- a renumber is what leaves
    stale files behind, and the very next build is the one most likely to abort partway, because
    the LLM tables refuse until the arm completes. A guard that only runs on the happy path is not
    a guard. `--check-stale` runs it alone, needing no data at all."""
    try:
        built, skipped = _build_all()
        print(f"{len(built)} SI tables -> {OUT}")
        if skipped:
            print(f"{len(skipped)} NOT built (the arm is not complete): "
                  + ", ".join(number(k) for k, _ in skipped))
    finally:
        _warn_stale()


if __name__ == "__main__":
    if "--check-stale" in _sys.argv:
        _warn_stale()
    else:
        main()
