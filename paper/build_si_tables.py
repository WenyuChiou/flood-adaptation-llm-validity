"""Build the SI table set (S1-S10, S16) for the PiDS paper: compute -> CSV -> Elsevier DOCX.

Reproducible source for the measurement / fit / discriminant-validity / distribution /
structure supplementary tables (previously built by ad-hoc scripts). Run:

    PYTHONPATH=. python -m paper.build_si_tables

Writes CSVs to paper/SM/tables/_data/ and DOCX to paper/SM/tables/.

  S1 human measurement   item loadings + item mean/SD + construct alpha/CR/AVE (CFA-purified)
  S2 human model fit     CFA + SEM x overall/MG/NMG
  S3 human HTMT          discriminant-validity matrix
  S4 LLM measurement     construct alpha/CR/AVE, gemma | sonnet
  S5 LLM model fit       CFA + SEM x overall/MG/NMG, gemma & sonnet
  S6 LLM HTMT            pairwise, gemma | sonnet
  S7 LLM distribution    construct + FI median/SD, gemma | sonnet (LLM only)
  S8 structure pooled    standardized path betas P1-P12, human | gemma | sonnet
  S9 structure by-group  path betas by MG/NMG, human | gemma | sonnet
  S10 config             model configuration + elicitation protocol
  S16 retention          per-source item retention, human vs gemma (the per-source CFA exhibit)

Main text carries NO tables; every table lives here.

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
)
from floodllm.paths import ROOT
from paper.build_table_docx import make_table, _edge

warnings.filterwarnings("ignore")

CONS, ITEMS, FULL = R.CONS, R.ITEMS, R.FULL
# R.FULL is the 86-item CANDIDATE POOL the instrument was drawn from, not the instrument.
# ASKED is what was actually fielded and what an LLM arm can be asked; conflating the two
# reports the elicitation as covering 86 items when it covers 37.
ASKED = config.CONSTRUCT_ITEMS_FULL
DATA = ROOT / "outputs" / "cross_model_si"          # existing pipeline CSVs (S8/S9 sources)
OUTD = ROOT / "paper" / "SM" / "tables" / "_data"
OUTT = ROOT / "paper" / "SM" / "tables"
GEMMA, SONNET = "gemma_full37", "sonnet46_nothink"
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
    elicited arm gives a set the finished arm does not reproduce -- and every number in S4-S7 and
    S16 would silently inherit it while looking entirely plausible.

    S16 calls this directly rather than relying on _arm_items: it goes to retention_table, not to
    retained_items, so it would otherwise be the one table that could be built from a partial arm."""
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


SON_NOTE = " claude-sonnet-4-6 is directional only (measurement below the validity thresholds)."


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


# ---------------- human measurement (S1/S2/S3) ----------------
def s1_measurement_human():
    df = load_survey()
    m, sub, cols, loading = _cfa(df)
    met, _ = R.metrics(df)
    rows = []
    for c in CONS:
        items = [i for i in ITEMS[c] if i in cols]
        a, cr, ave = met[c]
        for k, it in enumerate(items):
            rows.append([FULL[c].title() if k == 0 else "", it, f"{loading(it, c):.2f}",
                         f"{sub[it].mean():.2f}", f"{sub[it].std(ddof=1):.2f}",
                         f"{a:.3f}" if k == 0 else "", f"{cr:.3f}" if k == 0 else "", f"{ave:.3f}" if k == 0 else ""])
    _write("SI_measurement_human", ["Construct", "Survey item", "Loading", "Mean", "SD", "alpha", "CR", "AVE"], rows)
    _render_two_level(rows, OUTT / "Table_S1_measurement_human.docx", "Table S1",
                      "Measurement model of the surveyed constructs: standardized factor loadings, item mean and SD, and construct reliability (n = 937).",
                      "Loadings from confirmatory factor analysis after removing low-loading items; alpha = Cronbach's alpha, CR = composite reliability, AVE = average variance extracted. Coping perception AVE (0.40) is below the 0.50 convergent-validity threshold; its coefficients are read with that caveat.",
                      left_cols=["Construct", "Survey item"], top_groups=[("Item statistics", ["Loading", "Mean", "SD"]), ("Construct reliability", ["α", "CR", "AVE"])])


def s2_modelfit_human():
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
    _render_two_level(rows, OUTT / "Table_S2_modelfit_human.docx", "Table S2",
                      "Model fit of the measurement and structural models, overall and by group (surveyed households).",
                      "CFA = measurement model, SEM = structural (12-path) model; MG = marginalized, NMG = non-marginalized. Acceptable fit: CFI/TLI > 0.90, RMSEA < 0.08. MG chi-square/df is lower because chi-square scales with sample size.",
                      left_cols=["Model", "Group"], top_groups=[("Model fit", ["χ²/df", "CFI", "TLI", "RMSEA"])])


def _htmt_matrix_rows(df):
    h = R.htmt(df)
    rows = []
    for i, ci in enumerate(CONS):
        row = [ci]
        for j, cj in enumerate(CONS):
            row.append(f"{h.get((cj, ci), h.get((ci, cj), float('nan'))):.2f}" if j < i else ("1" if j == i else ""))
        rows.append(row)
    return rows


def s3_htmt_human():
    rows = _htmt_matrix_rows(load_survey())
    _write("SI_htmt_human", [""] + CONS, rows)
    _render_two_level(rows, OUTT / "Table_S3_htmt_human.docx", "Table S3",
                      "Discriminant validity of the surveyed constructs: heterotrait-monotrait (HTMT) ratios (n = 937).",
                      "HTMT below 0.85 indicates discriminant validity; the maximum is 0.76 (social capital with place attachment). Diagonal = 1.",
                      left_cols=[""], top_groups=[("HTMT ratios", CONS)])


# ---------------- LLM measurement (S4/S5/S6) ----------------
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
    for key, label in (("gemma", "gemma4:12b"), ("sonnet", "claude-sonnet-4-6")):
        if it[key] is None:
            part.append(f"{label} was elicited on the {sum(len(v) for v in ITEMS.values())} "
                        f"human-retained items and is scored on those")
        else:
            n = sum(len(v) for v in it[key].values())
            full = sum(len(v) for v in ASKED.values())
            part.append(f"{label} was elicited on all {full} fielded items and is scored on the "
                        f"{n} its own CFA retains (Table S16)")
    return "Item sets differ by design: " + "; ".join(part) + "."


# The footnotes below are COMPUTED from the rows, not written from memory. They used to assert
# specific numbers ("coping AVE 0.43 the exception", "maximum 0.62"), which were true of the
# 24-item arm and silently false the moment the arm's own retained set changed the fit. A footnote
# that contradicts the table above it is the kind of error a reviewer finds and an author does not.
def _validity_note(met, label):
    bad = [c for c in CONS if met[c][0] < 0.60 or met[c][1] < 0.60 or met[c][2] < 0.50]
    if not bad:
        return f"{label} meets every threshold on all {len(CONS)} constructs"
    detail = "; ".join(f"{c} (α {met[c][0]:.2f}, CR {met[c][1]:.2f}, AVE {met[c][2]:.2f})" for c in bad)
    return (f"{label} misses a threshold on {len(bad)} of {len(CONS)} construct"
            f"{'s' if len(bad) > 1 else ''}: {detail}")


def _htmt_note(h, label):
    # max() over values containing NaN returns whatever the iteration order puts first, and
    # `nan < 0.85` is False, so an unfiltered NaN would print "fails (maximum nan)" in a
    # published footnote. Drop non-finite pairs and say so rather than assert a verdict.
    finite = {k: v for k, v in h.items() if v == v and abs(v) != float("inf")}
    if not finite:
        return f"{label} could not be evaluated (no HTMT ratio was estimable)"
    (a, b), v = max(finite.items(), key=lambda kv: kv[1])
    note = f"{label} {'holds' if v < 0.85 else 'fails'} (maximum {v:.2f}, {a} with {b})"
    return note if len(finite) == len(h) else f"{note}; {len(h) - len(finite)} pair(s) not estimable"


def _fit_note(rows, name):
    """The Overall-group CFA and SEM fit for one model, read back off the rendered rows."""
    got = {r[1]: r for r in rows if r[0] == name and r[2] == "Overall"}
    parts = []
    for mlab in ("CFA", "SEM"):
        r = got.get(mlab)
        if r:
            parts.append(f"{mlab} CFI {r[4]}, RMSEA {r[6]}" if r[4] != "n.c."
                         else f"{mlab} did not converge")
    return f"{name} overall: " + "; ".join(parts)


def s4_measurement_llm(dfs):
    it = _llm_items()
    met = {k: R.metrics(d, items_by_con=it[k] or ITEMS)[0] for k, d in dfs.items()}
    rows = []
    for c in CONS:
        g, s = met["gemma"][c], met["sonnet"][c]
        rows.append([c, f"{g[0]:.3f}", f"{g[1]:.3f}", f"{g[2]:.3f}", f"{s[0]:.3f}", f"{s[1]:.3f}", f"{s[2]:.3f}"])
    _write("SI_measurement_LLM", ["Construct", "gemma alpha", "gemma CR", "gemma AVE", "sonnet alpha", "sonnet CR", "sonnet AVE"], rows)
    _render_two_level(rows, OUTT / "Table_S4_measurement_LLM.docx", "Table S4",
                      "Measurement reliability and convergent validity of the LLM-generated constructs (construct level).",
                      "alpha = Cronbach's alpha, CR = composite reliability, AVE = average variance extracted; thresholds alpha/CR >= 0.60, AVE >= 0.50. "
                      + _validity_note(met["gemma"], "gemma4:12b") + ". "
                      + _validity_note(met["sonnet"], "claude-sonnet-4-6") + ". "
                      + _items_note() + SON_NOTE,
                      left_cols=["Construct"], top_groups=[("gemma4:12b", ["α", "CR", "AVE"]), ("claude-sonnet-4-6", ["α", "CR", "AVE"])])


def s5_modelfit_llm(dfs):
    it = _llm_items()
    rows = []
    name = {"gemma": "gemma4:12b", "sonnet": "claude-sonnet-4-6"}
    for k, d in dfs.items():
        items = it[k] or ITEMS
        mdesc = "\n".join(f"{c} =~ {' + '.join([i for i in items[c] if i in d.columns])}" for c in CONS)
        icols = [i for c in CONS for i in items[c] if i in d.columns]
        fcols = _fit_columns("fe", d, items_by_con=it[k])
        # The SEM description carries a measurement half too, so it has to follow the arm's item
        # set as well. Passing the human desc alongside the arm's columns fails outright
        # ("Variables ... are missing from data") and every SEM row silently becomes "n.c.".
        sdesc = model_spec("fe", items_by_con=it[k])["desc"]
        for mlab, desc, cols in [("CFA", mdesc, icols), ("SEM", sdesc, fcols)]:
            for glab, sub in [("Overall", d), ("MG", d[d.group == "MG"]), ("NMG", d[d.group == "NMG"])]:
                rows.append([name[k], mlab, glab] + _fit(desc, cols, sub))
    _write("SI_modelfit_LLM", ["LLM", "Model", "Group", "chi2/df", "CFI", "TLI", "RMSEA"], rows)
    _render_two_level(rows, OUTT / "Table_S5_modelfit_LLM.docx", "Table S5",
                      "Model fit of the LLM-generated measurement and structural models, overall and by group.",
                      "CFA = measurement model, SEM = structural model; MG = marginalized, NMG = non-marginalized. "
                      "Acceptable fit: CFI/TLI > 0.90, RMSEA < 0.08; the surveyed reference is CFI 0.93, RMSEA 0.06 (Table S2). "
                      + _fit_note(rows, "gemma4:12b") + ". " + _fit_note(rows, "claude-sonnet-4-6") + ". "
                      + _items_note() + SON_NOTE,
                      left_cols=["LLM", "Model", "Group"], top_groups=[("Model fit", ["χ²/df", "CFI", "TLI", "RMSEA"])])


def s6_htmt_llm(dfs):
    it = _llm_items()
    hg = R.htmt(dfs["gemma"], items_by_con=it["gemma"] or ITEMS)
    hs = R.htmt(dfs["sonnet"], items_by_con=it["sonnet"] or ITEMS)
    rows = [[f"{a}-{b}", f"{hg[(a, b)]:.2f}", f"{hs[(a, b)]:.2f}"] for a, b in itertools.combinations(CONS, 2)]
    _write("SI_htmt_LLM", ["Pair", "gemma", "sonnet"], rows)
    _render_two_level(rows, OUTT / "Table_S6_htmt_LLM.docx", "Table S6",
                      "Discriminant validity of the LLM-generated constructs: heterotrait-monotrait (HTMT) ratios.",
                      "HTMT below 0.85 indicates discriminant validity. "
                      + _htmt_note(hg, "gemma4:12b") + "; " + _htmt_note(hs, "claude-sonnet-4-6") + ". "
                      + _items_note() + SON_NOTE,
                      left_cols=["Construct pair"], top_groups=[("HTMT ratio", ["gemma4:12b", "claude-sonnet-4-6"])])


# ---------------- LLM distribution (S7) ----------------
def s7_distribution_llm():
    def per_model(arm):
        ls = compute_levels_spread(arm)
        med = {r.construct: (r.ai_median, r.ai_sd) for r in ls.itertuples(index=False)}
        ai = pd.read_csv(ARMS[arm]["singlerun_csv"])
        # arms disagree on the outcome column name; presence is not enough (an all-NaN column
        # of the preferred name would win and the median would be computed on nothing)
        fi_col = next(c for c in config.INSURANCE_LLM_COLS
                      if c in ai.columns and ai[c].notna().any())
        fi = pd.to_numeric(ai[fi_col], errors="coerce").dropna()
        med[FI] = (float(np.median(fi)), float(np.std(fi, ddof=1)))
        return med
    g, s = per_model(GEMMA), per_model(SONNET)
    rows = []
    for c in CONS + [FI]:
        gm, gs = g[c]; sm, ss = s[c]
        rows.append(["FI" if c == FI else c, f"{gm:.2f}", f"{gs:.2f}", f"{sm:.2f}", f"{ss:.2f}"])
    _write("SI_distribution_LLM", ["Construct", "gemma median", "gemma SD", "sonnet median", "sonnet SD"], rows)
    _render_two_level(rows, OUTT / "Table_S7_distribution_LLM.docx", "Table S7",
                      "Construct-level distribution of the LLM-generated households: median and SD (including flood-insurance intention, FI).",
                      "median and SD of each household's construct composite for the LLM-generated households. The surveyed reference distribution is shown in Fig. 6." + SON_NOTE,
                      left_cols=["Construct"], top_groups=[("gemma4:12b", ["median", "SD"]), ("claude-sonnet-4-6", ["median", "SD"])])


# ---------------- structure (S8/S9) ----------------
def s8_structure_pooled():
    paths = STRUCTURE_MODELS["fe"]["paths"]
    df = pd.read_csv(ROOT / "outputs" / "gemma_vs_sonnet" / "tables" / "T4.3_structure.csv").sort_values("path_num")
    rows = []
    for _, r in df.iterrows():
        iv, dv = paths[int(r.path_num) - 1]   # index by path_num, not positional zip (resilient to reorder)
        rows.append([f"P{int(r.path_num)}", f"{iv} → {dv}", _cell(r.human_beta, r.human_p), _cell(r.gemma_beta, r.gemma_p), _cell(r.sonnet_beta, r.sonnet_p)])
    _write("SI_structure", ["Path", "Relation", "Human", "gemma", "sonnet"], rows)
    _render_two_level(rows, OUTT / "Table_S8_structure.docx", "Table S8",
                      "Standardized structural path coefficients, surveyed versus LLM-generated households (pooled 12-path model).",
                      "beta = standardized coefficient; *** p<.001, ** p<.01, * p<.05. Human n = 937. Read by sign and existence; the human and LLM scales are not directly comparable." + SON_NOTE,
                      left_cols=["Path", "Relation"], top_groups=[("Standardized path coefficient (β)", ["Human", "gemma4:12b", "claude-sonnet-4-6"])])


def _render_two_level(rows, out_path, label, caption, footnote, left_cols, top_groups):
    """Elsevier 3-line DOCX with a TWO-LEVEL column header: row 0 = group names
    (each spanning its sub-columns, with a straddle rule), row 1 = sub-labels.
    left_cols are vertically merged across both header rows. top_groups =
    [(name, [sub, sub]), ...]. rows = data rows aligned to left_cols + flattened subs."""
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
    r = cap.add_run(f"{label}. "); r.bold = True; r.font.size = Pt(9)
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


def s9_structure_bygroup():
    paths = {i + 1: (iv, dv) for i, (iv, dv) in enumerate(STRUCTURE_MODELS["fe"]["paths"])}
    df = pd.read_csv(DATA / "T4.4C_structure_bygroup_4model.csv")
    idx = {(r.group, int(r.path_num)): r for r in df.itertuples(index=False)}

    def cell(pn, grp, src):
        r = idx.get((grp, pn))
        return "n.e." if r is None else _cell(getattr(r, f"{src}_beta"), getattr(r, f"{src}_p"))

    rows = []
    for pn in range(1, 13):
        iv, dv = paths[pn]
        rows.append([f"P{pn}", f"{iv} → {dv}",
                     cell(pn, "MG", "human"), cell(pn, "NMG", "human"),
                     cell(pn, "MG", "gemma"), cell(pn, "NMG", "gemma"),
                     cell(pn, "MG", "sonnet"), cell(pn, "NMG", "sonnet")])
    _write("SI_structure_bygroup", ["Path", "Relation", "Human_MG", "Human_NMG",
                                    "gemma_MG", "gemma_NMG", "sonnet_MG", "sonnet_NMG"], rows)
    _render_two_level(rows, OUTT / "Table_S9_structure_bygroup.docx", "Table S9",
                      "Standardized structural path coefficients by group (marginalized MG vs non-marginalized NMG), surveyed versus LLM-generated households.",
                      "beta = standardized coefficient; *** p<.001, ** p<.01, * p<.05; n.e. = non-estimable. Read by sign and existence. MG (n = 148) is power-limited, so its coefficients are indicative only." + SON_NOTE,
                      left_cols=["Path", "Relation"],
                      top_groups=[("Human", ["MG", "NMG"]), ("gemma4:12b", ["MG", "NMG"]), ("claude-sonnet-4-6", ["MG", "NMG"])])


def s10_config():
    n_full = sum(len(v) for v in ASKED.values())
    n_pub = sum(len(v) for v in ITEMS.values())
    rows = [
        ["gemma4:12b", "Ollama (local GPU)", "0.7", "1536", "off", str(n_full), "6", "10", "9370"],
        ["llama3.1:8b", "Ollama (local GPU)", "0.7", "1024", "off", str(n_pub), "6", "10", "9370"],
        ["mistral:7b", "Ollama (local GPU)", "0.7", "1024", "off", str(n_pub), "6", "10", "9370"],
        ["claude-sonnet-4-6", "Anthropic API", "0.7", "1024", "off", str(n_pub), "6", "10", "9370"],
    ]
    _write("SI_config", ["Model", "Backend", "Temperature", "Max new tokens", "Thinking",
                         "Items asked", "Calls per record", "Runs", "Records"], rows)
    _render_two_level(rows, OUTT / "Table_S10_config.docx", "Table S10",
                      "Model configuration and elicitation protocol for the LLM-generated households.",
                      f"Elicitation is profile-only and item-by-item (Fig 4): 6 calls per record "
                      f"(5 construct blocks + 1 flood-insurance action), each returning 1-5 ratings "
                      f"with no reasoning text and parsed by a fixed routine; flood experience is "
                      f"taken from the profile, not a call. Extended thinking is disabled for all "
                      f"models (score-only), and results are reported as the median of 10 runs "
                      f"(9370 = 937 households x 10). "
                      f"Items asked differ by arm. gemma4:12b, the main model, was asked all "
                      f"{n_full} items in the wording administered to the surveyed households, so "
                      f"its responses can be purified on their own and compared with the human "
                      f"retained set (Table S16); the protection-action items are tenure-routed "
                      f"exactly as the survey routed them, so a renter is never asked about "
                      f"structural elevation. The remaining models were elicited earlier on the "
                      f"{n_pub} human-retained items and have not been re-run, so they are read "
                      f"under the human measurement model. "
                      f"Compute: gemma4:12b ran locally via Ollama on GPU at no API cost; "
                      f"claude-sonnet-4-6 used ~33.7M input / 2.74M output tokens over ~29 h of "
                      f"API time, ~US$142 (parse success 100%, 0 retries). llama3.1:8b and "
                      f"mistral:7b likewise ran locally at no API cost.",
                      left_cols=["Model", "Backend"],
                      top_groups=[("Decoding", ["Temperature", "Max new tokens", "Thinking"]),
                                  ("Protocol", ["Items asked", "Calls per record", "Runs", "Records"])])


# ---------------- retained-set comparison (S16) ----------------
def s16_retention():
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
        rows.append([r.construct, r.item,
                     lam_h, "kept" if r.human_kept else "dropped",
                     lam_g, f"{int(r.gen_kept_runs)}/{n_runs}",
                     r.verdict])
    _write("SI_retention", ["Construct", "Item", "human loading", "human verdict",
                            "LLM loading (median)", "LLM runs retained", "Agreement"], rows)

    agree = int((table.verdict == "both").sum())
    h_only = int((table.verdict == "human only").sum())
    m_only = int((table.verdict == "model only").sum())
    neither = int((table.verdict == "neither").sum())
    unstable = int(((table.gen_kept_runs > 0) & (table.gen_kept_runs < n_runs)).sum())
    _render_two_level(rows, OUTT / "Table_S16_retention.docx", "Table S16",
                      f"Per-source item retention: which of the {len(table)} fielded items each measurement "
                      "model keeps (surveyed households vs. gemma4:12b).",
                      f"Each source is purified on its OWN responses under identical, "
                      f"pre-specified criteria (standardized loading >= 0.40, iteratively dropping "
                      f"the lowest sub-threshold item, no construct below two indicators); alpha, "
                      f"CR, AVE and HTMT are outcomes and were never used to select items. The "
                      f"human column is the published measurement model (Table S1) and is not "
                      f"re-derived. The LLM column reports the median standardized loading across "
                      f"{n_runs} independent runs and how many of them retained the item; an item "
                      f"counts as retained by the LLM only under a strict majority, so an item "
                      f"kept in exactly half the runs is reported as dropped with its split shown. "
                      f"Of {len(table)} items, {agree} are kept by both, {h_only} by the surveyed "
                      f"households only, {m_only} by the LLM only, and {neither} by neither; "
                      f"{unstable} were retained in some runs and not others. A dropped item's "
                      f"loading is the value it was estimated at when the criterion dropped it, "
                      f"which is why it was dropped; n.e. = the loading could not be estimated at "
                      f"all.",
                      left_cols=["Construct", "Item"],
                      top_groups=[("Surveyed households", ["λ", "Verdict"]),
                                  ("gemma4:12b", ["λ (median)", "Runs retained"]),
                                  # a group name is rendered with a straddle rule under it, so an
                                  # empty name would print a rule under a blank header cell
                                  ("Comparison", ["Agreement"])])


def main():
    s10_config(); print("  S10 config")
    s1_measurement_human(); print("  S1 measurement (human)")
    s2_modelfit_human(); print("  S2 model fit (human)")
    s3_htmt_human(); print("  S3 HTMT (human)")
    dfs = _llm_dfs()
    s4_measurement_llm(dfs); print("  S4 measurement (LLM)")
    s5_modelfit_llm(dfs); print("  S5 model fit (LLM)")
    s6_htmt_llm(dfs); print("  S6 HTMT (LLM)")
    s7_distribution_llm(); print("  S7 distribution (LLM)")
    s8_structure_pooled(); print("  S8 structure (pooled)")
    s9_structure_bygroup(); print("  S9 structure (by-group)")
    s16_retention(); print("  S16 retained-set comparison")
    print("SI tables S1-S10, S16 -> paper/SM/tables/")


if __name__ == "__main__":
    main()
