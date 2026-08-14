"""Export the paper result tables into a single Word document (table.docx).

Two docs: the MAIN-TEXT table.docx holds Table 1 measurement reliability (alpha / CR / AVE),
Table 2 construct levels + spread, Table 3 pooled structural betas, Tables 4A-4C (within-group
spread, between-group level, within-group structure + verdict). The SI table_SI.docx holds the
legacy sample-demographics block (reproduced verbatim from the prior SEM manuscript SM Table S10;
NOT the submission table -- superseded by the recomputed sample-characteristics table,
si_numbering key "sample_characteristics", built by paper/build_demographics_table.py)
plus the model-configuration + compute table -- reused setup tables, so they sit in the SI.

Reproducible + drift-proof: every number is pulled from the SAME providers the .txt tables
use (metrics for reliability, compute_levels_spread_runs for 4.2, compute_structure_runs for 4.3,
compute_equity for 4.4), so the .docx can never disagree with the figures. Significance stars
throughout; Table 4C additionally carries a sign+existence verdict column (the structural equity
read lives in that table, shared with the .txt via floodllm.tables.equity._wg_verdict).

DECOMMISSIONED, AND NO LONGER RUNNABLE (2026-08-14). This module is not in
floodllm.tables.TABLE_REGISTRY and nothing in the CLI reaches it; the current supplement is built
by paper/build_si_tables.py and the per-table builders under paper/.

It used to be kept so the committed legacy artifacts (outputs/<slug>/<sem>/table.docx and
table_SI.docx) stayed reproducible. That is no longer true: its demographics block read
sem_paper_base/SCS_SM_Clean.docx, and sem_paper_base/ was removed in the same commit -- the prior
pure-SEM manuscript it held was the base this paper expands, and that expansion now exists as
paper/main/text/Anonymized_Main_Manuscript_v2.docx. The artifacts stay committed; the source
document is recoverable from git history if one ever has to be rebuilt. The entry points refuse
rather than dying on a missing file, so the reason is visible at the point of failure.

ITS OWN NUMBERING IS HISTORICAL. The "Table S1." / "Table S2." headings this module emits into
those legacy artifacts are numbers from a retired scheme. They are NOT positions in the current
supplement, they do not participate in the SI set owned by paper/si_numbering.py, and they must
not be migrated to si_numbering keys or renumbered -- renumbering them would rewrite committed
artifacts to claim slots that belong to other tables. A SECOND foreign universe appears below and
is equally off-limits: the PRIOR SEM manuscript's supplementary Table S10
(sem_paper_base/SCS_SM_Clean.docx) is a different document with its own S1-S10 set, and every
reference to it here stays exactly as written. Only cross-references FROM here TO a table in THIS
paper's current supplement are live, and those are resolved by KEY through paper.si_numbering --
never by a written-down number.
"""

from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.shared import Pt

from floodllm import registry
from floodllm.paths import ROOT

# No import from paper/ here, deliberately. paper/si_numbering.py imports floodllm.paths, so
# reaching back the other way makes the library and the manuscript import each other -- and this
# module is decommissioned, so a retired builder would be holding a live cross-reference into the
# current supplement's numbering. The one place below that used to resolve a number now names the
# builder instead, which is stable under any reordering.



def _star(p_value):
    return "***" if p_value < .001 else "**" if p_value < .01 else "*" if p_value < .05 else ""


def _beta(beta, p_value):
    if beta != beta:  # nan -> path not estimated; never render "+nan"
        return "n/a"
    return f"{beta:+.2f}{_star(p_value)}"


def _header_row(table, labels):
    for j, label in enumerate(labels):
        run = table.rows[0].cells[j].paragraphs[0].add_run(label)
        run.bold = True


def _bold(cell, text):
    """Bold a (possibly merged) header cell at 9pt -- used to build the grouped 2-row
    headers (a metric / stratum group on top, its Human / LLM breakdown underneath)."""
    run = cell.paragraphs[0].add_run(text)
    run.bold = True
    run.font.size = Pt(9)


def _metric_notes(doc, items):
    """Compact 'Metrics and thresholds' key UNDER a result table: a small 3-column table
    (metric | meaning | standard or cutoff), one row per metric, so the result table reads
    without external reference. items: list of (metric, meaning, standard) triples."""
    lead = doc.add_paragraph()
    lr = lead.add_run("Metrics and thresholds.")
    lr.bold = True
    lr.italic = True
    lr.font.size = Pt(9)
    note = doc.add_table(rows=1, cols=3)
    note.style = "Table Grid"
    for j, label in enumerate(["Metric", "Meaning", "Standard / cutoff"]):
        run = note.rows[0].cells[j].paragraphs[0].add_run(label)
        run.bold = True
        run.font.size = Pt(9)
    for metric, meaning, standard in items:
        cells = note.add_row().cells
        for j, value in enumerate((metric, meaning, standard)):
            cells[j].paragraphs[0].add_run(value).font.size = Pt(9)
    return note


_MODEL_LABEL = {
    "figure3": "No-FE baseline model (SC, PA → TP, CP, SP → FI)",
    "fe": "FE-augmented model (SC, PA, FE → TP, CP, SP → FI)",
}


def _beta_ci(beta, p_value, lo, hi):
    if beta != beta:
        return "n/a"
    if lo != lo or hi != hi:   # nan CI bounds = <20 successful bootstrap resamples
        return f"{_beta(beta, p_value)} [CI n/a]"
    return f"{_beta(beta, p_value)} [{lo:+.2f}, {hi:+.2f}]"


_BASE_SM_DOCX = ROOT / "sem_paper_base" / "SCS_SM_Clean.docx"

# Table S2 (model configuration + compute) reads the arm's usage log, resolved via the registry
# (so each model's compute table reads its own meter). _N_HH/_MG/_NMG are the gemma main split.
_N_HH = 937            # households per run
_MG, _NMG = 148, 789   # marginalized / non-marginalized split (148 + 789 = 937)
_CALLS_PER_HH = 6      # 5 per-construct measurement calls + 1 adaptation-action call (itemwise)
_N_RUNS = 10           # design target; checkpoint independently confirms run_id 1..10 (9,370 records)


def _find_s10(src_doc):
    """Locate the demographics table (SM Table S10) in the base supplementary docx by its
    header signature, so a re-ordering of the SM tables does not silently grab the wrong one."""
    for table in src_doc.tables:
        header = [cell.text.strip().lower() for cell in table.rows[0].cells]
        joined = " ".join(header)
        if "variables" in joined and "mg (number)" in joined and "nmg (number)" in joined:
            return table
    raise RuntimeError(f"SM Table S10 (demographics) not found in {_BASE_SM_DOCX}")


def add_demographics_table(doc, arm="nothink", model="figure3"):
    """Legacy per-model table_SI.docx demographics block, REUSED VERBATIM from the prior SEM
    manuscript's supplementary Table S10 (sem_paper_base/SCS_SM_Clean.docx) -- reproduced,
    not recomputed, so every number matches that PUBLISHED base (n=936, MG 148 / NMG 788).

    NOT the submission table. The authoritative sample-characteristics table for THIS paper is the
    recomputed one under si_numbering key "sample_characteristics" (paper/build_demographics_table.py),
    built from the current survey (n=937, MG 148 / NMG 789) into paper/SM/tables/. This verbatim
    copy is kept only so the legacy outputs/<slug>/<sem>/table_SI.docx stays faithful to the prior
    paper; the one-respondent (789 vs 788) difference is exactly what that recomputed table
    updates. arm/model are ignored (a fixed setup table)."""
    if not _BASE_SM_DOCX.exists():
        raise FileNotFoundError(
            f"Base supplementary docx not found: {_BASE_SM_DOCX} "
            "(git-tracked; ensure sem_paper_base/ is present)."
        )
    src = _find_s10(Document(str(_BASE_SM_DOCX)))

    def logical_cells(row):
        # Collapse horizontal merges: consecutive physical cells backed by the SAME <w:tc>
        # element are ONE logical cell. The merge span varies row to row in this table
        # (MG-number spans 2 physical columns on most rows, but NMG-number spans 3 on the
        # Homeownership rows), so identity-dedup is the only correct read: fixed header-
        # column indices misalign those rows, and text-dedup wrongly collapses a row whose
        # MG% equals its NMG%.
        out, prev_tc = [], None
        for cell in row.cells:
            if cell._tc is not prev_tc:
                out.append(cell.text.strip().replace("\n", " "))
                prev_tc = cell._tc
        return out

    header = logical_cells(src.rows[0])
    ncol = len(header)

    doc.add_heading("Sample characteristics (MG vs NMG) — reproduced from the prior SEM manuscript", level=2)
    doc.add_paragraph().add_run(
        "Socio-demographic attributes, household condition, and housing status for "
        "marginalized (MG) vs non-marginalized (NMG) households. Reused verbatim from the "
        "prior SEM manuscript (supplementary Table S10); base sample n=936 (MG 148 / NMG 788). "
        "This is a legacy reproduction, NOT the submission table: the authoritative, recomputed "
        "sample-characteristics table for this paper is the one built by "
        "paper/build_demographics_table.py (current survey, n=937, NMG 789)."
    ).italic = True

    table = doc.add_table(rows=1, cols=ncol)
    table.style = "Table Grid"
    _header_row(table, header)
    for ri, row in enumerate(src.rows[1:], start=1):
        vals = logical_cells(row)
        if len(vals) != ncol:   # loud failure if the source table's merge layout ever changes
            raise RuntimeError(
                f"SM Table S10 row {ri}: expected {ncol} logical cells, got {len(vals)}: {vals!r}"
            )
        cells = table.add_row().cells
        for j in range(ncol):
            cells[j].text = vals[j]
    _metric_notes(doc, [
        ("MG / NMG", "Marginalized vs non-marginalized groups.", "socio-economic disadvantage (prior SEM study)"),
        ("Number / %", "Household count and within-group percentage.", "percentages column-wise within each group"),
    ])
    return table


def add_compute_table(doc, arm="nothink", model="figure3"):
    """SI Table S2: model configuration + compute cost for the main score-only arm. Two blocks
    under one heading -- (a) the elicitation/model settings, (b) the metered token + runtime cost.
    Numbers come live from the arm's usage log (drift-proof), resolved per arm via the registry;
    model is unused. The usage counter reset on a checkpoint resume, so it metered 7 of the 10 (identical)
    runs; per-run = metered total / runs-metered, and the 10-run total = per-run x 10. The
    checkpoint independently holds all 10 runs (9,370 records), so the 10-run total is a tight
    estimate, not a guess."""
    from floodllm.config import TEMPERATURE   # design-locked sampling param (only one we set)

    usage_rel = registry.by_arm(arm).usage_json
    if not usage_rel:
        raise ValueError(f"arm {arm!r} has no usage_json in the registry; cannot build the compute table.")
    usage_json = ROOT / usage_rel
    if not usage_json.exists():
        raise FileNotFoundError(f"Usage log not found: {usage_json} (run the elicitation first).")
    u = json.loads(usage_json.read_text(encoding="utf-8"))
    # The usage counter reset on resume so it metered 7 of 10 runs; derive runs-metered from the
    # call count (calls = 6/household x 937 x runs). Guard against a partial/corrupt run silently
    # snapping to the wrong integer -- this assertion is exactly what would have caught the
    # original 7-vs-10 mislabel.
    _exact = u["calls"] / (_CALLS_PER_HH * _N_HH)
    metered_runs = round(_exact)
    if metered_runs < 1 or abs(_exact - metered_runs) > 0.01:
        raise ValueError(
            f"usage calls {u['calls']} is not a near-integer multiple of "
            f"{_CALLS_PER_HH}x{_N_HH}={_CALLS_PER_HH * _N_HH} (got {_exact:.3f} runs); "
            "check for a partial run or a changed _CALLS_PER_HH / _N_HH."
        )

    doc.add_heading("Table S2. Model configuration and compute cost", level=2)
    doc.add_paragraph().add_run(
        f"Settings and cost for the main set of LLM-generated households ({u['model']}, run locally "
        "with Ollama 0.30.7). Each household was built only from its socio-economic and demographic "
        "attributes, with the survey answers and group status withheld, and rated each item without "
        f"explanation. We generated {_N_RUNS} independent runs of all {_N_HH} households and report "
        "each LLM statistic as the median across runs. Generation time is the model's own processing "
        "time; elapsed time is longer because the workstation handled other jobs at once. Token "
        "counts are measured from the run log."
    ).italic = True

    # --- block (a): configuration ---
    # Decoding settings reported: temperature 0.7 (config.py; the only change from the model card),
    # with top-k 64 / top-p 0.95 the gemma4:12b card defaults (`ollama show gemma4:12b --parameters`,
    # Ollama 0.30.7). Other runtime knobs (repetition penalty, context window, reply cap) are left
    # out -- not result-shaping for this short score-only task.
    cfg = [
        ("Language model", f"{u['model']} (11.9 B parameters, 4-bit Q4_K_M), run locally with Ollama 0.30.7"),
        ("Generation settings", f"temperature {TEMPERATURE}, top-k 64, top-p 0.95"),
        ("Step-by-step reasoning", "turned off"),
        ("Response format", "free text, one numeric rating per item"),
        ("Information given to the model",
         "each household's socio-economic and demographic attributes only "
         "(survey answers and group status withheld)"),
        ("How each household was rated",
         "answer-blind, one rating per item, asked construct by construct"),
        ("Constructs measured", "SC 4, PA 6, TP 6, CP 5, SP 3 items (24 total)"),
        ("Model queries per household",
         f"{_CALLS_PER_HH} (one per construct, plus one for the five adaptation actions)"),
        ("Households per run", f"{_N_HH} ({_MG} marginalized, {_NMG} non-marginalized)"),
        ("Independent runs",
         f"{_N_RUNS} (no fixed random seed; statistics reported as the median across runs, "
         "with the run-to-run range)"),
    ]
    ct = doc.add_table(rows=1, cols=2)
    ct.style = "Table Grid"
    _header_row(ct, ["Setting", "Value"])
    for k, v in cfg:
        cells = ct.add_row().cells
        cells[0].text = k
        cells[1].text = v

    # --- block (b): compute cost ---
    doc.add_paragraph().add_run("Compute cost.").bold = True

    def per_run(x):  return x / metered_runs
    def per_hh(x):   return x / metered_runs / _N_HH
    def full(x):     return x / metered_runs * _N_RUNS
    def toks(i, o):  return f"{(i + o) / 1e6:.1f} M ({i / 1e6:.2f} M + {o / 1e6:.2f} M)"

    comp = [
        ("per household, per run",
         f"{per_hh(u['model_total_s']):.1f} s", f"{per_hh(u['wall_clock_s']):.1f} s",
         f"{per_hh(u['input_tokens']) + per_hh(u['output_tokens']):.0f}", f"{_CALLS_PER_HH}"),
        ("per run (937 households)",
         f"{per_run(u['model_total_s']) / 3600:.2f} h", f"{per_run(u['wall_clock_s']) / 3600:.2f} h",
         toks(per_run(u["input_tokens"]), per_run(u["output_tokens"])), f"{per_run(u['calls']):.0f}"),
        ("10 runs (full study)",
         f"{full(u['model_total_s']) / 3600:.1f} h", f"{full(u['wall_clock_s']) / 3600:.1f} h",
         toks(full(u["input_tokens"]), full(u["output_tokens"])), f"{full(u['calls']):.0f}"),
    ]
    bt = doc.add_table(rows=1, cols=5)
    bt.style = "Table Grid"
    _header_row(bt, ["Scope", "Generation time", "Elapsed time", "Tokens (input + output)", "Model queries"])
    for row in comp:
        cells = bt.add_row().cells
        for j, val in enumerate(row):
            cells[j].text = val

    _metric_notes(doc, [
        ("Generation time", "Time the model spent loading and generating; does not depend on other load on the machine.", "—"),
        ("Elapsed time", "Real start-to-finish time; longer than generation time because the workstation ran other jobs at once.", "—"),
        ("Tokens", "Units of text the model reads and writes (about 0.75 words each), counted from the run log, not estimated.", "—"),
        ("Per run / 10 runs", "Per-run figures are the average across runs; the 10-run total is that average times 10 "
         "(the meter recorded 7 of the 10 identical runs after a restart; all 10 are saved).", "—"),
    ])
    return bt


def add_measurement_table(doc, arm="nothink", model="figure3"):
    """Section 4.1: measurement reliability (Cronbach's alpha, CR, AVE), human vs LLM.
    Model-independent (a score-level property); pulled from the same provider as T4.1."""
    from floodllm.datasets import build_survey_dataset
    from floodllm.reliability import AI_CP, CONS, FULL, ai_df_run1, metrics

    human_metrics, human_n = metrics(build_survey_dataset(grouping="mgnmg"))
    ai_metrics, ai_n = metrics(ai_df_run1(AI_CP))

    def fl(value, threshold):
        return f"{value:.2f}" if value >= threshold else f"{value:.2f}*"

    doc.add_heading("Table 1. Measurement reliability", level=2)
    doc.add_paragraph().add_run(
        "Cronbach's α, average variance extracted (AVE), and composite reliability (CR), human "
        f"vs LLM. Human survey (n={human_n}) vs LLM-generated household (n={ai_n}). α "
        "single-run (design lock). AVE and CR from a joint 5-factor CFA (standardized loadings). "
        "* = below threshold (α or CR under .60, or AVE under .50)."
    ).italic = True

    # grouped header: α | AVE | CR, each split Human / LLM; construct = full name (abbreviation)
    table = doc.add_table(rows=2, cols=7)
    table.style = "Table Grid"

    _bold(table.cell(0, 0).merge(table.cell(1, 0)), "Construct")
    _bold(table.cell(0, 1).merge(table.cell(0, 2)), "α")
    _bold(table.cell(0, 3).merge(table.cell(0, 4)), "AVE")
    _bold(table.cell(0, 5).merge(table.cell(0, 6)), "CR")
    for col in (1, 3, 5):
        _bold(table.cell(1, col), "Human")
        _bold(table.cell(1, col + 1), "LLM")

    for construct in CONS:
        a_h, cr_h, av_h = human_metrics[construct]
        a_ai, cr_ai, av_ai = ai_metrics[construct]
        cells = table.add_row().cells
        cells[0].text = f"{FULL[construct]} ({construct})"
        cells[1].text = fl(a_h, .60); cells[2].text = fl(a_ai, .60)
        cells[3].text = fl(av_h, .50); cells[4].text = fl(av_ai, .50)
        cells[5].text = fl(cr_h, .60); cells[6].text = fl(cr_ai, .60)
    _metric_notes(doc, [
        ("Cronbach's α", "Internal consistency of a construct's items.", "≥ .70 (≥ .60 exploratory)"),
        ("CR", "Composite reliability, construct reliability from the CFA.", "≥ .70"),
        ("AVE", "Convergent validity, the share of item variance a construct captures.", "≥ .50"),
        ("Asterisk (*)", "Flags a value below the exploratory floor.", "α or CR < .60, or AVE < .50"),
    ])
    return table


def add_levels_spread_table(doc, arm="nothink", model="figure3"):
    """Section 4.2: construct level (median) + between-household spread (SD ratio), human vs
    LLM. Model-independent. The LLM side is the MEDIAN across the N complete runs (each a
    single-run estimate; NOT run-averaged), with the bracket giving the [min, max] across
    runs. The §4.2 violin figure keeps a single representative run."""
    from floodllm.analysis.stats_providers import compute_levels_spread_runs

    stats = compute_levels_spread_runs(arm)
    human_n = int(stats["human_n"].iloc[0])
    n_runs = int(stats["n_runs"].iloc[0])

    doc.add_heading("Table 2. Construct levels and between-household spread", level=2)
    doc.add_paragraph().add_run(
        f"Human survey (n={human_n}) vs LLM-generated household. LLM values are the median "
        f"across {n_runs} runs, each a complete single-run estimate (not run-averaged); the bracket "
        "is the min to max across runs (the LLM median is identical across runs). Human is one fixed "
        "dataset. SD ratio is SD(LLM) divided by SD(human). Below about 0.9 means the LLM compresses "
        "household-to-household variation."
    ).italic = True

    # grouped header: row 0 = Median | SD groups (+ Construct, SD ratio spanning both rows);
    # row 1 = Human / LLM under each group.
    table = doc.add_table(rows=2, cols=6)
    table.style = "Table Grid"

    _bold(table.cell(0, 0).merge(table.cell(1, 0)), "Construct")
    _bold(table.cell(0, 1).merge(table.cell(0, 2)), "Median")
    _bold(table.cell(0, 3).merge(table.cell(0, 4)), "SD")
    _bold(table.cell(0, 5).merge(table.cell(1, 5)), "SD ratio (LLM / human)")
    for col, lab in [(1, "Human"), (2, "LLM [run range]"), (3, "Human"), (4, "LLM [run range]")]:
        _bold(table.cell(1, col), lab)

    def ai(val, lo, hi):
        rng = "" if f"{lo:.2f}" == f"{hi:.2f}" else f" [{lo:.2f}, {hi:.2f}]"   # drop degenerate range
        return f"{val:.2f}{rng}"

    for row in stats.itertuples(index=False):
        cells = table.add_row().cells
        cells[0].text = f"{row.construct_label} ({row.construct})"
        cells[1].text = f"{row.human_median:.2f}"
        cells[2].text = ai(row.ai_median, row.ai_median_min, row.ai_median_max)
        cells[3].text = f"{row.human_sd:.2f}"
        cells[4].text = ai(row.ai_sd, row.ai_sd_min, row.ai_sd_max)
        cells[5].text = ai(row.sd_ratio, row.sd_ratio_min, row.sd_ratio_max)
    _metric_notes(doc, [
        ("Median", "Construct level (central score) on the 1 to 5 scale, human vs LLM.", "—"),
        ("SD", "Between-household standard deviation (spread) on the 1 to 5 scale.", "—"),
        ("SD ratio", "SD(LLM) divided by SD(human), a dispersion-fidelity measure.",
         "1.0 = equal, below ~0.9 = LLM compresses"),
        ("LLM [run range]", "LLM value = median across the N runs; bracket = min-max across runs, "
         "shown only where it varies (the median is identical across runs).", "narrow = run-stable"),
    ])
    return table


def add_structure_table(doc, arm="nothink", model="figure3"):
    """Section 4.3: pooled structural betas, human vs LLM. Human is fixed; the LLM side is the
    MEDIAN across the N complete runs per path (each fit independently, not run-averaged),
    with the bracket = [min, max] across runs and the star from the median per-run p."""
    from floodllm.analysis.stats_providers import compute_structure_runs

    stats = compute_structure_runs(arm, model)
    human_n = int(stats["human_n"].iloc[0])
    ai_n = int(stats["ai_n"].iloc[0])
    n_runs = int(stats["n_runs"].iloc[0])

    doc.add_heading("Table 3. Structural path coefficients", level=2)
    cap = doc.add_paragraph()
    cap.add_run(
        f"{_MODEL_LABEL.get(model, model)}. Human survey (n={human_n}) vs LLM-generated household "
        f"(n={ai_n}). The LLM standardized β is the median across {n_runs} runs, each fit "
        "independently (not run-averaged), with the bracket giving the min to max across runs. "
        "Stars: *** p<.001, ** p<.01, * p<.05 (LLM star from the median per-run p)."
    ).italic = True

    # grouped header: Standardized β spanning Human / LLM; #, Path, Gap span both rows
    table = doc.add_table(rows=2, cols=5)
    table.style = "Table Grid"
    _bold(table.cell(0, 0).merge(table.cell(1, 0)), "#")
    _bold(table.cell(0, 1).merge(table.cell(1, 1)), "Path")
    _bold(table.cell(0, 2).merge(table.cell(0, 3)), "Standardized β")
    _bold(table.cell(0, 4).merge(table.cell(1, 4)), "Gap")
    _bold(table.cell(1, 2), "Human")
    _bold(table.cell(1, 3), "LLM [run range]")
    for row in stats.itertuples(index=False):
        cells = table.add_row().cells
        cells[0].text = f"P{row.path_num}"
        cells[1].text = row.path.replace("->", " → ")
        cells[2].text = _beta(row.human_beta, row.human_p)
        cells[3].text = _beta_ci(row.ai_beta, row.ai_p, row.ai_beta_min, row.ai_beta_max)
        cells[4].text = f"{row.gap:+.2f}"
    _metric_notes(doc, [
        ("Standardized β", "Strength and direction of a structural path (LLM = median of runs).",
         "≈0.10 small / 0.30 moderate / 0.50 large"),
        ("Run range [ , ]", "Min and max of the LLM β across the N runs.", "narrow = run-stable"),
        ("Stars", "Path significance (LLM from the median per-run p).", "*** p<.001, ** p<.01, * p<.05"),
        ("Gap", "LLM β minus human β, the fidelity gap.", "≈0 = match, opposite sign = opposite direction"),
        ("n/a", "Non-estimable path.", "|β| > 1.2 (e.g. collinearity)"),
    ])
    return table


def add_equity_tables(doc, arm="nothink", model="figure3"):
    """Section 4.4: within-group spread (Table 4A), between-group level (Table 4B, Welch's t), and
    within-group structure with a sign+existence verdict (Table 4C). The LLM side is the MEDIAN
    across the N complete runs (not run-averaged); spread shows the [min,max] run range, structure
    shows median betas (per-path run range is in structural_betas_by_group.csv). 4B/4C reuse the
    shared floodllm.tables.equity providers, so the .docx cannot drift from the .txt table. The
    §4.4 violin figure keeps a single representative run."""
    from floodllm.analysis.stats_providers import compute_equity_runs

    stats = compute_equity_runs(arm, model)
    n_runs = int(stats["n_runs"].iloc[0])
    spread = stats[stats["section"] == "spread"]

    doc.add_heading("Table 4A. Within-group spread (SD ratio LLM / human)", level=2)
    doc.add_paragraph().add_run(
        f"LLM-generated household. SD ratio = median across {n_runs} runs (not run-"
        "averaged), bracket = min to max across runs. A ratio below about 0.9 means the LLM "
        "compresses within-group household-to-household variation."
    ).italic = True
    # wide layout: one row per construct; grouped header MG | NMG, each split SD ratio | run range
    ta = doc.add_table(rows=2, cols=5)
    ta.style = "Table Grid"
    _bold(ta.cell(0, 0).merge(ta.cell(1, 0)), "Construct")
    _bold(ta.cell(0, 1).merge(ta.cell(0, 2)), "MG (n=148)")
    _bold(ta.cell(0, 3).merge(ta.cell(0, 4)), "NMG (n=789)")
    for col in (1, 3):
        _bold(ta.cell(1, col), "SD ratio")
        _bold(ta.cell(1, col + 1), "Run range")
    by_gc = {(r.group, r.construct): r for r in spread.itertuples(index=False)}
    order = list(dict.fromkeys((r.construct, r.construct_label) for r in spread.itertuples(index=False)))
    for construct, clabel in order:
        cells = ta.add_row().cells
        cells[0].text = f"{clabel} ({construct})"
        for j, g in enumerate(["MG", "NMG"]):
            r = by_gc.get((g, construct))
            cells[1 + j * 2].text = "—" if r is None else f"{r.sd_ratio:.2f}"
            cells[2 + j * 2].text = "—" if r is None else f"[{r.sd_ratio_min:.2f}, {r.sd_ratio_max:.2f}]"
    _metric_notes(doc, [
        ("SD ratio (within group)", "SD(LLM) divided by SD(human) inside one stratum (median of runs).",
         "below ~0.9 = LLM compresses within-group variation"),
        ("Run range [ , ]", "Min and max of the within-group SD ratio across the N runs.", "narrow = run-stable"),
    ])

    # ---- Table 4B: BETWEEN-group LEVEL (direct decision-factor equity; shared provider, no drift) ----
    from floodllm.tables.equity import between_group_levels, within_group_structure

    def _gap(value, p_value):
        return f"{value:+.2f} ({_star(p_value) or 'n.s.'})"

    doc.add_heading("Table 4B. Between-group level difference (does the LLM reproduce the human MG–NMG gap?)", level=2)
    doc.add_paragraph().add_run(
        "Per construct, Welch's two-sample t-test of the marginalized (MG) vs non-marginalized (NMG) mean, "
        "run separately on the human side and the LLM side; gap = mean(MG) − mean(NMG). This is the direct "
        "decision-factor equity comparison: the verdict asks whether the LLM reproduces the human between-group "
        "gap. A same-sign gap is partly circular, because the marginalization strata are defined from the "
        "demographic attributes supplied to the model, so read the direction and the reproduction verdict, not "
        "the magnitude; the non-circular signal is a manufactured gap where the human groups do not differ."
    ).italic = True
    tb = doc.add_table(rows=1, cols=4)
    tb.style = "Table Grid"
    _header_row(tb, ["Construct", "Human gap (p)", "LLM gap (p)", "Verdict"])
    for con, clabel, gh, ph, ga, pa, verdict in between_group_levels(arm, model):
        cells = tb.add_row().cells
        cells[0].text = f"{clabel} ({con})"
        cells[1].text = _gap(gh, ph)
        cells[2].text = _gap(ga, pa)
        cells[3].text = verdict
    _metric_notes(doc, [
        ("Verdict", "Whether the LLM reproduces the human MG–NMG level gap.",
         "reproduced / distorted / LLM MANUFACTURES (human ~flat, LLM imposes a gap)"),
        ("Same-sign level gap", "Direction the LLM reproduces; partly entailed by the supplied demographics.",
         "read direction, not magnitude (circularity)"),
        ("LLM MANUFACTURES", "Human groups do not differ, but the LLM imposes a between-group gap.",
         "non-circular equity signal (not entailed by the demographics)"),
    ])

    # ---- Table 4C: WITHIN-group STRUCTURE with sign+existence verdict (the pathway equity) ----
    doc.add_heading("Table 4C. Within-group structure (standardized β, human / LLM, with sign+existence verdict)", level=2)
    doc.add_paragraph().add_run(
        f"Per-group fit of the {_MODEL_LABEL.get(model, model)}. LLM β = median across {n_runs} runs "
        "(per-path run range in structural_betas_by_group.csv). *** p<.001, ** p<.01, * p<.05. The verdict "
        "compares the human and LLM path by sign and existence only — magnitude is not interpreted: match, "
        "reversal, manufacture (human ~0 / n.s. but LLM significant), erasure (human significant but LLM "
        "n.s.), direction-ok (same sign, LLM significant, human same-sign but n.s.), or — (neither side "
        "significant). MG n=148 is power-limited, so most MG human paths are non-significant; read the MG "
        "verdicts with caution. The between-group β comparison is not reported (measurement non-invariance "
        "makes a cross-group β magnitude uninterpretable); the cross-group structural read is at the sign "
        "level in the text."
    ).italic = True
    # grouped header: MG | NMG strata, each split Human / LLM / Verdict; #, Path span both rows
    tc = doc.add_table(rows=2, cols=8)
    tc.style = "Table Grid"
    _bold(tc.cell(0, 0).merge(tc.cell(1, 0)), "#")
    _bold(tc.cell(0, 1).merge(tc.cell(1, 1)), "Path")
    _bold(tc.cell(0, 2).merge(tc.cell(0, 4)), "MG (n=148)")
    _bold(tc.cell(0, 5).merge(tc.cell(0, 7)), "NMG (n=789)")
    for base in (2, 5):
        _bold(tc.cell(1, base), "Human")
        _bold(tc.cell(1, base + 1), "LLM")
        _bold(tc.cell(1, base + 2), "Verdict")
    for pnum, label, mg, nmg in within_group_structure(arm, model):
        cells = tc.add_row().cells
        cells[0].text = str(pnum)
        cells[1].text = label.replace("->", " → ")
        for j, side in enumerate((mg, nmg)):
            hb, hp, ab, ap, verdict = side
            base = 2 + j * 3
            cells[base].text = _beta(hb, hp)        # _beta renders nan as "n/a"
            cells[base + 1].text = _beta(ab, ap)
            cells[base + 2].text = verdict
    _metric_notes(doc, [
        ("Standardized β (per group)", "Path coefficient fitted within each group (LLM = median of runs).",
         "same scale as Table 3; sign + existence only, magnitude not interpreted"),
        ("Verdict", "Human-vs-LLM path fidelity inside one stratum.",
         "match / reversal / manufacture / erasure / direction-ok / — (both n.s.)"),
        ("Group sizes", "Per-group sample size.", "MG n=148 (small, read with caution), NMG n=789"),
    ])
    return ta, tb, tc


SECTION_BUILDERS = {
    "demographics": add_demographics_table,
    "compute": add_compute_table,
    "measurement": add_measurement_table,
    "levels": add_levels_spread_table,
    "structure": add_structure_table,
    "equity": add_equity_tables,
}

# Main text = Tables 1-4 (measurement, levels, structure, equity). Sample demographics (S1) and
# the model-configuration + compute table (S2) are reused/methods setup tables -> they live in the
# SI (table_SI.docx), not the main-text doc. SI order in the tuple = order in the doc.
MAIN_SECTIONS = ("measurement", "levels", "structure", "equity")
SI_SECTIONS = ("demographics", "compute")


def _refuse():
    """Fail with the reason, instead of a FileNotFoundError on a deleted source document."""
    raise RuntimeError(
        "Refusing to run floodllm/tables/to_docx.py: DECOMMISSIONED 2026-08-14 and no longer "
        "runnable. Its demographics block reads sem_paper_base/SCS_SM_Clean.docx, and "
        "sem_paper_base/ was removed once this paper's own manuscript and supplement landed "
        "(paper/main/text/Anonymized_Main_Manuscript_v2.docx, "
        "paper/SM/_source/Anonymized_Supplementary_Material_v1.docx). The committed legacy "
        "artifacts under outputs/<slug>/<sem>/ are unaffected; to rebuild one, restore "
        "sem_paper_base/ from git history first. The current supplement is built by "
        "paper/build_si_tables.py and the per-table builders under paper/.")


def build(arm="nothink", out_path=None, sections=None, model="figure3"):
    _refuse()
    sections = sections if sections is not None else MAIN_SECTIONS
    if out_path is None:
        out_path = ROOT / registry.out_root(arm) / model / "table.docx"   # per-model: outputs/<slug>/<sem>/
    out_path = Path(out_path)   # accept str from the --out CLI arg / legacy callers
    doc = Document()
    for name in sections:
        SECTION_BUILDERS[name](doc, arm, model)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    return out_path


def build_si(arm="nothink", out_path=None, model="figure3"):
    _refuse()
    """SI table doc (table_SI.docx): the reused / methods setup tables -- Table S1 sample
    demographics and Table S2 model configuration + compute cost. Separate from the
    main-text table.docx."""
    if out_path is None:
        out_path = ROOT / registry.out_root(arm) / model / "table_SI.docx"
    return build(arm=arm, out_path=out_path, sections=SI_SECTIONS, model=model)


def main(arm="nothink", out_path=None, sections=None, model="figure3"):
    _refuse()
    path = build(arm=arm, out_path=out_path, sections=sections, model=model)
    print(f"saved -> {path}")
    if out_path is None and sections is None:   # default full build also emits the SI tables doc
        si_path = build_si(arm=arm, model=model)
        print(f"saved -> {si_path}")
    return path


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="nothink")
    ap.add_argument("--model", default="figure3")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    main(arm=args.arm, out_path=args.out, model=args.model)
