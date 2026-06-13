# SurveyPaper — Flood-Adaptation Decision Pathways across Social Strata, and their LLM Recreation

Passaic River Basin (PRB, NJ/NY) household survey study. **This is a flood-adaptation paper** (target: *Water Resources Research* / a flood-risk venue) — the LLM is the *instrument*, not the subject.

- **Aim 1 (empirical):** how flood-adaptation **decision pathways differ** between marginalized (**MG**, n=148) and non-marginalized (**NMG**, n=789) households — multi-group PMT/PADM SEM (SC, PA, FE → TP, CP, SP → flood-insurance intention).
- **Aim 2 (LLM recreation):** whether LLM agents given **label-blind socioeconomic personas** of those same households **reproduce** those pathways (incl. the SC/PA structure and the MG/NMG differences), and where they diverge.

> **Status (2026-06):** Redesigned elicitation **implemented + verified** (13 regression tests; circularity removed; FE coding corrected — see below). **Arm-1 ground truth re-fit** with corrected coding. **Arm-2 pilot running** on Western open models (`gemma3:4b`, `llama3:latest`). Full run + scope validation pending. `outputs/llm_*` from older Claude/gemma runs are **pre-redesign**.

## Our work vs the advisor's old materials (kept separate)
- **OURS** = `analysis/` (new scope), `outputs/` (this session's results only), and the code we wrote/rewrote.
- **Advisor's old** = `professor_archive/`: rough Claude drafts + original instrument/hypotheses docx + `outputs_pre_redesign/` (37 pre-redesign result files, built on the retracted levee/EBS findings). Reference only.
- **Code provenance** = `CODE_PROVENANCE.md` — code can't be foldered (every script imports `config`/`sem_analysis` from root), so this marks which scripts are ours-new / ours-rewritten / advisor-origin-superseded.

## Layout
| Path | Contents |
|---|---|
| `*.py` (root) | Pipeline + analysis — **runs from repo root**. **OURS-new:** `pilot_diagnostics.py`, `path_hypothesis_check.py`, `cfa_fit.py`, `viz_distributions.py`, `viz_radar.py`. **OURS-rewritten:** `config.py`, `run_elicitation.py`, `sem_analysis.py`. **Advisor-origin (superseded / SI):** `alignment_metrics.py`, `variance_diagnostic.py`, `cross_model_summary.py`, `build_findings_docx.py`, `extract_reasons.py`. **Unchanged:** `llm_backends.py`. Provenance → `CODE_PROVENANCE.md` |
| `data/survey/processed_data_value_EY.csv`, `*.xlsx` | Survey data (`config.SURVEY_CSV`; repo-root fallback) |
| `tests/` | Regression tests (`test_elicitation_redesign.py`, 14 passing) |
| `outputs/` | **OUR results only** (this session): corrected `sem_paths_survey.csv`, gemma3:4b / llama3 Western pilots, `fig_distributions.png`, `fig_radar_*.png` |
| `analysis/` | **Our analysis + the new paper scope** (read order below) + `source_extracts/` |
| `professor_archive/` | Advisor's old materials: rough Claude drafts + instrument/hypotheses docx + **`outputs_pre_redesign/`** (37 pre-redesign result files) |

## `analysis/` — the authoritative scope, read in order
1. **`PIVOT_ANALYSIS.md`** — rigor diagnosis + **corrections banner** (FE-coding artifact → the "levee effect" is **retracted**; "equity blind spot" **retracted**; the "MG coping chain breaks" narrowed to two paths).
2. **`DESIGN_METRICS_PLAN.md`** — layered human-vs-LLM metric ladder (L0–L4); 3 lessons from the `toy/llm-aimh` template.
3. **`ELICITATION_REDESIGN_SPEC.md`** — redesigned elicitation (structural-only persona; FE factual; per-construct stateless) + templates + pilot protocol.
4. **`PRE_REGISTRATION.md`** — frozen primary analysis (L1 variance + L2 invariance), pass-bars, Scenario X/Y, claims-NOT-to-make.
5. **`DESIGN_RIGOR_VALIDATION.md`** — comparison-strategy decision + go/no-go.
6. **`SCOPE_VALIDATION.md`** — reviewer-grade publishability verdict (GO, medium risk; framing is the risk, not stats) + novelty/scope/rigor must-fixes + WRR-vs-IJDRR venue.
7. *(superseded)* **`FINDINGS.md`** — the original pre-redesign run (kept for provenance).

**Reference:** **`PUBLISHED_SEM_RESULTS.md`** — the published paper's CFA/SEM tables (S2/S3/S7) = the **authoritative Arm-1 measurement model**, plus a consistency check vs our semopy re-fit (α + fit match; CP/SP AVE differ by estimator).

## Corrected Aim-1 result (`sem_paths_survey.csv`, formal cross-group tests)
Only **two** structural paths genuinely differ MG vs NMG: **SC→CP** (social capital → coping efficacy works for NMG, not MG) and **SP→INS** (institutional trust → insurance for NMG, not MG). **FE→TP is positive in both groups** (flooded → higher threat; **no levee effect** here). MG lower SC/PA. Published CFA/SEM ground truth (Table S2/S3/S7) → `analysis/PUBLISHED_SEM_RESULTS.md`.

## Setup
```powershell
pip install -r requirements.txt          # core: numpy / pandas / scipy / semopy / matplotlib
# Arm 2 also needs a local Ollama server (https://ollama.com): ollama pull gemma3:4b llama3:latest
```
**Data & secrets (not committed, see `.gitignore`):** the survey microdata
(`processed_data_value_EY.csv`, `*.xlsx`) is git-ignored for household privacy — place it at
`data/survey/` before running Arm 1 (the repo root is still accepted as a fallback; available on
request). The frozen LLM checkpoints live under `data/elicited/fiwg12bD3/` and are hash-pinned by
`data/elicited/fiwg12bD3/FROZEN.sha256` (verify with `python -m floodllm verify-frozen`). API keys:
set the `ANTHROPIC_API_KEY` environment variable; never commit a key file.

## Reproduce
```powershell
# Arm 1 — empirical pathways (corrected coding + CFA-purified items)
python sem_analysis.py --survey
python path_hypothesis_check.py --paths outputs/sem_paths_survey.csv   # MG vs NMG per-path tests
python viz_distributions.py                                            # human construct distributions

# Arm 2 — LLM recreation (Western open models in config.MODELS), pilot scale
python run_elicitation.py --full --profiles 30 --runs 2 --brief --fresh
python pilot_diagnostics.py --label gemma3-4b        # L1 SD / signal / FE-direction / degeneracy
python viz_distributions.py --llm gemma3-4b llama3-latest
python sem_analysis.py --data outputs/ai_sem_data/llm_sem_data_gemma3-4b.csv --label gemma3-4b
python path_hypothesis_check.py --paths outputs/sem_paths_gemma3-4b.csv   # does the LLM reproduce SC→CP / SP→INS?
```
