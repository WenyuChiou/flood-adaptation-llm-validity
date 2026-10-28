# Flood-adaptation survey analysis and language-model comparisons

Python source for household survey processing, confirmatory factor analysis,
structural equation modeling, language-model elicitation, and figure/table generation.

This repository contains code and selected non-identifying reproducibility records.
Household microdata, generated household-level responses, manuscript drafts, advisor
comments, presentations, local credentials and generated research outputs stay local.

## Layout

| Path | Purpose |
| --- | --- |
| `floodllm/` | Analysis, elicitation, backend, plotting and table modules |
| `src/` | Legacy analysis and figure entry points |
| `paper/*.py` | Manuscript/table assembly source; some utilities require private source documents |
| `analysis/fidelity_scan.py` | Standalone comparison utility |
| `scripts/` | Experiment utilities and the publication-boundary checker |
| `tests/` | Tests and aggregate regression reference values |
| `data/README.md` | Local input and privacy guidance |
| `data/elicited/fiwg12bD3/` | Integrity hashes and provenance only; no raw checkpoints |

Legacy arm names and frozen-run provenance identify the settings under which those
runs were produced. They should not be treated as a description of every later analysis.

## Setup

Use Python 3.10 or newer and a project environment:

```sh
python -m venv .venv
# Activate the environment using the command appropriate to your shell.
python -m pip install -r requirements.txt
python -m floodllm --help
```

Authorized users must supply the study inputs locally; see `data/README.md`.
API backends read keys from environment variables. Never put keys in source files.
Model calls are separate from the offline publication checks below.

## Before committing or publishing

These checks need only Python and Git:

```sh
python scripts/check_public_files.py
python -m unittest discover -s tests -p test_public_files.py
```

The checker inspects the actual Git index, so it catches private files added with
`git add -f` even when ignore rules would normally hide them. It permits source,
selected documentation and pinned integrity records, rejects unexpected files and
symlinks, and checks known credential patterns without printing matched values.
The same checks run in GitHub Actions.

This is a current-tree check, not a general personal-data audit or a Git-history
redaction tool. Removing a tracked file in a new commit does not remove earlier copies.

## Scientific reproducibility

The original private inputs and their direct reproduction dependencies must be
preserved locally. Do not rerun a frozen experiment to fill a missing file.
`tests/test_reproducibility.py` skips its frozen-input checks when those inputs are
absent. A clean clone therefore does not, by itself, reproduce the study analyses.

## Offline analysis-code tests

With the optional test dependencies installed, run:

```sh
PYTHONHASHSEED=0 python -m pytest tests -q
```

On PowerShell, set `$env:PYTHONHASHSEED = "0"` before the Python command.
Synthetic-household tests cover prompt rendering, paired wording-pilot design,
analysis-cohort filtering, and multiplicity correction without private survey files
or model calls. Tests tied to private frozen inputs explicitly skip when those
inputs are unavailable; those skips are not a scientific reproduction claim.

The CSV analysis loader applies the recorded household exclusion before figures
and tables use generated responses. Elicitation profile IDs remain unchanged.
Model-locked arms reject conflicting CLI model overrides, and score-only arms
disable backend thinking through their prompt protocol.

Advisor-reply/manuscript-replacement utilities and scripts that package fixed local
presentation assets remain local, even when their filenames end in `.py`. The
publication checker rejects those known local-only paths if force-added.

The measurement and group-pathway figures also use local aggregate tables under
`paper/SM/tables/_data/`, including `SI_modelfit_human.csv`,
`SI_modelfit_LLM.csv`, and `SI_structure_bygroup.csv`. Preserve those inputs locally
with the source data; they are not bundled into this code-only repository. Table
builders retain their explicit numbering registry, which must be reconciled with
the target document before rebuilding a manuscript or supplement.
