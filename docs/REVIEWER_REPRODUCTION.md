# Reviewer reproduction status

The code and the exact submitted-result source snapshot serve different purposes.
The general CLI contains older experiment configurations. Its defaults are not a
command for recreating the current submission.

## Preserved scientific source

The Q7-v2 analysis source is pinned to commit
`cddeba8a26466e1a6593217bc0af3feff0eea91f`. Two core files,
`floodllm/analysis/invariance.py` and `floodllm/analysis/stats_providers.py`,
were compared with the saved candidate source and match after normalizing line endings.
The current development loader has changed, so a replay must use the pinned source
in an isolated workspace and write to a new output directory. The historical
commit is a provenance identifier; its availability in a local Git object database
does not establish that it is present in a public clone.

The saved candidate rebuild refits CFA and SEM from saved responses. It does not
make new LLM calls. Numerical replay and acceptance of the statistical models are
separate checks. Poor measurement fit remains a limitation even when estimates
can be reproduced.

## Models and execution records

The submitted Sonnet Q7-v2 family retains per-run metadata. The matching Gemma
Q7-v2 execution metadata was not found. The author approved the preserved
historical settings as a rerun target, without treating them as observations of
the missing original execution.

| Record | Preserved information |
| --- | --- |
| Historical Gemma main run | `gemma4:12b`, recorded model digest, Ollama 0.32.5, temperature 0.7, output cap 256, thinking disabled |
| Historical Gemma profile experiment | Same recorded model digest, Ollama 0.33.3, temperature 0.7, output cap 256, thinking disabled |
| Submitted Sonnet Q7-v2 | `claude-sonnet-4-6`, temperature 0.7, top-k 64, output cap 256, thinking disabled |

Null or missing provider defaults remain unknown. The saved seed describes the
profile/scheduling record and does not establish a backend sampling seed or
deterministic generation. Resumed-run new-call counters are not a measure of
checkpoint completeness. No new generation is needed to reanalyse saved responses.

## Profile-experiment replay gap

The saved Figure 12 builder requires two additional checkpoint hashes for the
context-only and partial-profile settings. Those exact checkpoints were not
located in the verified local collection. Earlier archived profile-experiment
checkpoints have different hashes and cannot substitute for them. The submitted
figure and its saved summary tables are preserved; a complete raw-response replay
of this figure is not established by the currently available files.

## Current submission catalog

The clean submission contains 12 figures, one main table, Text S1–S4 and
Tables S1–S20. The old `paper/si_numbering.py` registry has a different table
layout and must not overwrite this supplement.

With authorized local artifacts available, create a fresh catalog and sanitized
settings snapshot using the standard-library command below (Git is also required).

```sh
python scripts/prepare_reviewer_snapshot.py --project-root PATH_TO_PRIVATE_PROJECT --submission-package PATH_TO_CLEAN_PACKAGE --output NEW_SNAPSHOT_DIRECTORY --media-bindings REVIEWED_MEDIA_BINDINGS_JSON
```

The command checks the catalog and figure bindings and writes hashes and selected
settings. If Word contains resized or relabeled display variants, provide a separately
reviewed binding receipt with the exact manuscript, embedded-media and HD hashes.
The command checks this declared association; it does not certify image equivalence.
Its status is `CATALOGED_NOT_REPRODUCTION_ACCEPTANCE`: it does not certify
that the analyses have been rebuilt. Household survey rows, generated responses,
credentials and manuscript body text remain outside Git.

## Validation environment

[requirements-reviewer.txt](../requirements-reviewer.txt) pins the observed offline
validation environment on Windows with CPython 3.14. It is separate from historical
model-generation metadata. Install it in a new environment; leave existing research
environments and frozen artifacts intact.

```sh
python -m pip install -r requirements-reviewer.txt
```

Set `PYTHONHASHSEED=0` before starting Python, as shown in the main README.
Offline tests do not call either LLM. Tests skipped for unavailable private inputs
provide no numerical reproduction evidence.

## Release acceptance

A reviewer-ready release requires a pinned scientific source bundle, verified
authorized input hashes, a complete figure/table-to-builder mapping, successful
replay comparisons, completed code review, and a clean publication-history check.
These remain explicit acceptance criteria rather than claims established by the
catalog command or the development CLI.
