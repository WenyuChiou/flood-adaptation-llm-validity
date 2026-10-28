# Local research inputs

The repository does not distribute household survey microdata, persona records,
generated household-level responses, raw model outputs or checkpoint files.

Authorized local runs may use `data/survey/processed_data_value_EY.csv` and the
checkpoint paths registered in `floodllm/paths.py`. Supply these files through the
approved research-data arrangements; do not add them to Git.

`elicited/fiwg12bD3/FROZEN.sha256` and `PROVENANCE.md` are non-identifying
integrity/protocol records for a legacy frozen experiment. They contain no response
records. Preserve the matching private inputs locally; use a new experiment tag
instead of overwriting a frozen run.

Generated outputs remain local under `outputs/`. The same applies to unpublished
manuscripts, supplementary material, advisor reviews and high-resolution figure releases.
