# fiwg12bD3 — frozen elicitation provenance

How the two frozen checkpoints in this directory were produced. Integrity hashes are in
`FROZEN.sha256`; verify with `python -m floodllm verify-frozen`. This run is **complete and
frozen** — it must not be re-elicited or resumed. `floodllm.elicit.run_experiment` now refuses
(loudly) any elicitation whose checkpoint basename matches a frozen arm; use a NEW `--tag` for
additional experiments. The driver scripts below were retired once the run finished (recoverable
from git history); this file is the durable record of the command that made the data.

## Common settings (both arms)
- Model: `gemma4:12b` (anchor persona + 7 added demographics: age, gender, race, education,
  English, generations, occupation; original final design otherwise).
- Profiles: full sample, 1-to-1 (one AI persona per real respondent; MG 148 / NMG 789 = 937).
- Runs: 3 (test-retest stability).
- Temperature: 0.7. Thinking: disabled. Answer-blind / profile-only (de-circularized).

## Arm 1 — think (think-then-score) → SI
- `--prompt-variant itemwise`
- Checkpoint: `llm_checkpoint_fiwg12bD3_itemwise.jsonl`
- Command:
  ```
  python run_elicitation.py --full --runs 3 --model "gemma4:12b" --temperature 0.7 \
        --prompt-variant itemwise --thinking disabled --tag fiwg12bD3 --fresh
  ```

## Arm 2 — nothink (score-only) → main text
- `--prompt-variant itemwise_nothink` (per-item "think" step removed; tests whether the
  captured rationale shapes the score).
- Checkpoint: `llm_checkpoint_fiwg12bD3_itemwise_nothink.jsonl`
- Command:
  ```
  python run_elicitation.py --full --runs 3 --model "gemma4:12b" --temperature 0.7 \
        --prompt-variant itemwise_nothink --thinking disabled --tag fiwg12bD3 --fresh
  ```
- Note: the nothink run was interrupted once at 821/2811 records (ollama :11434 died) and
  resumed without `--fresh` (load_checkpoint resumed the already-done keys) to completion. The
  final, complete checkpoint is what `FROZEN.sha256` pins.
