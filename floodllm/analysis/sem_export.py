"""Export per-model SEM structural results into outputs/<model>/sem_results/.

Companion to the formatted paper_tables/ (T4.3 structure, T4.4 equity): this writes
the raw, full-precision structural results so each model folder is a self-contained
SEM package -

  figure3 = baseline, NO flood experience (SC, PA -> TP, CP, SP -> FI; 9 paths)
  fe      = FE-augmented, WITH flood experience (+ FE -> TP, CP, SP; 12 paths)

Per arm: nothink (score-only, main text) lands at sem_results/, think (reasoning, SI)
at sem_results/think_si/.
"""

from __future__ import annotations

from floodllm.analysis.stats_providers import (
    STRUCTURE_LAB,
    STRUCTURE_MODELS,
    compute_equity_runs,
    compute_structure_runs,
)
from floodllm import registry
from floodllm.paths import ROOT

_MODEL_DESC = {
    "figure3": "Figure 3 baseline (NO flood experience): SC, PA -> TP, CP, SP -> FI (9 paths).",
    "fe": "FE-augmented (WITH flood experience): SC, PA, FE -> TP, CP, SP -> FI (12 paths).",
}
_ARM_DIR = {"nothink": ".", "think": "think_si",            # nothink = main text, think = SI
            "llama31_nothink": ".", "mistral7_nothink": ".", "sonnet46_nothink": "."}  # cross-model arms

_ARM_LABEL = {"nothink": "score-only (main text)", "think": "reasoning/think (SI)"}

# compute_equity returns ONE frame holding both row types, so each section must be
# projected onto its own columns -- otherwise the other section's columns ride along
# as all-NaN ghost columns (and the list columns are not CSV-safe).
_STRUCT_COLS = ["section", "group", "path_key", "path_label", "path_num", "model_name",
                "tag", "human_beta", "human_p", "ai_beta", "ai_p", "ai_beta_min", "ai_beta_max",
                "n_runs", "human_n", "ai_n"]
_SPREAD_COLS = ["section", "group", "construct", "construct_label", "model_name", "tag",
                "human_n", "ai_n", "n_runs", "sd_ratio", "sd_ratio_min", "sd_ratio_max"]


def _project(frame, cols):
    return frame[[c for c in cols if c in frame.columns]]


def export_model(model, arm):
    """Write the three SEM-result CSVs for one model/arm; return (dir, n_paths)."""
    if model not in STRUCTURE_MODELS:
        raise ValueError(f"unknown model {model!r}; valid: {sorted(STRUCTURE_MODELS)}")
    # _ARM_DIR only covers the gemma arms (nothink main / think SI). Cross-model arms
    # (e.g. llama31_nothink) must be added here, or this guard relaxed, when the cross-model
    # orchestrator drives SEM exports (deferred per analysis/CROSS_MODEL_PLAN.md).
    if arm not in _ARM_DIR:
        raise ValueError(f"unknown arm {arm!r}; valid: {sorted(_ARM_DIR)}")
    base = ROOT / registry.out_root(arm) / model / "sem_results"
    out = base if _ARM_DIR[arm] == "." else base / _ARM_DIR[arm]
    out.mkdir(parents=True, exist_ok=True)

    struct = compute_structure_runs(arm, model)   # AI = median across 10 runs; ai_beta_min/max = run range
    struct.to_csv(out / "structural_betas_pooled.csv", index=False)

    equity = compute_equity_runs(arm, model)   # AI = median across 10 runs; *_min/max = run range
    _project(equity[equity["section"] == "structure"], _STRUCT_COLS).to_csv(
        out / "structural_betas_by_group.csv", index=False)
    _project(equity[equity["section"] == "spread"], _SPREAD_COLS).to_csv(
        out / "spread_by_group.csv", index=False)
    return out, len(struct)


def write_readme(model, out_root="outputs"):
    spec = STRUCTURE_MODELS[model]
    base = ROOT / out_root / model / "sem_results"
    base.mkdir(parents=True, exist_ok=True)
    paths = "\n".join(
        f"  P{spec['pnum'][p]:>2}: {p[0]} -> {STRUCTURE_LAB.get(p[1], p[1])}"
        for p in spec["paths"])
    (base / "README.md").write_text(
        f"# SEM results - {model} model\n\n"
        f"{_MODEL_DESC.get(model, model)}\n\n"
        f"## Structural paths ({len(spec['paths'])})\n```\n{paths}\n```\n\n"
        "## Files\n"
        "- `structural_betas_pooled.csv` - full-sample human vs AI standardized beta + p + n, per path.\n"
        "  The AI beta is the MEDIAN across the 10 runs, with ai_beta_min / ai_beta_max = the [min,max]\n"
        "  run range (matches T4.3 + the figures). Not run-averaged.\n"
        "- `structural_betas_by_group.csv` - per-group (MG / NMG) human vs AI beta + p; AI = median across\n"
        "  10 runs (ai_beta_min/max = run range).\n"
        "- `spread_by_group.csv` - within-group SD ratio (AI / human) per construct; AI = median across 10\n"
        "  runs (sd_ratio_min/max = run range).\n"
        "- `think_si/` - the same three files for the reasoning (think) arm (SI, single run).\n\n"
        f"Arms: top level = {_ARM_LABEL['nothink']}; `think_si/` = {_ARM_LABEL['think']}.\n"
        "All nothink AI estimates = median across the 10 runs (*_min/max = [min,max] run range); think_si =\n"
        "single run. No run-averaging (scores are never averaged across runs, which would shrink household SD).\n"
        "Formatted paper versions live in `../paper_tables/` (T4.3 structure, T4.4 equity); "
        "figures in `../paper_figs/`.\n\n"
        f"semopy model specification:\n```\n{spec['desc']}\n```\n",
        encoding="utf-8",
    )


def build_all():
    gemma_root = registry.out_root("nothink")   # gemma main = the only model build_all drives
    for model in ["figure3", "fe"]:
        write_readme(model, gemma_root)
        for arm in ["nothink", "think"]:
            out, n = export_model(model, arm)
            print(f"  {model}/{arm}: {n} paths -> {out.relative_to(ROOT).as_posix()}/")


if __name__ == "__main__":
    build_all()
