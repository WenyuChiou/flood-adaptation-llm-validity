"""Model registry -- single source of truth mapping an LLM to where its ANALYSIS outputs go.

Every place that writes an AI RESULT (figures, tables, SEM exports, the compute table) routes by
the model's `out_root`, so each model's results live under its own `outputs/<slug>/` directory
(e.g. outputs/gemma4-12b/, outputs/llama3.1-8b/). `arm` is the key into paths.ARMS (the data/LLM
selector); the SEM spec ("figure3" 9-path / "fe" 12-path) is an ORTHOGONAL axis chosen per run and
is the INNER directory -> outputs/<slug>/<sem>/{paper_figs,paper_tables,sem_results}/.

Cross-model run machinery (median-of-runs checkpoint, n_hh / n_runs) is wired in a later step per
analysis/CROSS_MODEL_PLAN.md; this module currently owns the OUTPUT-ROUTING layer.
"""
from dataclasses import dataclass
from pathlib import PurePosixPath

from floodllm.paths import ARMS


def slug(name):
    """LLM display name -> filesystem-safe folder slug. 'gemma4:12b' -> 'gemma4-12b'."""
    return name.replace(":", "-").replace("/", "-")


@dataclass(frozen=True)
class ModelEntry:
    display: str          # human caption for tables/figures
    arm: str              # key into paths.ARMS (which CSV/checkpoint)
    out_root: str         # output base; results land at <out_root>/<sem>/...
    is_si: bool = False   # True -> figures route to paper_figs/si/, SEM to sem_results/think_si/
    frozen: bool = False  # True -> the orchestrator refuses to overwrite (the gemma main)
    # Token/time meter. It is READ by floodllm/tables/to_docx.py::add_compute_table, the retired
    # per-model table_SI.docx builder -- NOT by the current SI config table, whose rows are literal
    # (paper/build_si_tables.py::config_table contains no reference to usage_json). It is also the
    # recorded source the config table's compute footnote was transcribed from. Saying it "feeds
    # the SI config table" would be false in the direction that matters: someone would go looking
    # for a data path that does not exist. None = no compute table.
    usage_json: str = None


# gemma4:12b is the MAIN model: both arms (nothink main + think SI) live under outputs/gemma4-12b/.
REGISTRY = {
    "nothink": ModelEntry(                       # gemma4:12b, score-only -- MAIN TEXT
        display="gemma4:12b, score-only", arm="nothink", out_root="outputs/gemma4-12b",
        is_si=False, frozen=True,
        usage_json="outputs/gemma4-12b/usage_fiwg12bD3x10_itemwise_nothink.json"),
    "think": ModelEntry(                         # gemma4:12b, reasoning -- SI
        display="gemma4:12b, think", arm="think", out_root="outputs/gemma4-12b",
        is_si=True, frozen=True, usage_json=None),
    "llama31_nothink": ModelEntry(               # cross-model, no-think, NOT frozen
        display="llama3.1:8b, score-only", arm="llama31_nothink", out_root="outputs/llama3.1-8b",
        is_si=True, frozen=False,
        usage_json="outputs/llama3.1-8b/usage_llama31-8b_itemwise_nothink.json"),
    "mistral7_nothink": ModelEntry(              # cross-model, no-think, NOT frozen
        display="mistral:7b, score-only", arm="mistral7_nothink", out_root="outputs/mistral-7b",
        is_si=True, frozen=False,
        usage_json="outputs/mistral-7b/usage_mistral-7b_itemwise_nothink.json"),
    "sonnet46_nothink": ModelEntry(              # LEGACY: old 24-human-retained-item arm
        display="LEGACY claude-sonnet-4-6, human-retained 24 items", arm="sonnet46_nothink", out_root="outputs/sonnet-4-6",
        is_si=False, frozen=False,
        usage_json="outputs/sonnet-4-6/usage_sonnet-4-6_itemwise_nothink.json"),
    # Discussion-only ablations on gemma4:12b (mechanism/robustness; SI). Outputs isolated under
    # outputs/ablations/ so they never touch the main gemma4-12b/ tree.
    "gemma_noperp_nothink": ModelEntry(          # strips household attributes, keeps persona role (generic-resident baseline)
        display="gemma4:12b, shared context", arm="gemma_noperp_nothink",
        out_root="outputs/ablations/gemma_noperp", is_si=True, frozen=False,
        usage_json="outputs/ablations/gemma_noperp/usage_gemma_noperp_itemwise_nothink.json"),
    "gemma_noflood_nothink": ModelEntry(         # no flood cue (SFHA + flood-experience stripped)
        display="gemma4:12b, profile without flood cues", arm="gemma_noflood_nothink",
        out_root="outputs/ablations/gemma_noflood", is_si=True, frozen=False,
        usage_json="outputs/ablations/gemma_noflood/usage_gemma_noflood_itemwise_nothink.json"),
    # Survey-faithful arm: all 37 items, adaptation routed by tenure, and its OWN purified
    # measurement model rather than the human's surviving items. Its outputs stay under
    # its registered output directory, separate from the frozen gemma4-12b tree, whose figures are built
    # from a different instrument and are not comparable item for item.
    "gemma_survey": ModelEntry(
        display="gemma4:12b, full instrument, own retained items", arm="gemma_survey",
        out_root=str(PurePosixPath(ARMS["gemma_survey"]["checkpoint"]).parent), is_si=True, frozen=False,
        usage_json=ARMS["gemma_survey"]["usage_json"]),
    "sonnet_survey": ModelEntry(              # frontier model on the SAME full instrument
        display="claude-sonnet, full instrument, own retained items", arm="sonnet_survey",
        out_root=str(PurePosixPath(ARMS["sonnet_survey"]["checkpoint"]).parent), is_si=False, frozen=False,
        usage_json=ARMS["sonnet_survey"]["usage_json"]),
}


def by_arm(arm):
    """Resolve the ModelEntry for an arm. Writers call this to get out_root / is_si / usage_json.
    Raises KeyError (with the known arms) for an unregistered arm -- so a stray arm can never
    silently write into the wrong model's tree."""
    try:
        return REGISTRY[arm]
    except KeyError:
        raise KeyError(f"arm {arm!r} not in registry; known: {sorted(REGISTRY)}") from None


def out_root(arm):
    """The per-model output base for an arm (for tables / sem_export path-building)."""
    return by_arm(arm).out_root


def save_kw(arm):
    """kwargs for figures.style.save -- out_root + is_si -- for an arm."""
    e = by_arm(arm)
    return {"out_root": e.out_root, "is_si": e.is_si}
