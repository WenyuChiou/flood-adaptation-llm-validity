from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = "outputs"
DATA_DIR = "data"


def _input(primary, fallback):
    """Prefer the canonical data/ frozen-input location; fall back to the legacy
    location during the Phase-5 transition (the originals are kept until the final
    cleanup step). Returns a repo-root-relative path string."""
    return primary if (ROOT / primary).exists() else fallback


ARMS = {
    "think": {
        "checkpoint": _input("data/elicited/fiwg12bD3/llm_checkpoint_fiwg12bD3_itemwise.jsonl",
                             "outputs/llm_checkpoint_fiwg12bD3_itemwise.jsonl"),
        "runavg_csv": "outputs/ai_sem_data/llm_sem_data_fiwg12bD3_itemwise.csv",
        "singlerun_csv": "outputs/ai_sem_data/single_run/llm_sem_data_fiwg12bD3_itemwise.csv",
        "singlerun_tag": "fiwg12bD3",
        "frozen": True,
    },
    "nothink": {
        "checkpoint": _input("data/elicited/fiwg12bD3/llm_checkpoint_fiwg12bD3_itemwise_nothink.jsonl",
                             "outputs/llm_checkpoint_fiwg12bD3_itemwise_nothink.jsonl"),
        "runavg_csv": "outputs/ai_sem_data/llm_sem_data_fiwg12bD3_itemwise_nothink.csv",
        "singlerun_csv": "outputs/ai_sem_data/single_run/llm_sem_data_fiwg12bD3nt_itemwise.csv",
        "singlerun_tag": "fiwg12bD3nt",
        "frozen": True,
    },
}
