from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = "outputs"
DATA_DIR = "data"

ARMS = {
    "think": {
        "checkpoint": "outputs/llm_checkpoint_fiwg12bD3_itemwise.jsonl",
        "runavg_csv": "outputs/llm_sem_data_fiwg12bD3_itemwise.csv",
        "singlerun_csv": "outputs/itemwise_full/llm_sem_data_fiwg12bD3_itemwise.csv",
        "singlerun_tag": "fiwg12bD3",
        "frozen": True,
    },
    "nothink": {
        "checkpoint": "outputs/llm_checkpoint_fiwg12bD3_itemwise_nothink.jsonl",
        "runavg_csv": "outputs/llm_sem_data_fiwg12bD3_itemwise_nothink.csv",
        "singlerun_csv": "outputs/itemwise_full/llm_sem_data_fiwg12bD3nt_itemwise.csv",
        "singlerun_tag": "fiwg12bD3nt",
        "frozen": True,
    },
}
