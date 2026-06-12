from floodllm import config

# Canonical model constants (the leaf module owns these so datasets.py and sem.py
# import ONE definition -- prevents the two from silently diverging).
GROUP_PREDICTOR = "MG_dummy"   # the pooled-model group dummy column
INSURANCE = "INS"              # observed outcome (survey Q27 / LLM action_insurance)


def _construct_composite(df, construct):
    """Row-wise mean of a construct's items (or the FE/INS column itself)."""
    if construct in config.CONSTRUCT_ITEMS:
        cols = [c for c in config.CONSTRUCT_ITEMS[construct] if c in df.columns]
        return df[cols].mean(axis=1)
    return df[construct]            # FE / INS already single columns


def _used_item_columns():
    cols = []
    for lat in config.CONSTRUCT_ITEMS:
        cols += config.CONSTRUCT_ITEMS[lat]
    return cols
