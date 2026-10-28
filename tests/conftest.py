"""Synthetic households for tests that do not require the private survey."""
import pandas as pd
import pytest
from floodllm import config


@pytest.fixture
def synthetic_survey():
    rows = []
    for group in ("MG", "NMG"):
        for flood_area in ("1", "2"):
            for experience in ("1", "2"):
                for _ in range(2):
                    rows.append({"_group": group, "Q7": flood_area,
                                 "Q14": experience, "Q5": "2",
                                 config.AGE_COL: "3"})
    return pd.DataFrame(rows)
