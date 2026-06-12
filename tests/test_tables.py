import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "data" / "elicited" / "fiwg12bD3" / "FROZEN.sha256"
EXPECTED = ROOT / "tests" / "repro_expected.json"


def _frozen_data_present():
    if not FROZEN.exists():
        return False
    for line in FROZEN.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        _sha, rel = line.split(None, 1)
        if not (ROOT / rel.strip()).exists():
            return False
    return True


pytestmark = pytest.mark.skipif(
    not _frozen_data_present(), reason="frozen fiwg12bD3 data absent"
)


def test_table_registry_writes_nonempty_outputs():
    from floodllm.tables import TABLE_REGISTRY

    for key, run in TABLE_REGISTRY.items():
        path = Path(run(arm="nothink"))
        assert path.exists(), key
        assert path.read_text(encoding="utf-8").strip(), key


def test_compute_structure_matches_pinned_betas():
    from floodllm.analysis.stats_providers import compute_structure

    expected = json.loads(EXPECTED.read_text(encoding="utf-8"))["structure_beta"]
    stats = compute_structure("nothink")
    for row in stats.itertuples(index=False):
        exp = expected[f"{row.iv}->{row.dv}"]
        assert abs(row.human_beta - exp["human"]) < 5e-3, f"human {row.iv}->{row.dv} beta drifted"
        assert abs(row.ai_beta - exp["ai"]) < 5e-3, f"AI {row.iv}->{row.dv} beta drifted"


def test_construct_full_label_parity():
    # CONSTRUCT_FULL is intentionally duplicated in stats_providers (to stay
    # matplotlib-free) and figures.style; this guards against silent drift.
    from floodllm.analysis import stats_providers as SP
    from floodllm.figures import style as F
    assert SP.CONSTRUCT_FULL == F.CONSTRUCT_FULL
