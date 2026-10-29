"""Routing invariants for the adaptation battery -- internal quality control, not a paper exhibit.

The survey branched the adaptation questions on tenure, and the branch is what makes an LLM-vs-human
comparison of those items meaningful at all: asking a renter about elevating a house their human
counterpart was never asked about produces a number with nothing to compare it to.

These tests pin the human side (so the reference cannot drift silently) and, once the re-elicitation
lands, will pin the generated side to the SAME routing. The generated-side tests are written to skip
until that arm exists, so this file is useful now and becomes the acceptance gate later.

Reference (analysis cohort after the common exclusion, verified 2026-08-31):
    homeowner  Q5 in {2,3}  n=556   FI + HE + BP
    renter     Q5 == 1      n=354   FI + RL
    resident   Q5 == 4      n=26    FI only
The three-way split matters: written as "if homeowner ... else ...", the 26 resident households fall
into the renter branch and get asked the tenant relocation item.

    PYTHONPATH=. python -m pytest tests/test_adaptation_routing.py -q
"""
import numpy as np
import pandas as pd
import pytest

from pathlib import Path
from floodllm import config
from floodllm.personas import load_survey
from floodllm.datasets import _drop_excluded, load_llm_dataset

# data column -> (abbrev, eligible tenure)
ITEMS = {"Q27": ("FI", "all"), "Q29": ("HE", "homeowner"),
         "Q31": ("BP", "homeowner"), "Q33": ("RL", "renter")}
EXPECTED_N = {"FI": 936, "HE": 556, "BP": 556, "RL": 354}
EXPECTED_TENURE = {"homeowner": 556, "renter": 354, "resident": 26}


@pytest.fixture(scope="module")
def survey():
    if not Path(config.SURVEY_CSV).exists():
        pytest.skip("private survey absent")
    return _drop_excluded(load_survey())


@pytest.fixture(scope="module")
def tenure(survey):
    q5 = pd.to_numeric(survey["Q5"], errors="coerce")
    return pd.Series(
        np.where(q5.isin([2, 3]), "homeowner",
                 np.where(q5 == 1, "renter",
                          np.where(q5 == 4, "resident", "unknown"))),
        index=survey.index)


def _answered(survey, col):
    return pd.to_numeric(survey[col], errors="coerce").notna()


def test_tenure_split_is_three_way_and_exhaustive(tenure):
    counts = tenure.value_counts().to_dict()
    assert "unknown" not in counts, f"tenure outside {{1,2,3,4}}: {counts.get('unknown')} rows"
    assert counts == EXPECTED_TENURE, f"tenure split moved: {counts}"


@pytest.mark.parametrize("col", list(ITEMS))
def test_item_answered_exactly_by_its_eligible_group(survey, tenure, col):
    """Both directions: nobody outside the branch answered, nobody inside it was skipped."""
    name, elig = ITEMS[col]
    ans = _answered(survey, col)
    eligible = pd.Series(True, index=survey.index) if elig == "all" else (tenure == elig)
    assert int((ans & ~eligible).sum()) == 0, f"{name}: answered by households outside '{elig}'"
    assert int((eligible & ~ans).sum()) == 0, f"{name}: eligible households with no answer"
    assert int(ans.sum()) == EXPECTED_N[name], f"{name}: n moved to {int(ans.sum())}"


def test_property_and_tenant_branches_are_disjoint(survey):
    """No household may answer both the homeowner and the renter adaptation item."""
    he, rl = _answered(survey, "Q29"), _answered(survey, "Q33")
    assert int((he & rl).sum()) == 0


def test_homeowner_items_share_one_group(survey):
    """HE and BP go to the same households; a divergence means the branch was applied twice."""
    assert _answered(survey, "Q29").equals(_answered(survey, "Q31"))


def test_all_items_are_five_point(survey):
    for col, (name, _) in ITEMS.items():
        v = pd.to_numeric(survey[col], errors="coerce").dropna()
        assert set(v.unique()) <= {1, 2, 3, 4, 5}, f"{name}: values outside 1-5"


# --------------------------------------------------------------------------------------------
# Generated side. Skips until the full-instrument arm exists; then it enforces the SAME routing,
# which is the property that makes the two sides comparable.
# --------------------------------------------------------------------------------------------
GEN_ARM = "gemma_survey"


def _gen_frame():
    try:
        from floodllm.paths import ARMS, ROOT
    except ImportError:                                    # pragma: no cover
        return None
    cfg = ARMS.get(GEN_ARM)
    if not cfg:
        return None
    path = ROOT / cfg["singlerun_csv"]
    return load_llm_dataset(path) if path.exists() else None


@pytest.mark.parametrize("abbrev", ["FI", "HE", "BP", "RL"])
def test_generated_side_follows_the_same_routing(abbrev):
    df = _gen_frame()
    if df is None:
        pytest.skip(f"arm {GEN_ARM!r} not elicited yet")
    # Once the arm exists this gate must FAIL, not skip, on a missing column. Skipping here would
    # let a column rename retire the acceptance check silently -- the frame would be reported green
    # while nothing about the routing had actually been verified.
    col = f"action_{abbrev.lower()}"
    assert col in df.columns, (
        f"{col!r} missing from the {GEN_ARM} frame (has {sorted(df.columns)[:12]}...). If the "
        "implementation renamed the adaptation columns, update this test -- do not let it skip.")
    assert "tenure" in df.columns, "generated frame must carry tenure to check routing"
    ans = pd.to_numeric(df[col], errors="coerce").notna()
    elig = (pd.Series(True, index=df.index) if abbrev == "FI"
            else df["tenure"].eq("homeowner") if abbrev in ("HE", "BP")
            else df["tenure"].eq("renter"))
    assert int((ans & ~elig).sum()) == 0, f"{abbrev}: generated for ineligible households"
    assert int((elig & ~ans).sum()) == 0, f"{abbrev}: eligible households missing a generated answer"
    assert int(ans.sum()) == EXPECTED_N[abbrev], (
        f"{abbrev}: generated n={int(ans.sum())}, human n={EXPECTED_N[abbrev]} -- the two sides "
        "must rest on the same households or the comparison is not like for like")
