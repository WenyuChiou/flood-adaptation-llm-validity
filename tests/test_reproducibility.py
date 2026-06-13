"""Reproducibility gate (Phase 0 of the floodllm refactor).

Pins, against the FROZEN fiwg12bD3 elicitation data:
  1. the SHA256 of the three frozen inputs (data integrity),
  2. the §4.1 reliability numbers (alpha / CR / AVE, human + AI score-only),
  3. the §4.3 structural betas (full 9-path, human + AI).

The numbers are recomputed here via the project functions and asserted equal to
tests/repro_expected.json. This MUST stay green through every refactor phase: as
code moves into the floodllm package, update only the imports below — if any number
changes, the refactor broke a published result. Pinned 2026-06-12.

Skips cleanly when the frozen data is absent (e.g. a fresh clone — the checkpoints
and survey CSV are gitignored), so the suite still passes without the data.
"""
import os
import sys
import json
import hashlib
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)

FROZEN = os.path.join(ROOT, "data", "elicited", "fiwg12bD3", "FROZEN.sha256")
EXP_PATH = os.path.join(ROOT, "tests", "repro_expected.json")

# parse FROZEN.sha256 -> [(hash, relpath), ...]
_frozen = []
if os.path.exists(FROZEN):
    for ln in open(FROZEN, encoding="utf-8"):
        ln = ln.strip()
        if ln:
            h, p = ln.split(None, 1)
            _frozen.append((h, p.strip()))

_data_present = bool(_frozen) and all(os.path.exists(os.path.join(ROOT, p)) for _, p in _frozen)
pytestmark = pytest.mark.skipif(
    not _data_present, reason="frozen fiwg12bD3 data absent (gitignored); reproducibility gate skipped")

EXP = json.load(open(EXP_PATH, encoding="utf-8")) if os.path.exists(EXP_PATH) else {}

ATOL_RELIABILITY = 2e-3   # alpha/CR/AVE are deterministic formulas
ATOL_BETA = 5e-3          # semopy ML estimates; tight enough to catch any real change


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_frozen_inputs_unchanged():
    for h, p in _frozen:
        assert _sha(os.path.join(ROOT, p)) == h, f"FROZEN input changed: {p}"


def test_reliability_numbers_reproduce():
    import reliability_table as RT
    from sem_analysis import build_survey_dataset
    hm, _ = RT.metrics(build_survey_dataset(grouping="mgnmg"))
    am, _ = RT.metrics(RT.ai_df_run1(RT.AI_CP))
    for c in RT.CONS:
        exp = EXP["reliability_alpha_cr_ave"][c]
        for i, name in enumerate(("alpha", "CR", "AVE")):
            assert abs(hm[c][i] - exp["human"][i]) < ATOL_RELIABILITY, f"human {c} {name} drifted"
            assert abs(am[c][i] - exp["ai"][i]) < ATOL_RELIABILITY, f"AI {c} {name} drifted"


def test_structure_betas_reproduce():
    import fig_structure_full as FS
    from sem_analysis import build_survey_dataset, load_llm_dataset
    hb, _ = FS.fit_betas(build_survey_dataset(grouping="mgnmg"))
    ab, _ = FS.fit_betas(load_llm_dataset(FS.AI_CSV))
    for iv, dv in FS.PATHS:
        exp = EXP["structure_beta"][f"{iv}->{dv}"]
        assert abs(hb[(iv, dv)] - exp["human"]) < ATOL_BETA, f"human {iv}->{dv} beta drifted"
        assert abs(ab[(iv, dv)] - exp["ai"]) < ATOL_BETA, f"AI {iv}->{dv} beta drifted"


def test_structure_ci_columns_contract():
    """Bootstrap-CI contract (added 2026-06-12): n_boot=0 stays CI-free (the fast figure
    path); n_boot>0 adds human_lo/hi + ai_lo/hi forming a valid interval that brackets the
    point estimate. Guards the T4.3 table + sem_results pooled-CSV schema."""
    from floodllm.analysis.stats_providers import compute_structure
    base = compute_structure("nothink", "figure3", n_boot=0)
    assert "ai_lo" not in base.columns and "human_lo" not in base.columns  # fast path: no CI
    ci = compute_structure("nothink", "figure3", n_boot=40)
    for col in ("human_lo", "human_hi", "ai_lo", "ai_hi"):
        assert col in ci.columns, f"missing CI column {col}"
    for r in ci.itertuples(index=False):
        assert r.human_lo <= r.human_hi and r.ai_lo <= r.ai_hi, f"invalid CI for {r.path}"
        # percentile CI brackets the full-sample point (0.06 slack for bootstrap MC noise/skew)
        assert r.human_lo - 0.06 <= r.human_beta <= r.human_hi + 0.06, f"human point outside CI: {r.path}"
        assert r.ai_lo - 0.06 <= r.ai_beta <= r.ai_hi + 0.06, f"AI point outside CI: {r.path}"


def test_nonidentified_betas_guarded():
    """Guard (added 2026-06-12): |standardized beta| > NONID_BETA_MAX = SEM non-identified ->
    returned NaN, never a degenerate value. The think (reasoning) arm's single-run SEM blows up
    on the antecedent->appraisal block (construct collinearity); those paths must be
    non-estimable, while the ->FI outcome paths stay estimable."""
    import math
    from floodllm.analysis.stats_providers import NONID_BETA_MAX, compute_structure
    s = compute_structure("think", "figure3", n_boot=0)
    for r in s.itertuples(index=False):  # nothing exceeds the non-identification ceiling
        assert math.isnan(r.ai_beta) or abs(r.ai_beta) <= NONID_BETA_MAX, f"{r.path} AI beta past guard"
        assert math.isnan(r.human_beta) or abs(r.human_beta) <= NONID_BETA_MAX
    ante = [r.ai_beta for r in s.itertuples(index=False) if r.dv in ("TP", "CP", "SP")]
    fi = [r.ai_beta for r in s.itertuples(index=False) if r.dv not in ("TP", "CP", "SP")]
    assert all(math.isnan(b) for b in ante), "think antecedent->appraisal paths must be non-estimable"
    assert all(not math.isnan(b) for b in fi), "think ->FI outcome paths must remain estimable"
    # the per-group fits (fit_equity_betas) carry the same guard
    from floodllm.analysis.stats_providers import compute_equity
    st = compute_equity("think", "figure3")
    st = st[st["section"] == "structure"]
    for r in st.itertuples(index=False):
        assert math.isnan(r.ai_beta) or abs(r.ai_beta) <= NONID_BETA_MAX, f"equity {r.path_label}/{r.group} past guard"
