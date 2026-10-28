"""Elicitation ORDER, and the guarantee that changing it mid-arm costs nothing.

Profile-major (the default, and what every committed arm used) finishes all runs for one household
before moving on. Its first COMPLETE run therefore arrives only when the last household finishes --
so a 60-hour job yields nothing analysable until the very end, and an interrupted one yields ten
partial runs, i.e. no complete run at all. run_major=True completes run 1 across all households
first.

The order must change WITHOUT changing which calls are made, and switching it on a checkpoint that
already holds work must re-elicit nothing.
"""
import json

import pytest

from floodllm.backends import MockBackend
from floodllm.elicit import run_experiment
from floodllm.personas import load_survey


class Counting(MockBackend):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.calls = 0

    def complete(self, prompt):
        self.calls += 1
        return super().complete(prompt)


@pytest.fixture
def survey(synthetic_survey):
    return synthetic_survey


def _keys(responses):
    return [(r.group, r.profile_id, r.run_id) for r in responses]


def _run(survey, capsys, **kw):
    out = run_experiment(survey, Counting("m"), 3, 3, 42, checkpoint_path=None,
                         prompt_variant="itemwise_nothink", **kw)
    capsys.readouterr()
    return out


def test_both_orders_issue_exactly_the_same_work(survey, capsys):
    """Order only. A different set of calls would mean a different experiment."""
    pm = _keys(_run(survey, capsys, run_major=False))
    rm = _keys(_run(survey, capsys, run_major=True))
    assert sorted(pm) == sorted(rm)
    assert len(pm) == len(set(pm)), "no household-run may be elicited twice"


def test_profile_major_is_still_the_default(survey, capsys):
    """The committed arms' order. Every run for one household, then the next household."""
    keys = _keys(_run(survey, capsys))
    first_group, first_pid, _ = keys[0]
    assert [r for g, p, r in keys[:3] if (g, p) == (first_group, first_pid)] == [1, 2, 3]


def test_run_major_completes_each_run_before_starting_the_next(survey, capsys):
    runs = [r for _, _, r in _keys(_run(survey, capsys, run_major=True))]
    assert runs == sorted(runs), "run ids must not interleave under run-major"
    assert runs.index(2) == runs.count(1), "run 2 started before run 1 was finished"


def test_switching_order_on_an_existing_checkpoint_re_elicits_nothing(survey, tmp_path, capsys):
    """The claim the decision to switch rests on: resume is keyed on (group, profile_id, run), so
    the order it was produced in is irrelevant and no completed work is repeated or lost."""
    cp = str(tmp_path / "cp.jsonl")
    first = Counting("m")
    run_experiment(survey, first, 2, 4, 42, checkpoint_path=cp,
                   prompt_variant="itemwise_nothink")
    capsys.readouterr()
    n_before = sum(1 for line in open(cp, encoding="utf-8") if line.strip())
    assert first.calls > 0

    second = Counting("m")
    run_experiment(survey, second, 2, 4, 42, checkpoint_path=cp,
                   prompt_variant="itemwise_nothink", run_major=True)
    capsys.readouterr()
    n_after = sum(1 for line in open(cp, encoding="utf-8") if line.strip())

    assert second.calls == 0, "resuming under a different order re-elicited completed work"
    assert n_after == n_before, "the checkpoint grew on a no-op resume"


def test_a_partial_checkpoint_is_filled_in_without_duplicates(survey, tmp_path, capsys):
    """Half the records deleted, then resumed under the other order: the gaps -- and only the
    gaps -- are re-elicited, and no key ends up written twice."""
    cp = str(tmp_path / "cp.jsonl")
    run_experiment(survey, Counting("m"), 2, 4, 42, checkpoint_path=cp,
                   prompt_variant="itemwise_nothink")
    capsys.readouterr()
    lines = [line for line in open(cp, encoding="utf-8") if line.strip()]
    complete = {(json.loads(x)["group"], json.loads(x)["profile_id"], json.loads(x)["run_id"])
                for x in lines}
    with open(cp, "w", encoding="utf-8", newline="") as fh:
        fh.writelines(lines[: len(lines) // 2])

    filler = Counting("m")
    run_experiment(survey, filler, 2, 4, 42, checkpoint_path=cp,
                   prompt_variant="itemwise_nothink", run_major=True)
    capsys.readouterr()
    after = [json.loads(x) for x in open(cp, encoding="utf-8") if x.strip()]
    keys = [(r["group"], r["profile_id"], r["run_id"]) for r in after]

    assert filler.calls > 0, "the deleted half should have been re-elicited"
    assert set(keys) == complete, "resume did not restore exactly the original work"
    assert len(keys) == len(set(keys)), "resume duplicated a household-run"


def test_the_exact_production_restart_path(survey, tmp_path, capsys):
    """full-instrument + partial checkpoint + switch to run-major + live RunMetadata.

    This is the combination actually being restarted on the live arm, and it was the one path with
    no coverage: the other resume tests use the legacy action-prompt arm and pass meta=None. Getting
    it wrong costs a multi-hour restart of a multi-day job, so it is pinned here."""
    from floodllm import config
    from floodllm.runmeta import MeteredBackend, RunMetadata

    cp = str(tmp_path / "cp.jsonl")
    variant = "itemwise_nothink_fullscale"
    kw = dict(prompt_variant=variant, full_instrument=True)

    # Elicit under the OLD order, then lose half the checkpoint (a killed process).
    run_experiment(survey, Counting("m"), 3, 3, 42, checkpoint_path=cp, **kw)
    capsys.readouterr()
    lines = [x for x in open(cp, encoding="utf-8") if x.strip()]
    complete = {(json.loads(x)["group"], json.loads(x)["profile_id"], json.loads(x)["run_id"])
                for x in lines}
    with open(cp, "w", encoding="utf-8", newline="") as fh:
        fh.writelines(lines[: len(lines) // 2])
    n_kept = len(lines) // 2

    # Resume under the NEW order, with metadata collecting.
    backend = MeteredBackend(Counting("m"))
    meta = RunMetadata(
        arm="t", backend=backend, model="m", out_dir=str(tmp_path),
        prompt_variant=variant, item_set="CONSTRUCT_ITEMS_FULL",
        items_by_con=config.CONSTRUCT_ITEMS_FULL, adaptation_routing="tenure", n_runs=3,
        seed=42, thinking="disabled", num_predict=256, temperature=0.7, full_instrument=True,
        item_text=config.administered_item_text())
    run_experiment(survey, backend, 3, 3, 42, checkpoint_path=cp, meta=meta,
                   run_major=True, **kw)
    capsys.readouterr()

    after = [json.loads(x) for x in open(cp, encoding="utf-8") if x.strip()]
    keys = [(r["group"], r["profile_id"], r["run_id"]) for r in after]
    assert set(keys) == complete, "the resumed arm does not hold exactly the original work"
    assert len(keys) == len(set(keys)), "resume duplicated a household-run"
    assert all(sum(len(v) for v in r["ratings"].values()) == 37 for r in after)

    # The metadata must account for the skipped half rather than reporting it as missing work.
    resumed = sum(s["profiles"] for s in meta.resumed.values())
    assert resumed == n_kept, f"skip accounting saw {resumed}, checkpoint held {n_kept}"

    # And a record written now must not claim a violation caused merely by having resumed.
    rec = meta._record(1)
    bogus = [v for v in meta.check(rec) if "git_dirty" not in v]
    assert not bogus, f"resume produced spurious integrity violations: {bogus}"


def test_run_major_carries_the_full_instrument_routing(survey, capsys):
    """Order must not disturb tenure routing or the 37-item set."""
    responses = run_experiment(survey, MockBackend("m"), 4, 2, 42, checkpoint_path=None,
                               prompt_variant="itemwise_nothink_fullscale",
                               full_instrument=True, run_major=True)
    capsys.readouterr()
    assert all(sum(len(v) for v in r.ratings.values()) == 37 for r in responses)
    eligible = {("homeowner", ("BP", "FI", "HE")), ("renter", ("FI", "RL")), ("resident", ("FI",))}
    assert {(r.tenure, tuple(sorted(r.action_ratings))) for r in responses} <= eligible
