"""Transport-level retry in elicit.call_llm.

Written after 2026-08-12, when a single Ollama HTTP 500 -- 96 households into a ten-run job --
propagated out of run_experiment and killed a ~70 hour unattended elicitation. The server was
healthy again seconds later. These tests pin the behaviour that makes that survivable, and the
accounting that keeps a flaky server distinguishable from a stubborn model.
"""

import urllib.error

import pytest

import floodllm.elicit as E
from floodllm.backends import LLMCallError


@pytest.fixture
def fast_backoff(monkeypatch):
    """Same retry COUNT, no real waiting. Patching the count instead would test a different loop."""
    monkeypatch.setattr(E, "LLM_BACKOFF_S", (0.0,) * 9)


@pytest.fixture
def quiet_env_probes(monkeypatch):
    """Stub RunMetadata's environment probes.

    Its constructor shells out to git, nvidia-smi and Rscript to record provenance. That is right in
    production and wrong in a test: it is slow, it needs those tools present, and spawning
    subprocesses under pytest's fd capture breaks capture for every test that follows (observed:
    21 downstream errors, all 'I/O operation on closed file'). None of it is under test here."""
    from floodllm import runmeta

    monkeypatch.setattr(runmeta, "_gpu", lambda: None)
    monkeypatch.setattr(runmeta, "_pkg_versions", dict)
    monkeypatch.setattr(runmeta, "_git", lambda *a: "")


class Flaky:
    """Fails `n_fail` times, then answers. `cause` mimics what the backends chain onto the error."""

    def __init__(self, n_fail, cause=None, reply="ITEM 1 | score: 4"):
        self.n_fail, self.cause, self.reply = n_fail, cause, reply
        self.calls = 0

    def complete(self, prompt):
        self.calls += 1
        if self.calls <= self.n_fail:
            err = LLMCallError("Ollama request failed: HTTP Error 500: Internal Server Error")
            raise err from self.cause
        return self.reply


def _http(code):
    return urllib.error.HTTPError("http://x", code, "msg", {}, None)


def test_transient_blip_is_survived(fast_backoff):
    """The incident itself: one 500, then healthy. Must return the answer, not raise."""
    b = Flaky(1, cause=_http(500))
    assert E.call_llm(b, "p", label="TP") == "ITEM 1 | score: 4"
    assert b.calls == 2


def test_survives_a_server_restart(fast_backoff):
    """Several consecutive failures inside the budget still recover."""
    b = Flaky(6, cause=_http(500))
    assert E.call_llm(b, "p") == "ITEM 1 | score: 4"
    assert b.calls == 7


def test_a_backend_that_never_recovers_fails_loudly(fast_backoff):
    """It must RAISE, never return None -- a None would reach the parser and read as a parse
    failure, converting a dead backend into silently missing data."""
    b = Flaky(10**6, cause=_http(500))
    with pytest.raises(LLMCallError) as excinfo:
        E.call_llm(b, "p")
    assert b.calls == E.LLM_CALL_ATTEMPTS
    assert "resume" in str(excinfo.value), "the error must tell the operator the run is resumable"


def test_call_llm_never_returns_none(fast_backoff):
    """Guards the structural claim behind the test above, independent of the raise message."""
    b = Flaky(10**6, cause=_http(500))
    try:
        result = E.call_llm(b, "p")
    except LLMCallError:
        result = "raised"
    assert result == "raised"


@pytest.mark.parametrize("code", [400, 401, 403, 404, 422])
def test_permanent_failures_are_not_retried(fast_backoff, code):
    """A rejected key or a malformed request will say no just as firmly in five minutes. Retrying
    only buries the real message under retry lines."""
    b = Flaky(10**6, cause=_http(code))
    with pytest.raises(LLMCallError):
        E.call_llm(b, "p")
    assert b.calls == 1, f"HTTP {code} must not be retried"


@pytest.mark.parametrize("code", [408, 429, 500, 502, 503])
def test_transient_and_throttling_failures_are_retried(fast_backoff, code):
    """408/429 are the server explicitly saying 'try again'; 5xx is the server failing."""
    b = Flaky(1, cause=_http(code))
    assert E.call_llm(b, "p") == "ITEM 1 | score: 4"
    assert b.calls == 2, f"HTTP {code} should have been retried"


def test_no_status_code_is_treated_as_transient(fast_backoff):
    """A dropped socket never reaches a server and carries no code; that is the case this exists
    for, so the absence of a code must not be read as 'permanent'."""
    b = Flaky(1, cause=OSError("connection reset"))
    assert E.call_llm(b, "p") == "ITEM 1 | score: 4"
    assert b.calls == 2


def test_probe_fails_fast():
    """--probe passes attempts=1: a sanity check that waits five minutes is not a sanity check.
    No fast_backoff fixture here on purpose -- if this ever slept, the real table would be used
    and the suite would visibly hang."""
    b = Flaky(10**6, cause=_http(500))
    with pytest.raises(LLMCallError):
        E.call_llm(b, "p", attempts=1)
    assert b.calls == 1


def test_backoff_table_covers_every_wait():
    """len(table) must cover attempts-1 sleeps; an index past the end would raise IndexError at
    exactly the moment the backend is already misbehaving."""
    assert len(E.LLM_BACKOFF_S) >= E.LLM_CALL_ATTEMPTS - 1
    for attempt in range(1, E.LLM_CALL_ATTEMPTS):
        E.LLM_BACKOFF_S[min(attempt - 1, len(E.LLM_BACKOFF_S) - 1)]   # must not raise


def test_transient_count_reaches_the_metadata_through_the_metered_wrapper(
        fast_backoff, quiet_env_probes):
    """The subtle one. call_llm SETS the counter on whatever object it was handed; RunMetadata READS
    it off the object it holds. Those are the same MeteredBackend only because of how the driver
    wires them, and MeteredBackend defines __getattr__ delegating to the inner backend. If a
    refactor ever made the setattr land on the inner object, this field would report 0 forever while
    everything else still passed."""
    from floodllm import config
    from floodllm.runmeta import MeteredBackend, RunMetadata

    inner = Flaky(3, cause=_http(500))
    backend = MeteredBackend(inner)
    meta = RunMetadata(
        arm="t", backend=backend, model="m", out_dir=".", prompt_variant="itemwise_nothink",
        item_set="CONSTRUCT_ITEMS", items_by_con=config.CONSTRUCT_ITEMS,
        adaptation_routing="none", n_runs=1, seed=1, thinking="disabled", num_predict=160,
        temperature=0.7, full_instrument=False)
    backend.run_id = 1

    E.call_llm(backend, "p", label="SC")
    assert backend._transient_retries == 3
    assert "_transient_retries" in vars(backend), "must be set on the wrapper, not the inner backend"
    assert meta._record(1)["coverage"]["transient_call_failures"] == 3


def test_failed_calls_do_not_count_toward_the_call_accounting(fast_backoff):
    """A call that never completed is not a call the model answered. If failures counted, the
    integrity identity (calls_made == planned + retries - exhausted) would drift on any flaky day
    and start reporting violations that were really just a bad network."""
    from floodllm.runmeta import MeteredBackend

    backend = MeteredBackend(Flaky(4, cause=_http(500)))
    backend.run_id = 1
    E.call_llm(backend, "p", label="SC")
    assert backend.by_run[1]["calls"] == 1, "only the successful completion should be metered"
