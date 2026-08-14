"""Per-run provenance for elicitation runs — the implementation of
``analysis/RUN_METADATA_SPEC.md``.

The rule the spec sets is that a run must describe itself completely enough that a reader holding
the repo and the metadata can say what was done, what it cost, and whether it finished. Nothing
here reconstructs anything after the fact from file names: the runner writes it while the run
happens, and a value that cannot be obtained is written as ``null`` beside an
``_unavailable_reason``, never as a zero standing in for "unknown" (a zero silently becomes a wrong
total downstream).

Two objects:

``MeteredBackend``  wraps a backend and meters every call, attributing tokens and time to the
                    (run_id, prompt type) that issued it. Per-type attribution is what makes an
                    11-item construct block distinguishable from a 3-item one in the cost table,
                    and per-run attribution is what makes "runs 1-7 metered, 8-10 not" impossible
                    to repeat.

``RunMetadata``     collects the static description plus coverage, and writes one JSON per run
                    (incrementally, so a crash still leaves a usable record) and an index.csv.
"""

import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

from . import config

DESIGN_DOC = "analysis/DESIGN_PER_SOURCE_CFA.md"
SPEC_DOC = "analysis/RUN_METADATA_SPEC.md"


def _utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _unavailable(reason):
    """The spec's §7 shape for a value that could not be obtained."""
    return None, reason


# ─────────────────────────────────────────────────────────────
# Metering
# ─────────────────────────────────────────────────────────────
class MeteredBackend:
    """Delegating wrapper that attributes each call to (run_id, prompt type).

    The label is written by ``elicit.call_llm`` onto the backend it is handed; when the backend is
    a plain one the attribute is simply never read. The run id is set by ``RunMetadata.begin``.
    """

    def __init__(self, inner):
        self.inner = inner
        self.run_id = None
        self._current_label = None
        # Whether the inner backend reports tokens at all. Call COUNTS are always ours, so a
        # backend that does not meter (the offline mock) still yields a truthful coverage record
        # instead of a zero that reads as "no calls were made".
        self.meters_tokens = hasattr(inner, "usage_summary")
        # WHICH usage fields this backend actually reports. Only Ollama returns per-call durations;
        # the API backends report tokens and no timing at all. Absent must stay absent all the way
        # to the JSON: `int(s.get("eval_ns") or 0)` would turn "this backend has no clock" into a
        # run that took 0.0 s, and the spec's whole point is that a zero must never stand in for
        # unknown. Sampled once — a backend does not change its reporting shape mid-run.
        first = inner.usage_summary() if self.meters_tokens else {}
        self.fields = [k for k in ("input_tokens", "output_tokens", "eval_ns", "total_ns")
                       if k in first]
        self.by_run = {}            # run_id -> {"calls","input_tokens","output_tokens",
                                    #            "eval_ns","total_ns","by_type":{...}}
        self.prompt_sha256 = {}     # label -> sha256 of the FIRST prompt seen with that label
        self.counter_reset = False
        self._prev = self._raw_usage()

    # -- delegation ------------------------------------------------------
    def __getattr__(self, name):
        # Only reached for attributes this wrapper does not define itself. Guard `inner` explicitly:
        # if it is ever absent (a copy/unpickle that skips __init__), the naive body would look it
        # up through this same method and recurse until the stack dies.
        if name == "inner":
            raise AttributeError("MeteredBackend has no inner backend")
        return getattr(self.inner, name)

    def _raw_usage(self):
        if not self.meters_tokens:
            return None
        s = self.inner.usage_summary()
        return {k: int(s.get(k) or 0) for k in self.fields}

    def _run_bucket(self, run_id):
        b = self.by_run.setdefault(run_id, {"calls": 0, "wall_clock_s": 0.0, "by_type": {}})
        for k in self.fields:
            b.setdefault(k, 0)
        return b

    def add_wall_clock(self, run_id, seconds):
        """Elapsed time is charged to the run, not to any one prompt type."""
        self._run_bucket(run_id)["wall_clock_s"] += seconds

    def complete(self, prompt):
        label = self._current_label or "unlabelled"
        if label not in self.prompt_sha256:
            self.prompt_sha256[label] = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        out = self.inner.complete(prompt)
        run = self._run_bucket(self.run_id)
        typ = run["by_type"].setdefault(
            label, dict({"calls": 0}, **{k: 0 for k in self.fields}))
        run["calls"] += 1
        typ["calls"] += 1
        now = self._raw_usage()
        if now is None:
            return out
        if self._prev is not None:
            # A counter that goes backwards means the backend's usage was reset mid-run. That is
            # exactly the fact that forced hand-scaling of the earlier arm's compute table; record
            # it rather than letting a negative delta quietly cancel earlier tokens.
            if any(now[k] < self._prev[k] for k in now):
                self.counter_reset = True
                delta = now                      # treat the post-reset totals as the delta
            else:
                delta = {k: now[k] - self._prev[k] for k in now}
        else:
            delta = now
        self._prev = now
        for k in self.fields:
            run[k] += delta[k]
            typ[k] += delta[k]
        return out


# ─────────────────────────────────────────────────────────────
# Environment / identity probes
# ─────────────────────────────────────────────────────────────
def _git(*args):
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True,
                              timeout=15, cwd=os.path.dirname(os.path.dirname(
                                  os.path.abspath(__file__)))).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _ollama_get(host, path, payload=None):
    url = f"{host.rstrip('/')}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url, data=data, method="POST" if data else "GET",
        headers={"Content-Type": "application/json"} if data else {})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            return json.loads(r.read().decode("utf-8"))
    except (urllib.error.URLError, json.JSONDecodeError, OSError):
        return None


def _gpu():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=15)
        line = out.stdout.strip().splitlines()
        if line:
            return line[0].strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def _pkg_versions():
    """Versions of the libraries whose behaviour can move a reported number."""
    out = {}
    for name in ("numpy", "pandas", "semopy", "scipy", "statsmodels"):
        try:
            mod = __import__(name)
            out[name] = getattr(mod, "__version__", None)
        except ImportError:
            out[name] = None
    # R + lavaan carry the multi-group Δχ² test; a solver version change can move it.
    try:
        r = subprocess.run(
            ["Rscript", "-e",
             'cat(paste(R.version.string, as.character(packageVersion("lavaan")), sep="|"))'],
            capture_output=True, text=True, timeout=60)
        if r.returncode == 0 and "|" in r.stdout:
            rv, lv = r.stdout.strip().split("|", 1)
            out["R"], out["lavaan"] = rv.strip(), lv.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return out


# ─────────────────────────────────────────────────────────────
# Collector
# ─────────────────────────────────────────────────────────────
class RunMetadata:
    """Collects and writes the per-run provenance files for ONE elicitation invocation."""

    def __init__(self, arm, backend, model, *, out_dir, prompt_variant, item_set,
                 items_by_con, adaptation_routing, n_runs, seed, thinking, num_predict,
                 temperature, full_instrument, host=None, item_text=None):
        self.arm = arm
        self.backend = backend                  # the MeteredBackend
        self.model = model
        self.out_dir = out_dir
        self.prompt_variant = prompt_variant
        self.item_set = item_set
        self.items_by_con = items_by_con
        self.adaptation_routing = adaptation_routing
        self.n_runs = n_runs
        self.seed = seed
        self.thinking = thinking
        self.num_predict = num_predict
        self.temperature = temperature
        self.full_instrument = full_instrument
        self.host = host or getattr(getattr(backend, "inner", backend), "host", None)

        # Hash the exact text of the items this arm asked, so the record identifies the wording even
        # if config is later edited. Named separately from the hash so a reader sees the intent
        # without decoding a digest.
        item_text = item_text or config.ITEM_TEXT
        # Names the DOCUMENT, not a path that will rot: the same wording appears in the prior
        # study's SM and in this paper's submitted supplement, and an arm's provenance record
        # should not silently pin itself to whichever file happened to be read first.
        self.item_text_source = ("administered (Qualtrics label row)"
                                 if item_text != config.ITEM_TEXT
                                 else "published supplement (retyped; see config.ITEM_TEXT)")
        asked = "\n".join(f"{c}\t{item_text[c]}"
                          for cs in items_by_con.values() for c in cs)
        self.item_text_sha256 = hashlib.sha256(asked.encode("utf-8")).hexdigest()

        self.started_utc = _utc()
        self._t0 = time.time()
        self._elicit_t0 = None
        self.n_by_tenure = {}
        self.calls_planned = {}                 # run_id -> planned calls
        self.completed = {}                     # run_id -> n profiles completed
        self.parse_failures = []                # dicts: run/group/profile/stage
        self.retries = {}                       # run_id -> {"total":n,"max":n}
        self.missing_by_item = {}               # run_id -> {item: count of profile-runs w/o value}
        self.calls_by_prompt_type = {}          # run_id -> {label: prompts issued}
        self.ineligible = []                    # routing violations (spec §5 check 3)
        self.resumed = {}                       # run_id -> {"profiles":n, "calls":n} skipped

        self.commit = _git("rev-parse", "HEAD")
        self.dirty = bool(_git("status", "--porcelain"))
        self.model_digest, self.ollama_version, self.backend_version = None, None, None
        self._probe_model()
        # Probed ONCE. write() is called repeatedly during a long run so a crash still leaves a
        # usable record, and re-probing per write would re-run nvidia-smi and an Rscript version
        # query every time — minutes of subprocess time charged to a run it is meant to describe.
        self._environment = {
            "host": socket.gethostname(), "os": platform.platform(),
            "gpu": _gpu(), "python_version": sys.version.split()[0],
            "ollama_version": self.ollama_version,
            "package_versions": _pkg_versions(),
        }

    # -- static probes ---------------------------------------------------
    def _probe_model(self):
        inner = getattr(self.backend, "inner", self.backend)
        kind = type(inner).__name__
        if kind == "OllamaBackend" and self.host:
            ver = _ollama_get(self.host, "/api/version")
            self.ollama_version = (ver or {}).get("version")
            self.backend_version = self.ollama_version
            tags = _ollama_get(self.host, "/api/tags")
            for m in (tags or {}).get("models", []):
                if m.get("name") == self.model or m.get("model") == self.model:
                    self.model_digest = m.get("digest")
                    break
        else:
            self.backend_version = getattr(inner, "api_version", None)

    # -- collection ------------------------------------------------------
    def _calls_for(self, tenure):
        n_adapt = len(config.adaptation_items_for(tenure)) if self.full_instrument else 1
        return len(self.items_by_con) + n_adapt

    def set_routing(self, counts_by_tenure):
        """Called once, before the first call, with {tenure: n_profiles}."""
        self.n_by_tenure = dict(counts_by_tenure)
        per_run = sum(n * self._calls_for(tenure) for tenure, n in counts_by_tenure.items())
        for run in range(1, self.n_runs + 1):
            self.calls_planned[run] = per_run

    def skip_resumed(self, run_id, tenure):
        """A profile-run already present in the checkpoint, so THIS session issues none of its
        calls. Without this the integrity check would compare a resumed session's calls against
        the whole arm's plan and report a violation for every resume — the exact kind of false
        alarm that teaches a reader to ignore the check."""
        s = self.resumed.setdefault(run_id, {"profiles": 0, "calls": 0})
        s["profiles"] += 1
        s["calls"] += self._calls_for(tenure)

    def begin(self, run_id):
        """Called immediately before each elicit_one_run so calls are attributed to this run."""
        self.backend.run_id = run_id
        self._elicit_t0 = time.time()

    def record_response(self, resp):
        """Called immediately after each elicit_one_run."""
        run = resp.run_id
        if self._elicit_t0 is not None:
            self.backend.add_wall_clock(run, time.time() - self._elicit_t0)
            self._elicit_t0 = None
        self.completed[run] = self.completed.get(run, 0) + 1

        r = self.retries.setdefault(run, {"total": 0, "max": 0})
        r["total"] += int(resp.retry_count or 0)
        r["max"] = max(r["max"], int(resp.retry_count or 0))

        seen = self.calls_by_prompt_type.setdefault(run, {})
        missing = self.missing_by_item.setdefault(run, {})
        for construct, cols in self.items_by_con.items():
            got = resp.ratings.get(construct, {})
            seen[construct] = seen.get(construct, 0) + 1
            for col in cols:
                if col not in got:
                    missing[col] = missing.get(col, 0) + 1

        if resp.tenure:
            eligible = set(config.adaptation_items_for(resp.tenure))
            for item in eligible:
                seen[item] = seen.get(item, 0) + 1
                if item not in resp.action_ratings:
                    missing[item] = missing.get(item, 0) + 1
            # Spec §5 check 3: nothing may carry an item its tenure was never asked.
            for item in resp.action_ratings:
                if item not in eligible:
                    self.ineligible.append({
                        "run_id": run, "group": resp.group, "profile_id": resp.profile_id,
                        "tenure": resp.tenure, "item": item})

        if not resp.parse_success:
            # One "stage" is one PROMPT that ended with no usable value after exhausting retries.
            # The count matters beyond diagnostics: such a prompt consumed MAX_RETRIES calls rather
            # than retries+1, and the call-accounting identity below subtracts exactly this.
            stages = [c for c, cols in self.items_by_con.items()
                      if any(col not in resp.ratings.get(c, {}) for col in cols)]
            if resp.tenure:
                stages += [i for i in config.adaptation_items_for(resp.tenure)
                           if i not in resp.action_ratings]
            self.parse_failures.append({
                "run_id": run, "group": resp.group, "profile_id": resp.profile_id,
                "tenure": resp.tenure, "stages": stages})

    # -- output ----------------------------------------------------------
    def _record(self, run_id):
        cost = self.backend.by_run.get(run_id, {})
        by_type = cost.get("by_type", {})
        inner = getattr(self.backend, "inner", self.backend)
        metered = getattr(self.backend, "meters_tokens", False)
        usage = inner.usage_summary() if metered else {}

        resumed = self.resumed.get(run_id, {"profiles": 0, "calls": 0})
        planned = self.calls_planned.get(run_id)
        # What THIS session was on the hook for: the arm's plan minus whatever the checkpoint
        # already held. On a fresh run the two are equal.
        planned_now = None if planned is None else planned - resumed["calls"]
        failures = [f for f in self.parse_failures if f["run_id"] == run_id]
        n_exhausted = sum(len(f["stages"]) for f in failures)

        # Cost fields the backend does not report are written as null + a reason, per spec §7.
        cached, cached_why = usage.get("cache_read_tokens"), None
        if "cache_read_tokens" not in usage:
            cached, cached_why = _unavailable(
                "this backend does not report cached input tokens (Ollama meters "
                "prompt_eval_count only, with no cache split)")
        est_cost, cost_why = usage.get("est_cost_usd"), None
        if est_cost is None:
            est_cost, cost_why = _unavailable(
                "local model: no per-token price applies. Compute cost is the wall clock and "
                "the machine recorded under environment, not a dollar figure")
        # Model timing exists only where the backend clocks it (Ollama). For the API backends the
        # field is absent, and absent must reach the JSON as null + a reason: a 0.0 here would be
        # read as "the model took no time" and would silently deflate any compute total built
        # from these files.
        timed = "eval_ns" in getattr(self.backend, "fields", [])
        timing_why = None if timed else (
            f"{type(inner).__name__} does not report per-call model time; only wall_clock_s is "
            f"measurable for this backend. Do NOT read the nulls as zero")

        rec = {
            "_spec": SPEC_DOC,
            "identity": {
                "arm": self.arm, "run_id": run_id,
                "git_commit": self.commit, "git_dirty": self.dirty,
                "design_doc": DESIGN_DOC,
            },
            "model": {
                "model": self.model, "model_digest": self.model_digest,
                "backend": type(inner).__name__.replace("Backend", "").lower(),
                "backend_version": self.backend_version,
                "temperature": self.temperature, "num_predict": self.num_predict,
                "max_tokens": self.num_predict, "seed": self.seed,
                "thinking": self.thinking,
                # Read back off the BACKEND, not off a config constant: what matters to a reader
                # is what the request carried, and a constant can drift from the object that was
                # actually constructed. None still means "not sent, provider default applies" and
                # is still recorded as null rather than guessed -- the reason line says which case
                # this run is, so the two are never confused.
                "top_p": getattr(inner, "top_p", None),
                "top_k": getattr(inner, "top_k", None),
                "top_p_top_k_note":
                    ("sent explicitly in every request"
                     if getattr(inner, "top_p", None) is not None
                     or getattr(inner, "top_k", None) is not None else
                     "neither is set in the request; the provider default applies. Recorded as "
                     "null rather than a guessed default, which would misdescribe the run"),
            },
            "protocol": {
                "prompt_variant": self.prompt_variant,
                "item_set": self.item_set,
                # WHICH wording, not just which items. The published SM and the fielded instrument
                # disagree on seven items, so "37 items" alone does not identify what was asked.
                "item_text_source": self.item_text_source,
                "item_text_sha256": self.item_text_sha256,
                "n_items_per_construct": {c: len(v) for c, v in self.items_by_con.items()},
                "adaptation_items": (list(config.ADAPTATION_ITEMS)
                                     if self.full_instrument else list(config.ACTIONS)),
                "adaptation_routing": self.adaptation_routing,
                "prompt_sha256": dict(self.backend.prompt_sha256),
            },
            "coverage": {
                "n_profiles_planned": sum(self.n_by_tenure.values()) or None,
                "n_profiles_completed": self.completed.get(run_id, 0),
                "n_profiles_resumed": resumed["profiles"],
                "n_by_tenure": self.n_by_tenure,
                "calls_planned": planned,
                "calls_planned_this_session": planned_now,
                "calls_made": cost.get("calls", 0),
                "calls_by_prompt_type": self.calls_by_prompt_type.get(run_id, {}),
                "parse_failures": failures,
                "n_parse_failures": len(failures),
                "n_prompts_exhausted": n_exhausted,
                "retries": self.retries.get(run_id, {"total": 0, "max": 0}),
                # Transport-level, counted across the whole session rather than per run: a server
                # hiccup is not attributable to the household that happened to be in flight. Kept
                # separate from `retries` (unusable ANSWERS) because they mean different things --
                # a high count here says the server was flaky, not that the model was.
                "transient_call_failures": getattr(self.backend, "_transient_retries", 0),
                "missing_by_item": self.missing_by_item.get(run_id, {}),
                "ineligible_items": [v for v in self.ineligible if v["run_id"] == run_id],
            },
            "cost": {
                "input_tokens": cost.get("input_tokens") if metered else None,
                "output_tokens": cost.get("output_tokens") if metered else None,
                "cached_input_tokens": cached,
                "tokens_by_prompt_type": by_type,
                "eval_duration_s": round(cost.get("eval_ns", 0) / 1e9, 1) if timed else None,
                "model_total_s": round(cost.get("total_ns", 0) / 1e9, 1) if timed else None,
                "wall_clock_s": round(cost.get("wall_clock_s", 0.0), 1),
                "started_utc": self.started_utc, "ended_utc": _utc(),
                "est_cost_usd": est_cost,
                "pricing_basis": ("list price at run time, from floodllm.backends._PRICING"
                                  if est_cost is not None else None),
                "counter_reset": self.backend.counter_reset,
            },
            "environment": dict(self._environment),
        }
        if timing_why:
            rec["cost"]["model_time_unavailable_reason"] = timing_why
        if not metered:
            rec["cost"]["tokens_unavailable_reason"] = (
                f"{type(inner).__name__} does not meter tokens or model time; call COUNTS above "
                f"are the runner's own and are exact. Never read the missing values as zero")
        if cached_why:
            rec["cost"]["cached_input_tokens_unavailable_reason"] = cached_why
        if cost_why:
            rec["cost"]["est_cost_usd_unavailable_reason"] = cost_why
        if rec["environment"]["gpu"] is None:
            rec["environment"]["gpu_unavailable_reason"] = "nvidia-smi not present or not on PATH"
        return rec

    def check(self, rec, complete=True):
        """The spec §5 integrity checks, for one run's record. Returns a list of violations.

        `complete=False` for a snapshot written while the run is still going. A partial run has
        legitimately made fewer calls than the plan and legitimately shows fewer prompts per type,
        so asserting the finished-run totals against it would mark every periodic write as failed —
        which is precisely how a check teaches its reader to ignore it. The checks that ARE
        meaningful mid-run (nothing ineligible, nothing unparsed, the tree was clean) still run.
        """
        c, bad = rec["coverage"], []
        planned, made = c["calls_planned_this_session"], c["calls_made"]
        retried, exhausted = c["retries"]["total"], c["n_prompts_exhausted"]
        # Exact accounting. Every planned prompt costs one call, each retry adds one, and a prompt
        # that exhausted its retries cost MAX_RETRIES rather than retries+1 — hence the subtraction.
        # Stating it as an identity (not an inequality) means any drift shows up as a number.
        if complete and planned is not None and made != planned + retried - exhausted:
            bad.append(f"calls_made={made} != calls_planned_this_session={planned} + "
                       f"retries={retried} - exhausted_prompts={exhausted}")
        if complete and self.full_instrument and c["n_profiles_resumed"] == 0:
            # Skipped on a resumed session: this session issued prompts for only part of the
            # sample, so the per-type totals legitimately fall short of the routing. The full
            # arm's routing is verified by tests/test_adaptation_routing.py on the built frame.
            expect = {}
            for tenure, n in self.n_by_tenure.items():
                for item in config.adaptation_items_for(tenure):
                    expect[item] = expect.get(item, 0) + n
            for construct in self.items_by_con:
                expect[construct] = sum(self.n_by_tenure.values())
            for k, v in sorted(expect.items()):
                got = c["calls_by_prompt_type"].get(k, 0)
                if got != v:
                    bad.append(f"calls_by_prompt_type[{k}]={got}, routing expects {v}")
        if c["ineligible_items"]:
            bad.append(f"{len(c['ineligible_items'])} adaptation answers from ineligible households")
        if c["n_parse_failures"]:
            bad.append(f"{c['n_parse_failures']} parse failure(s) (each listed in the record)")
        if rec["identity"]["git_dirty"]:
            bad.append("git_dirty=true: the recorded commit does not describe the code that ran")
        return bad

    def write(self, verbose=True, complete=None):
        """Write one JSON per run plus index.csv. Safe to call repeatedly (crash-tolerant).

        `complete` says whether the run is finished; it defaults to `verbose`, since the periodic
        mid-run flush passes verbose=False and the final call does not. A record written mid-run
        says so in its own integrity block, so a crash-truncated file reads as "got this far",
        never as "the accounting is broken"."""
        complete = verbose if complete is None else complete
        d = os.path.join(self.out_dir, "run_meta")
        os.makedirs(d, exist_ok=True)
        stamp = self.started_utc.replace(":", "").replace("-", "")
        rows, written = [], []
        for run_id in sorted(set(self.completed) | set(self.calls_planned)):
            rec = self._record(run_id)
            violations = self.check(rec, complete=complete)
            rec["integrity"] = {"passed": not violations, "violations": violations,
                                "run_complete": complete}
            if not complete:
                rec["integrity"]["note"] = (
                    "snapshot written while the run was still in progress: the coverage and cost "
                    "figures are partial by construction, and the completeness checks (call "
                    "accounting, per-type routing totals) are deliberately not applied. If this "
                    "is the last file for the run, the run did not finish")
            path = os.path.join(d, f"{self.arm}_run{run_id:02d}_{stamp}.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(rec, f, indent=2, ensure_ascii=False)
            written.append(path)
            rows.append({
                "arm": self.arm, "run_id": run_id,
                "git_commit": rec["identity"]["git_commit"],
                "model": self.model, "thinking": self.thinking,
                "item_set": self.item_set,
                "n_profiles_completed": rec["coverage"]["n_profiles_completed"],
                "calls_made": rec["coverage"]["calls_made"],
                "input_tokens": rec["cost"]["input_tokens"],
                "output_tokens": rec["cost"]["output_tokens"],
                "eval_duration_s": rec["cost"]["eval_duration_s"],
                "model_total_s": rec["cost"]["model_total_s"],
                "wall_clock_s": rec["cost"]["wall_clock_s"],
                "started_utc": rec["cost"]["started_utc"],
                "ended_utc": rec["cost"]["ended_utc"],
                "run_complete": complete,
                "integrity_passed": rec["integrity"]["passed"],
            })
        idx = os.path.join(d, "index.csv")
        if rows:
            import csv
            with open(idx, "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
        if verbose:
            failed = [r for r in rows if not r["integrity_passed"]]
            print(f"[run-meta] {len(written)} run record(s) -> {d}")
            if failed:
                print(f"  [warn] {len(failed)} run(s) FAILED an integrity check "
                      f"(runs {[r['run_id'] for r in failed]}); see the JSON 'integrity' block")
        return written, idx
