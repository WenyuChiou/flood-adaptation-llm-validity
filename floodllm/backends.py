# =============================================================
# llm_backends.py
# Pluggable LLM clients for the elicitation pipeline.
#   - OllamaBackend    : calls a local Ollama server (Gemma, Llama, ...).
#   - AnthropicBackend : calls the Claude API (Anthropic SDK).
#   - OpenAIBackend    : calls the GPT API (OpenAI SDK).
#   - MockBackend      : deterministic offline stub so the full
#                        pipeline can be tested without a model.
# All expose the same .complete(prompt) -> str interface used by
# run_elicitation.call_llm().
# =============================================================

import os
import json
import re
import hashlib
import urllib.request
import urllib.error

from . import config


class LLMCallError(RuntimeError):
    """Raised when the backend fails to return a usable response."""


# ─────────────────────────────────────────────────────────────
# Ollama (Gemma 3, local)
# ─────────────────────────────────────────────────────────────
class OllamaBackend:
    """
    Thin wrapper over the Ollama REST API (/api/chat).

    `format="json"` asks Ollama to constrain output to valid JSON, which
    dramatically improves parse-success for the structured prompts. We
    still keep the regex fallback in the parser for robustness.
    """

    def __init__(self, model, host=config.OLLAMA_HOST,
                 temperature=config.TEMPERATURE,
                 num_predict=config.NUM_PREDICT, timeout=600, thinking="auto",
                 force_json=False, top_p=None, top_k=None):
        self.model = model
        self.host = host.rstrip("/")
        self.temperature = temperature
        self.num_predict = num_predict
        # None = do not send; the model's Modelfile default applies and is recorded as null rather
        # than guessed. Send them to make the truncation regime a fact of the request instead of a
        # property of whichever model file happens to be installed.
        self.top_p = top_p
        self.top_k = top_k
        self.timeout = timeout
        self.thinking = thinking          # "auto" | "disabled" | "enabled"
        self.force_json = force_json      # force Ollama JSON grammar (default OFF: CSV contract)
        # Cumulative usage across complete() calls. Ollama's /api/chat returns
        # prompt_eval_count (input tokens), eval_count (output tokens), and *_duration
        # (ns) per call; the previous frozen run discarded them. Summed here so a run can
        # report total input/output tokens + model time for the paper's compute-cost methods.
        self._usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0,
                       "eval_ns": 0, "total_ns": 0}

    def complete(self, prompt):
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.num_predict,
                **({"top_p": self.top_p} if self.top_p is not None else {}),
                **({"top_k": self.top_k} if self.top_k is not None else {}),
            },
        }
        # Thinking control: Ollama reads `think` at the TOP LEVEL of the request
        # (NOT inside `options` — that is a no-op; a Modelfile -nothink variant is
        # also unreliable). Only set it when explicitly disabled/enabled so plain
        # non-thinking models (qwen2.5, gemma3, llama3) are unaffected.
        if self.thinking == "disabled":
            payload["think"] = False
        elif self.thinking == "enabled":
            payload["think"] = True
        # Output format: do NOT force Ollama's JSON grammar by default. The prompt uses a
        # comma-separated (CSV) contract; forcing format="json" makes the model wrap the CSV
        # in arbitrary JSON keys ("response"/"reasoning"), which a reasoning-tuned model
        # (gemma4:e4b) escalates into unparseable reasoning-only output. (The governed_broker
        # reference shipped format=None for the identical DeepSeek-R1 symptom.)
        if self.force_json:
            payload["format"] = "json"
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.host}/api/chat", data=data,
            headers={"Content-Type": "application/json"}, method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except OSError as e:
            # OSError, not urllib.error.URLError. URLError is itself an OSError subclass, so this is
            # a strict widening -- but the failures a long local run actually hits do NOT arrive as
            # URLError: a stuck generation surfaces as TimeoutError from resp.read(), and a model
            # runner that dies mid-generation (CUDA OOM, VRAM eviction) as ConnectionResetError.
            # Both were escaping the retry in call_llm and would have killed the run exactly as the
            # 2026-08-12 HTTP 500 did, which is the failure this narrow clause was written for.
            raise LLMCallError(f"Ollama request failed: {e}") from e
        except json.JSONDecodeError as e:
            raise LLMCallError(f"Ollama returned non-JSON envelope: {e}") from e

        try:
            content = body["message"]["content"]
        except (KeyError, TypeError) as e:
            raise LLMCallError(f"Unexpected Ollama response shape: {body}") from e
        self._usage["calls"] += 1
        self._usage["input_tokens"] += int(body.get("prompt_eval_count") or 0)
        self._usage["output_tokens"] += int(body.get("eval_count") or 0)
        self._usage["eval_ns"] += int(body.get("eval_duration") or 0)
        self._usage["total_ns"] += int(body.get("total_duration") or 0)
        # Strip any leaked <think>...</think> reasoning before the caller parses it
        # (never want chain-of-thought text contaminating the rating extraction).
        return re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()

    def usage_summary(self):
        """Cumulative token/time usage across all complete() calls this run."""
        u = dict(self._usage)
        u["eval_duration_s"] = round(u["eval_ns"] / 1e9, 1)
        u["model_total_s"] = round(u["total_ns"] / 1e9, 1)
        return u


# ─────────────────────────────────────────────────────────────
# Anthropic (Claude API)
# ─────────────────────────────────────────────────────────────
# Stable system instruction — kept byte-identical across every call so it
# sits in the cacheable prefix (see prompt caching below).
_JSON_SYSTEM = (
    "You are simulating a household survey respondent. Answer strictly in "
    "the JSON format requested by the user. Output only the JSON object — no "
    "markdown code fences, no commentary before or after."
)

# The survey-faithful arm does NOT ask for JSON. Its construct blocks want one
# "ITEM <n> | score: <int>" line per item and its adaptation questions want a bare integer, so
# _JSON_SYSTEM would contradict the user prompt on every call. A model that obeys the system
# instruction returns an object, the strict parsers reject it, and every rejection costs a paid
# retry -- so the format instruction has to match the arm.
_FORMAT_SYSTEM = (
    "You are simulating a household survey respondent. Follow the output format the user "
    "specifies EXACTLY — no commentary, no explanation, no markdown code fences, and nothing "
    "before or after the requested output."
)

# Separator that run_elicitation puts between the (reused) persona prefix and
# the (per-call) instructions/items. Splitting here lets us cache the persona.
_PERSONA_SEP = "\n\n---\n\n"

# USD per 1M tokens (input, output). Used for the run cost estimate.
_PRICING = {
    "claude-opus-4-8":   (5.0, 25.0),
    "claude-opus-4-7":   (5.0, 25.0),
    "claude-opus-4-6":   (5.0, 25.0),
    "claude-sonnet-5":   (2.0, 10.0),   # standard tier; batch = 50% off, cache read = 0.1x
    "claude-sonnet-4-6": (3.0, 15.0),
    "claude-haiku-4-5":  (1.0,  5.0),
}


def _load_key(env_vars, key_file_attr):
    """Resolve an API key. Precedence: (1) the first non-empty env var in `env_vars`;
    (2) the first non-empty line of the file at config.<key_file_attr>. None if neither."""
    for var in env_vars:
        val = (os.environ.get(var) or "").strip()
        if val:
            return val
    key_file = getattr(config, key_file_attr, None)
    if key_file and os.path.exists(key_file):
        with open(key_file, encoding="utf-8-sig") as f:
            for line in f:
                line = line.strip()
                if line:
                    return line
    return None


def _load_api_key():
    """Anthropic key: ANTHROPIC_API_KEY / ANTHROPIC_AUTH_TOKEN env, else config.ANTHROPIC_KEY_FILE."""
    return _load_key(("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"), "ANTHROPIC_KEY_FILE")


def _load_openai_key():
    """OpenAI key: OPENAI_API_KEY env, else config.OPENAI_KEY_FILE."""
    return _load_key(("OPENAI_API_KEY",), "OPENAI_KEY_FILE")


# Models whose temperature is FIXED: they reject every value except this one. Verified by calling
# (2026-08-13): claude-sonnet-5 accepts temperature=1 and rejects 0.7 and 0 with "`temperature` is
# deprecated for this model"; top_p, top_k and seed are refused outright.
#
# The value is sent EXPLICITLY rather than omitted. Omitting it runs at a vendor default that never
# appears in the request or the provenance record, which is precisely the "what temperature was
# this actually run at?" question a reviewer asks and the run cannot answer. Sending it makes the
# sampling regime a recorded fact, and makes a mismatch with the configured temperature loud
# instead of silent.
_FIXED_TEMPERATURE = {"sonnet-5": 1.0}


def _fixed_temperature(model: str):
    """The only temperature this model accepts, or None if it accepts a range."""
    m = model.lower()
    for key, value in _FIXED_TEMPERATURE.items():
        if key in m:
            return value
    return None


def _supports_sampling(model: str) -> bool:
    """
    Some models removed temperature/top_p/top_k — sending them returns a 400 on EVERY call, so this
    has to be right before a paid run starts, not discovered during one.

    Known to reject them: Opus 4.7 / 4.8, and Sonnet 5 (confirmed 2026-08-13 by a live probe:
    "`temperature` is deprecated for this model"). Sonnet 4.6, Haiku 4.5, Opus 4.6 and earlier
    still accept it.

    The list is empirical, not derivable — a new model id defaults to "sends temperature" and the
    only way to know is to call it. That is why the probe exists.
    """
    m = model.lower()
    return not ("opus-4-7" in m or "opus-4-8" in m or "sonnet-5" in m)


class AnthropicBackend:
    """
    Calls the Claude API via the official Anthropic SDK. Mirrors the
    OllamaBackend interface: construct with a model + temperature + token
    cap, then call .complete(prompt) -> str.

    Prompt caching: each profile reuses one persona prefix across ~7 calls
    (the constructs + the action block). We place that persona in a cached
    system block so calls 2..N for the same profile read it from cache
    instead of reprocessing it. NOTE: Anthropic only caches prefixes above a
    model-dependent minimum (~1024-4096 tokens); a short persona silently
    won't cache (no error, just cache_read_input_tokens=0). The breakpoint is
    harmless either way and pays off if personas grow.

    Temperature: forwarded only on models that accept it. On Opus 4.7/4.8 it
    is omitted (those models 400 on sampling params) and a one-time warning is
    printed — for this study, where temperature drives between-run response
    variance, prefer a model that supports it (e.g. claude-sonnet-4-6 or
    claude-haiku-4-5).
    """

    _warned_no_temp = False

    def __init__(self, model="claude-opus-4-8", temperature=config.TEMPERATURE,
                 system_prompt=None,
                 num_predict=config.NUM_PREDICT, timeout=120, max_retries=4,
                 cache_persona=True, top_p=None, top_k=None):
        try:
            import anthropic
        except ImportError as e:                      # pragma: no cover
            raise LLMCallError(
                "The 'anthropic' package is required for the Claude backend. "
                "Install it with: pip install anthropic"
            ) from e

        api_key = _load_api_key()
        if not api_key:
            raise LLMCallError(
                "No Anthropic API key found. Set ANTHROPIC_API_KEY (or "
                "ANTHROPIC_AUTH_TOKEN), or point config.ANTHROPIC_KEY_FILE at "
                "a file containing the key."
            )

        self._anthropic = anthropic
        self.model = model
        # Defaults to the JSON instruction the committed arms ran under, so they are unchanged.
        # The survey-faithful arm passes _FORMAT_SYSTEM: its prompts ask for "ITEM n | score: N"
        # lines and bare integers, and telling the model to emit JSON on top of that buys a
        # rejected parse and a paid retry on every call.
        self.system_prompt = _JSON_SYSTEM if system_prompt is None else system_prompt
        self.temperature = temperature
        self.max_tokens = num_predict            # Ollama's num_predict ~ max_tokens
        # None = not sent; the API default applies and runmeta records null rather than a guess.
        self.top_p = top_p
        self.top_k = top_k
        self.cache_persona = cache_persona
        # Cumulative usage across all .complete() calls on this backend.
        self.n_calls = 0
        self.tok_in = self.tok_cache_write = self.tok_cache_read = self.tok_out = 0
        # SDK retries 429/5xx with backoff; bump the default a little.
        self.client = anthropic.Anthropic(
            api_key=api_key,
            max_retries=max_retries,
            timeout=timeout,
        )

    def _split_persona(self, prompt):
        """Return (persona_or_None, user_text)."""
        if self.cache_persona and _PERSONA_SEP in prompt:
            persona, rest = prompt.split(_PERSONA_SEP, 1)
            return persona.strip(), rest.strip()
        return None, prompt

    def _build_system(self, persona):
        system = [{"type": "text", "text": self.system_prompt}]
        if persona:
            # Cache breakpoint on the persona: caches the JSON instruction +
            # this profile's persona together for the profile's later calls.
            system.append({
                "type": "text",
                "text": persona,
                "cache_control": {"type": "ephemeral"},
            })
        return system

    def complete(self, prompt):
        persona, user_text = self._split_persona(prompt)
        system = self._build_system(persona)

        kwargs = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": user_text}],
        }
        fixed = _fixed_temperature(self.model)
        if fixed is not None:
            # Fixed-temperature model: send its one legal value so the request records the sampling
            # regime, and say so once if the configured temperature cannot be honoured.
            kwargs["temperature"] = fixed
            if abs(self.temperature - fixed) > 1e-9 and not AnthropicBackend._warned_no_temp:
                AnthropicBackend._warned_no_temp = True
                print(f"  [warn] {self.model} runs at a FIXED temperature of {fixed}; the "
                      f"configured {self.temperature} cannot be applied and is NOT in effect. "
                      f"Run-to-run variance is therefore not comparable with an arm run at "
                      f"{self.temperature} -- state this in Methods.")
        elif _supports_sampling(self.model):
            kwargs["temperature"] = self.temperature
        # TEMPERATURE AND TOP_P ARE MUTUALLY EXCLUSIVE on claude-sonnet-4-6. Verified by calling it
        # (2026-08-14): sending both returns 400 "`temperature` and `top_p` cannot both be
        # specified for this model. Please use only one." temperature+top_k is fine, top_p+top_k
        # without temperature is fine. So a Claude arm can match a local model on temperature OR on
        # top_p, never on both -- gemma4:12b takes all three together, Claude does not.
        # Refused here rather than silently dropped: a run that reports a sampling regime it could
        # not have used is worse than a run that will not start.
        if self.top_p is not None and kwargs.get("temperature") is not None:
            raise LLMCallError(
                f"{self.model} rejects temperature and top_p in the same request (verified "
                f"2026-08-14: HTTP 400, 'cannot both be specified for this model'). This arm "
                f"configures temperature={kwargs['temperature']} and top_p={self.top_p}. Choose "
                f"one: temperature + top_k, or top_p + top_k with no temperature.")
        # top_p / top_k otherwise ride on the same capability check as temperature: the models that
        # removed sampling params removed all three. Only sent when explicitly configured, so an arm
        # that leaves them unset still records null rather than a fabricated default.
        if _supports_sampling(self.model):
            if self.top_p is not None:
                kwargs["top_p"] = self.top_p
            if self.top_k is not None:
                kwargs["top_k"] = self.top_k
        elif self.top_p is not None or self.top_k is not None:
            raise LLMCallError(
                f"{self.model} does not accept top_p/top_k (sampling params were removed on "
                f"Opus 4.7/4.8 and Sonnet 5), but the arm configures them. Refusing rather than "
                f"dropping them silently: the run would record a truncation regime it did not use. "
                f"Use claude-sonnet-4-6 to set them, or leave them unset for this model.")
        elif not AnthropicBackend._warned_no_temp:
            AnthropicBackend._warned_no_temp = True
            print(f"  [warn] model {self.model} ignores temperature "
                  f"(sampling params removed on Opus 4.7/4.8 and Sonnet 5). For "
                  f"temperature-driven response variance, use e.g. "
                  f"claude-sonnet-4-6 or claude-haiku-4-5.")

        try:
            resp = self.client.messages.create(**kwargs)
        except self._anthropic.APIError as e:         # rate limit, 5xx, 400, ...
            raise LLMCallError(f"Anthropic request failed: {e}") from e

        # Expose usage for telemetry / cache verification, and accumulate.
        self.last_usage = resp.usage
        self.n_calls += 1
        self.tok_in += resp.usage.input_tokens or 0
        self.tok_cache_write += resp.usage.cache_creation_input_tokens or 0
        self.tok_cache_read += resp.usage.cache_read_input_tokens or 0
        self.tok_out += resp.usage.output_tokens or 0

        text = "".join(b.text for b in resp.content if b.type == "text")
        if not text:
            raise LLMCallError(
                f"Anthropic returned no text (stop_reason={resp.stop_reason})")
        return text

    def usage_summary(self):
        """Cumulative token usage + estimated cost across all calls."""
        rate = next((r for k, r in _PRICING.items() if k in self.model), None)
        s = {
            "model": self.model,
            "calls": self.n_calls,
            "input_tokens": self.tok_in,
            "cache_write_tokens": self.tok_cache_write,
            "cache_read_tokens": self.tok_cache_read,
            "output_tokens": self.tok_out,
            "est_cost_usd": None,
        }
        if rate:
            in_rate, out_rate = rate
            s["est_cost_usd"] = round(
                (self.tok_in * in_rate
                 + self.tok_cache_write * in_rate * 1.25
                 + self.tok_cache_read * in_rate * 0.10
                 + self.tok_out * out_rate) / 1_000_000, 4)
        return s


# ─────────────────────────────────────────────────────────────
# OpenAI (GPT API)
# ─────────────────────────────────────────────────────────────
# USD per 1M tokens (input, output). APPROXIMATE -- verify at
# platform.openai.com/pricing before relying on est_cost_usd.
_OPENAI_PRICING = {
    "gpt-4o":       (2.5, 10.0),
    "gpt-4o-mini":  (0.15, 0.6),
    "gpt-4.1":      (2.0,  8.0),
    "gpt-4.1-mini": (0.4,  1.6),
    "gpt-4-turbo":  (10.0, 30.0),
}


def _openai_supports_sampling(model: str) -> bool:
    """The o-series reasoning models (o1/o3/o4) reject a custom temperature; the gpt-4o /
    gpt-4.1 / gpt-4-turbo families accept it. This study drives between-run variance with
    temperature, so prefer a gpt-* model that supports it."""
    m = model.lower()
    return not (m.startswith("o1") or m.startswith("o3") or m.startswith("o4"))


class OpenAIBackend:
    """Calls the OpenAI Chat Completions API via the official `openai` SDK. Mirrors
    OllamaBackend / AnthropicBackend: construct with a model + temperature + token cap, then
    .complete(prompt) -> str.

    Prompt caching is AUTOMATIC on OpenAI (prefixes >~1024 tokens, no cache_control needed), so
    the reused persona is placed at the front of the system message and caches on its own; cached
    input is read back from usage.prompt_tokens_details.cached_tokens. Temperature is forwarded
    only on sampling-capable models (the o-series rejects it).

    NOTE: the system instruction mirrors AnthropicBackend (_JSON_SYSTEM) -- validate it against the
    active prompt contract when this backend is first run for the study."""

    _warned_no_temp = False

    def __init__(self, model="gpt-4o", temperature=config.TEMPERATURE,
                 num_predict=config.NUM_PREDICT, timeout=120, max_retries=4,
                 cache_persona=True):
        try:
            import openai
        except ImportError as e:                      # pragma: no cover
            raise LLMCallError(
                "The 'openai' package is required for the GPT backend. "
                "Install it with: pip install openai"
            ) from e

        api_key = _load_openai_key()
        if not api_key:
            raise LLMCallError(
                "No OpenAI API key found. Set OPENAI_API_KEY, or point "
                "config.OPENAI_KEY_FILE at a file containing the key."
            )

        self._openai = openai
        self.model = model
        self.temperature = temperature
        self.max_tokens = num_predict             # Ollama's num_predict ~ max_tokens
        self.cache_persona = cache_persona
        # Cumulative usage across all .complete() calls on this backend.
        self.n_calls = 0
        self.tok_in = self.tok_cache_read = self.tok_out = 0
        self.client = openai.OpenAI(api_key=api_key, max_retries=max_retries, timeout=timeout)

    def complete(self, prompt):
        # persona reused across a profile's calls -> front of the system message so OpenAI
        # auto-caches that prefix.
        persona, user_text = None, prompt
        if self.cache_persona and _PERSONA_SEP in prompt:
            persona, user_text = (p.strip() for p in prompt.split(_PERSONA_SEP, 1))
        system = _JSON_SYSTEM if not persona else f"{_JSON_SYSTEM}{_PERSONA_SEP}{persona}"
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": user_text}]

        kwargs = {"model": self.model, "messages": messages, "max_tokens": self.max_tokens}
        if _openai_supports_sampling(self.model):
            kwargs["temperature"] = self.temperature
        elif not OpenAIBackend._warned_no_temp:
            OpenAIBackend._warned_no_temp = True
            print(f"  [warn] model {self.model} ignores temperature (o-series). For "
                  f"temperature-driven response variance, use a gpt-4o / gpt-4.1 model.")

        try:
            resp = self.client.chat.completions.create(**kwargs)
        except self._openai.OpenAIError as e:         # rate limit, 5xx, 400, ...
            raise LLMCallError(f"OpenAI request failed: {e}") from e

        u = resp.usage
        self.last_usage = u
        self.n_calls += 1
        self.tok_in += (getattr(u, "prompt_tokens", 0) or 0)
        details = getattr(u, "prompt_tokens_details", None)
        self.tok_cache_read += (getattr(details, "cached_tokens", 0) or 0) if details else 0
        self.tok_out += (getattr(u, "completion_tokens", 0) or 0)

        choice = resp.choices[0]
        text = (choice.message.content or "").strip()
        if not text:
            raise LLMCallError(f"OpenAI returned no text (finish_reason={choice.finish_reason})")
        return text

    def usage_summary(self):
        """Cumulative token usage + estimated cost across all calls (cached input ~0.5x)."""
        # Longest key first so a dated/suffixed id resolves to its MOST specific entry:
        # "gpt-4o-mini-2024-07-18" -> "gpt-4o-mini" (not "gpt-4o", which is a prefix of it).
        # A plain `k in self.model` would mis-price every -mini at the base rate.
        rate = next((_OPENAI_PRICING[k] for k in sorted(_OPENAI_PRICING, key=len, reverse=True)
                     if self.model.startswith(k)), None)
        s = {
            "model": self.model,
            "calls": self.n_calls,
            "input_tokens": self.tok_in,
            "cache_read_tokens": self.tok_cache_read,
            "output_tokens": self.tok_out,
            "est_cost_usd": None,
        }
        if rate:
            in_rate, out_rate = rate
            s["est_cost_usd"] = round(
                ((self.tok_in - self.tok_cache_read) * in_rate
                 + self.tok_cache_read * in_rate * 0.5
                 + self.tok_out * out_rate) / 1_000_000, 4)
        return s


# ─────────────────────────────────────────────────────────────
# Mock backend (offline, deterministic)
# ─────────────────────────────────────────────────────────────
class MockBackend:
    """
    Returns plausible, deterministic JSON for any elicitation prompt
    WITHOUT calling a model. Used for smoke-testing the pipeline:
    profile building, prompt assembly, parsing, retries, aggregation,
    and CSV export all exercise real code paths.

    Ratings are a deterministic function of the prompt hash, so the same
    profile/run is reproducible but profiles differ from one another.
    """

    def __init__(self, model="mock", **_):
        self.model = model

    def _seed(self, text):
        return int(hashlib.md5(text.encode("utf-8")).hexdigest(), 16)

    def _rating(self, seed, salt):
        return (self._seed(str(seed) + salt) % 5) + 1   # 1..5

    def complete(self, prompt):
        base = self._seed(prompt)

        # Flood-experience confirmation prompt
        if "experienced_flood" in prompt:
            yes = (base % 2 == 0)
            return json.dumps({
                "experienced_flood": yes,
                "description": "Water entered the property during a past storm."
                               if yes else "none",
            })

        # Action elicitation prompt
        if "Not at all willing" in prompt or '"do_nothing"' in prompt:
            out = {}
            for a in config.ACTIONS:
                out[a] = {"rating": self._rating(base, a),
                          "reason": "Mock reason based on household situation."}
            return json.dumps(out)

        # Survey-faithful adaptation question: one item, one integer back. Matched BEFORE the
        # itemwise branch because it carries neither "ITEM" nor "score:", and if it fell through to
        # the legacy JSON branch the mock would return an object that the strict adaptation parser
        # rejects — making a working pipeline look broken.
        if "Reply with ONLY one integer from 1 to 5" in prompt:
            return str(self._rating(base, "adapt"))

        # Itemwise construct measurement prompt: 'ITEM <n> | [think: ...] | score: R'
        # (the only measurement arm; think/nothink share this parser-visible format).
        if "ITEM" in prompt and "score:" in prompt:
            m = re.search(r"Output exactly (\d+) lines", prompt)
            n_items = int(m.group(1)) if m else max(len(re.findall(r'\n\s*\d+\)\s', prompt)), 1)
            return "\n".join(
                f"ITEM {i} | think: mock reasoning | score: {self._rating(base, f'i{i}')}"
                for i in range(1, n_items + 1))

        # Legacy comma-separated / JSON measurement prompt (compatibility only)
        n_items = len(re.findall(r'Item\s+\d+\s*:', prompt))
        n_items = max(n_items, 1)
        out = {}
        for i in range(1, n_items + 1):
            out[f"item_{i}"] = {"rating": self._rating(base, f"i{i}"),
                                "reason": "Mock reason."}
        return json.dumps(out)


# ─────────────────────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────────────────────
def get_backend(model, use_mock=False, backend=None, **kwargs):
    """
    Pick a backend:
      - use_mock=True or model=="mock"        -> MockBackend (offline)
      - backend="anthropic" OR model starts   -> AnthropicBackend (Claude API)
        with "claude"
      - backend="openai" OR model starts      -> OpenAIBackend (GPT API)
        with "gpt"
      - otherwise                             -> OllamaBackend (local)
    Pass backend="ollama"/"anthropic"/"openai"/"mock" to force one explicitly.
    NOTE: OpenAI o-series reasoning models (o1/o3/o4) do NOT start with "gpt", so
    route them with an explicit backend="openai" (they also ignore temperature).
    """
    thinking = kwargs.pop("thinking", "auto")     # Ollama-only; mock/anthropic ignore it
    if use_mock or model == "mock" or backend == "mock":
        return MockBackend(model=model, **kwargs)
    if backend == "anthropic" or (backend is None and str(model).startswith("claude")):
        return AnthropicBackend(model=model, **kwargs)
    if backend == "openai" or (backend is None and str(model).startswith("gpt")):
        return OpenAIBackend(model=model, **kwargs)
    return OllamaBackend(model=model, thinking=thinking, **kwargs)
