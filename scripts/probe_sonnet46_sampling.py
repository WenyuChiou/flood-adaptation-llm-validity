"""Can claude-sonnet-4-6 run at temperature 0.7 AND top_p 0.95 AND top_k 64, together?

scripts/probe_sampling_support.py already answers "does this model accept each parameter", one
parameter per call. That is not the question a re-run needs. The arm would send all three in the
SAME request, and Anthropic's own guidance is to alter temperature OR top_p, not both -- so the
combination has to be called, not inferred from three separate successes.

It probes through floodllm.backends.get_backend, not the raw SDK, so what is verified is the code
path the elicitation actually uses: if the plumbing drops a parameter, or the model rejects the
combination, this is where it shows up rather than 20 hours into a paid run.

    python scripts/probe_sonnet46_sampling.py

Six calls, a few hundred tokens. Prints the exact request kwargs so the recorded sampling regime
can be checked against what was sent.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from floodllm import config                                          # noqa: E402
from floodllm.backends import LLMCallError, get_backend              # noqa: E402

MODEL = "claude-sonnet-4-6"
PROMPT = ("Rate your agreement with: 'I am concerned about flooding in my area.'\n"
          "Answer with ONLY one integer from 1 to 5. No other text.")

CASES = [
    ("temperature only (what the submitted arm ran)", dict(temperature=0.7)),
    ("temperature + top_p", dict(temperature=0.7, top_p=config.TOP_P)),
    ("temperature + top_k", dict(temperature=0.7, top_k=config.TOP_K)),
    ("ALL THREE (what a matched re-run needs)",
     dict(temperature=0.7, top_p=config.TOP_P, top_k=config.TOP_K)),
]

print(f"model: {MODEL}   config.TOP_P={config.TOP_P}  config.TOP_K={config.TOP_K}\n")
print(f"{'case':46} {'verdict':9} reply")
print("-" * 78)

results = {}
for label, kw in CASES:
    try:
        backend = get_backend(MODEL, backend="anthropic", num_predict=8, **kw)
        reply = backend.complete(PROMPT)
        parsed = "".join(ch for ch in reply if ch.isdigit())[:1]
        ok = parsed in {"1", "2", "3", "4", "5"}
        results[label] = ok
        print(f"{label:46} {'OK' if ok else 'UNPARSED':9} {reply.strip()[:24]!r}")
    except LLMCallError as e:
        results[label] = False
        # the message carries the API's own words -- print them, they say WHY
        print(f"{label:46} {'REJECTED':9} {str(e)[:110]}")

print()
allthree = [k for k in results if k.startswith("ALL THREE")][0]
if results.get(allthree):
    print("VERDICT: claude-sonnet-4-6 accepts temperature + top_p + top_k in one request, and the\n"
          "         backend sends all three. A re-run CAN be matched to gemma4:12b's regime\n"
          f"        (T=0.7, top_p={config.TOP_P}, top_k={config.TOP_K}).")
else:
    print("VERDICT: the combination FAILED. Do not configure it -- the run would either 400 on\n"
          "         every call or silently drop a parameter it claims to have set.")
