"""Which Claude models still accept temperature / top_p / top_k?

The cross-model comparison is only defensible if the sampling regime can be matched to the local
arm (gemma at temperature=0.7). A model that silently runs at a vendor default is a confound a
reviewer will and should challenge, so this settles by calling rather than by reading docs.

One call per (model, parameter). A rejection costs nothing; an acceptance costs a few tokens.

    python scripts/probe_sampling_support.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import anthropic                                                    # noqa: E402

from floodllm.backends import _load_api_key                         # noqa: E402

CANDIDATES = ["claude-sonnet-5", "claude-sonnet-4-6", "claude-haiku-4-5",
              "claude-opus-4-6", "claude-opus-4-8"]
PARAMS = [("temperature", {"temperature": 0.7}),
          ("top_p", {"top_p": 0.9}),
          ("top_k", {"top_k": 40})]

client = anthropic.Anthropic(api_key=_load_api_key())
msg = [{"role": "user", "content": "Reply with ONLY the digit 3. Output nothing else."}]

print(f"{'model':22} {'temperature':>12} {'top_p':>8} {'top_k':>8}   verdict")
print("-" * 74)
for model in CANDIDATES:
    row, missing = [], False
    for name, kw in PARAMS:
        try:
            client.messages.create(model=model, max_tokens=8, messages=msg, **kw)
            row.append("yes")
        except anthropic.NotFoundError:
            row, missing = ["-", "-", "-"], True
            break
        except Exception as e:                                       # noqa: BLE001
            row.append("no" if "deprecated" in str(e) or "unsupported" in str(e).lower() else "err")
    if missing:
        verdict = "model id not available"
    elif row[0] == "yes":
        verdict = "CONTROLLABLE - can match gemma at T=0.7"
    else:
        verdict = "no sampling control - vendor default only"
    print(f"{model:22} {row[0]:>12} {row[1]:>8} {row[2]:>8}   {verdict}")
