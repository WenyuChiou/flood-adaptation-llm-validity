"""What CAN be controlled on claude-sonnet-5?

temperature / top_p / top_k are all rejected as deprecated. Before accepting "no sampling control"
as a limitation the paper has to disclose, ask the API directly what else it will take — sent via
extra_body so the SDK's own validation does not answer for it, and the server does.

    python scripts/probe_sonnet5_controls.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import anthropic                                                    # noqa: E402

from floodllm.backends import _load_api_key                         # noqa: E402

MODEL = "claude-sonnet-5"
client = anthropic.Anthropic(api_key=_load_api_key())
msg = [{"role": "user", "content": "Reply with ONLY the digit 3. Output nothing else."}]

CANDIDATES = [
    ("seed=42",                  {"seed": 42}),
    ("seed=0",                   {"seed": 0}),
    ("temperature=1",            {"temperature": 1}),
    ("temperature=0",            {"temperature": 0}),
    ("top_p=1",                  {"top_p": 1}),
    ("service_tier=standard_only", {"service_tier": "standard_only"}),
    ("thinking disabled",        {"thinking": {"type": "disabled"}}),
    ("thinking enabled(1024)",   {"thinking": {"type": "enabled", "budget_tokens": 1024}}),
    ("metadata user_id",         {"metadata": {"user_id": "probe"}}),
    ("stop_sequences",           {"stop_sequences": ["\n\n"]}),
]

print(f"model {MODEL}: what does the API accept?  (sent via extra_body; the server decides)")
print("-" * 92)
for label, body in CANDIDATES:
    try:
        client.messages.create(model=MODEL, max_tokens=8, messages=msg, extra_body=body)
        print(f"  {label:26} ACCEPTED")
    except Exception as e:                                           # noqa: BLE001
        s = str(e)
        detail = s.split("'message': ")[-1].strip("'}\" ")[:70] if "'message': " in s else s[:70]
        print(f"  {label:26} rejected  {detail}")

print()
print("Determinism check: identical request sent 6 times, nothing but the prompt.")
outs = []
for _ in range(6):
    r = client.messages.create(
        model=MODEL, max_tokens=64,
        messages=[{"role": "user",
                   "content": "Name one colour. Reply with ONLY the colour word."}])
    outs.append(r.content[0].text.strip())
print(f"  replies: {outs}")
print(f"  distinct: {len(set(outs))} of 6 -> "
      + ("output is NOT fixed even with no sampling parameters"
         if len(set(outs)) > 1 else "identical every time on this prompt"))
