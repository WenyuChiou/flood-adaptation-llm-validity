"""Sonnet 5 rejects `temperature`. So: what sampling control is left, and does it still vary?

This decides whether the 10-run design survives on this model. The paper's headline is about
between-household variance, and the run-to-run spread is what the median-of-10 and the [min, max]
brackets are built from. If the model is deterministic without temperature, ten runs are ten copies
and every run-range in the paper would be a fabricated zero.

Cheap: ~15 calls, a few US cents.

    python scripts/probe_sonnet_variance.py [--model claude-sonnet-5] [--repeats 5]
"""
import argparse
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from floodllm import config                                        # noqa: E402
from floodllm.backends import _FORMAT_SYSTEM, _load_api_key        # noqa: E402
from floodllm.parsing import parse_rating_response                 # noqa: E402
from floodllm.personas import build_profiles, load_survey          # noqa: E402
from floodllm.prompts import (build_measurement_prompt,            # noqa: E402
                              build_persona_prompt)

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="claude-sonnet-5")
ap.add_argument("--repeats", type=int, default=5)
args = ap.parse_args()

import anthropic                                                    # noqa: E402

client = anthropic.Anthropic(api_key=_load_api_key())
survey = load_survey()
prof = build_profiles(survey, config.GROUPS[0], 1, None)[0]
persona = build_persona_prompt(prof)
text = config.administered_item_text()
cols = config.CONSTRUCT_ITEMS_FULL["TP"]                  # the 11-item block: most room to differ
prompt = build_measurement_prompt(persona, [(c, text[c]) for c in cols],
                                  variant="itemwise_nothink_fullscale", construct="TP")
persona_part, rest = prompt.split("\n\n---\n\n", 1)
system = [{"type": "text", "text": _FORMAT_SYSTEM},
          {"type": "text", "text": persona_part.strip()}]


def call(**extra):
    r = client.messages.create(model=args.model, max_tokens=256, system=system,
                               messages=[{"role": "user", "content": rest.strip()}], **extra)
    return r.content[0].text


# ---- 1. which sampling knobs does this model accept? -------------------------------------
print(f"model {args.model}: which sampling parameters are accepted?")
for name, kw in (("temperature=0.7", {"temperature": 0.7}),
                 ("top_p=0.9", {"top_p": 0.9}),
                 ("top_k=40", {"top_k": 40}),
                 ("(none)", {})):
    try:
        call(**kw)
        print(f"  {name:16} ACCEPTED")
    except Exception as e:                                          # noqa: BLE001
        msg = str(e).split("'message': ")[-1][:90]
        print(f"  {name:16} REJECTED  {msg}")

# ---- 2. with no sampling control, does the answer still vary? ----------------------------
print(f"\nsame prompt x {args.repeats}, no sampling parameters — does the reply vary?")
seen, vectors = Counter(), []
for i in range(args.repeats):
    raw = call()
    ratings, _r, ok = parse_rating_response(raw, cols)
    vec = tuple(ratings.get(c) for c in cols)
    vectors.append(vec)
    seen[vec] += 1
    print(f"  call {i+1}: parse={'OK' if ok else 'FAIL'}  {vec}")

print(f"\ndistinct answer vectors: {len(seen)} of {args.repeats}")
if len(seen) == 1:
    print("  DETERMINISTIC -- ten runs would be ten identical copies.")
    print("  The median-of-10 and every [min, max] run range would be a fabricated zero.")
else:
    diff = [i for i, c in enumerate(cols)
            if len({v[i] for v in vectors}) > 1]
    print(f"  VARIES on {len(diff)}/{len(cols)} items: {[cols[i] for i in diff]}")
    print("  The 10-run design still measures something on this model.")
