"""Does Sonnet actually answer this instrument in the required format, and does it parse?

A --mock run proves the plumbing and nothing else: the mock returns canned, correctly-formatted
text, so it cannot fail. This probe sends the REAL prompts to the REAL model and runs the REAL
parsers over the replies, on a handful of households — one per tenure branch, so every prompt type
is exercised: the five construct blocks and each of FI / HE / BP / RL.

It is deliberately tiny. At the 4.6-measured rate a household costs about 8 calls, so three
households is ~24 calls ≈ 3 US cents. Run it before spending $12 on a full run, not after.

    python scripts/probe_sonnet_survey.py [--households 3]

The model defaults to the one locked by the arm (currently
``claude-sonnet-4-6``).  A conflicting ``--model`` is refused so a probe
cannot validate one model and then launch another under the same arm name.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from floodllm import config                                          # noqa: E402
from floodllm.backends import _FORMAT_SYSTEM, get_backend            # noqa: E402
from floodllm.parsing import parse_rating_response                   # noqa: E402
from floodllm.paths import ARMS                                      # noqa: E402
from floodllm.personas import build_profiles, load_survey            # noqa: E402
from floodllm.prompts import (build_adaptation_prompt,               # noqa: E402
                              build_measurement_prompt,
                              build_persona_prompt,
                              parse_adaptation_response)

ap = argparse.ArgumentParser()
ap.add_argument("--model", default=None)
ap.add_argument("--households", type=int, default=3)
ap.add_argument("--arm", default="sonnet_survey")
args = ap.parse_args()

cfg = ARMS[args.arm]
model = cfg.get("model") or args.model
if args.model and cfg.get("model") and args.model != cfg["model"]:
    raise SystemExit(
        f"arm {args.arm!r} locks model={cfg['model']!r}; refusing --model {args.model!r}"
    )
if not model:
    raise SystemExit(f"arm {args.arm!r} does not define a model; pass --model explicitly")
survey = load_survey()

# One household per tenure branch, so FI / HE / BP / RL are all exercised.
wanted, chosen = ["homeowner", "renter", "resident"], []
for group in config.GROUPS:
    for p in build_profiles(survey, group, None, None):
        if p.tenure in wanted:
            chosen.append(p)
            wanted.remove(p.tenure)
    if not wanted:
        break
chosen = chosen[: args.households]

backend = get_backend(
    model,
    num_predict=cfg.get("num_predict", 256),
    temperature=cfg.get("temperature", config.TEMPERATURE),
    top_p=cfg.get("top_p"),
    top_k=cfg.get("top_k"),
    system_prompt=_FORMAT_SYSTEM,
)
text = config.administered_item_text()

print(f"model={model}  households={len(chosen)}  "
      f"system={'format-agnostic' if 'JSON' not in _FORMAT_SYSTEM else 'JSON'}")
print(f"{'household':22} {'prompt':6} {'want':>5} {'got':>5} {'parse':>6} {'sec':>6}  raw (first 54 ch)")
print("-" * 108)

fails, calls, t0 = [], 0, time.time()
for p in chosen:
    for con in config.CONSTRUCT_ITEMS_FULL:
        cols = config.CONSTRUCT_ITEMS_FULL[con]
        prompt = build_measurement_prompt(
            build_persona_prompt(p), [(c, text[c]) for c in cols],
            variant=cfg["prompt_variant"], construct=con)
        t = time.time()
        raw = backend.complete(prompt)
        dt = time.time() - t
        calls += 1
        ratings, _reasons, ok = parse_rating_response(raw, cols)
        good = ok and len(ratings) == len(cols) and all(1 <= v <= 5 for v in ratings.values())
        if not good:
            fails.append((p.tenure, con, raw))
        print(f"{p.group+'/'+str(p.profile_id)+' '+p.tenure:22} {con:6} {len(cols):>5} "
              f"{len(ratings):>5} {('OK' if good else 'FAIL'):>6} {dt:>6.2f}  "
              f"{raw[:54].replace(chr(10), ' / ')}")
    for item in config.adaptation_items_for(p.tenure):
        prompt = build_adaptation_prompt(build_persona_prompt(p), item)
        t = time.time()
        raw = backend.complete(prompt)
        dt = time.time() - t
        calls += 1
        val = parse_adaptation_response(raw)
        good = val is not None and 1 <= val <= 5
        if not good:
            fails.append((p.tenure, item, raw))
        print(f"{'':22} {item:6} {1:>5} {str(val):>5} {('OK' if good else 'FAIL'):>6} {dt:>6.2f}  "
              f"{raw[:54].replace(chr(10), ' / ')}")

wall = time.time() - t0
u = backend.usage_summary()
print("-" * 108)
print(f"{calls} calls, {len(fails)} parse failures, {wall:.0f}s wall ({wall/calls:.2f}s/call)")
print(f"tokens: in {u['input_tokens']:,}  cache_write {u['cache_write_tokens']:,}  "
      f"cache_read {u['cache_read_tokens']:,}  out {u['output_tokens']:,}")
print(f"cost this probe: ${u['est_cost_usd']:.4f}"
      if u.get("est_cost_usd") is not None else "cost: unpriced model")
if u["input_tokens"]:
    full = 7090 * 10
    per = u["input_tokens"] / calls
    print(f"per-call input {per:.0f} tok -> {per*full/1e6:.1f} M for the full 10-run arm")
if fails:
    print("\nFAILURES (raw reply in full):")
    for tenure, which, raw in fails[:6]:
        print(f"  [{tenure}/{which}] {raw[:400]!r}")
    sys.exit(1)
print("\nAll prompt types answered in the required format and parsed.")
