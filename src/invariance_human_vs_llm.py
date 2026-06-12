"""Back-compat runner shim for floodllm.analysis.invariance source mode."""

import argparse
import os as _os
import sys as _sys

_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

from floodllm.analysis.invariance import *  # noqa: F401,F403
from floodllm.paths import ARMS


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=sorted(ARMS), default="nothink")
    ap.add_argument("--llm", default=None, help="LLM sem-data CSV")
    ap.add_argument("--label", default=None)
    ap.add_argument("--out-dir", default="outputs/llm_runs/t1_roster")
    args = ap.parse_args()
    main_source(arm=args.arm, llm=args.llm, label=args.label, out_dir=args.out_dir)
