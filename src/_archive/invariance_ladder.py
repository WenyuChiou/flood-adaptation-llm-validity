"""Back-compat runner shim for floodllm.analysis.invariance ladder mode."""

import argparse
import os as _os
import sys as _sys

_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

from floodllm.analysis.invariance import *  # noqa: F401,F403


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--grouping", choices=["mgnmg", "tenure"], default="tenure")
    ap.add_argument("--out-dir", default="outputs/sem_results")
    args = ap.parse_args()
    main_ladder(grouping=args.grouping, out_dir=args.out_dir)
