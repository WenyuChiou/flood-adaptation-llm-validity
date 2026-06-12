"""Back-compat runner shim for floodllm.analysis.fidelity."""

import argparse
import os as _os
import sys as _sys

_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

from floodllm.analysis.fidelity import *  # noqa: F401,F403
from floodllm.paths import ARMS


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=sorted(ARMS), default="nothink")
    ap.add_argument("--llm", default=None)
    ap.add_argument("--paths", default=None)
    ap.add_argument("--label", default=None)
    args = ap.parse_args()
    main(arm=args.arm, llm=args.llm, paths=args.paths, label=args.label)
