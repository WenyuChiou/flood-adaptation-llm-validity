"""Back-compat runner shim for floodllm.analysis.determinism."""

import os as _os
import sys as _sys

_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

from floodllm.analysis.determinism import *  # noqa: F401,F403


TAG_TO_ARM = {
    "fiwg12bD3nt": "nothink",
    "fiwg12bD3": "think",
    "fiwg12b": "think",
    "nothink": "nothink",
    "think": "think",
}


def _arm_from_argv(argv=None):
    argv = _sys.argv if argv is None else argv
    if len(argv) <= 1:
        return "nothink"
    value = argv[1]
    try:
        return TAG_TO_ARM[value]
    except KeyError as exc:
        raise ValueError(f"unknown legacy tag/arm: {value}") from exc


if __name__ == "__main__":
    main(_arm_from_argv())
