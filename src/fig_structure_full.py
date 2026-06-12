"""Back-compat runner/import shim for floodllm.figures.structure."""

import os as _os
import sys as _sys

_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

if __name__ == "__main__" and _os.environ.get("PYTHONHASHSEED") != "0":
    _os.environ["PYTHONHASHSEED"] = "0"
    _os.execv(_sys.executable, [_sys.executable] + _sys.argv)

from floodllm.figures.structure import AI_CSV, DESC, FI, LAB, M, PATHS, PNUM, fit_betas, main


if __name__ == "__main__":
    main()
