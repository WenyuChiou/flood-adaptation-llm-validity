"""Back-compat runner shim for floodllm.figures.measurement."""

import os as _os
import sys as _sys

_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

from floodllm.figures.measurement import AI_CHECKPOINT, CONS, THRESH, ai_alpha, cronbach, human_alpha, main


if __name__ == "__main__":
    main()
