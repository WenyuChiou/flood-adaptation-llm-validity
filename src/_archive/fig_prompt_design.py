"""Back-compat runner shim for floodllm.figures.prompt_design."""

import os as _os
import sys as _sys

_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

from floodllm.figures.prompt_design import *  # noqa: F401,F403


if __name__ == "__main__":
    main()
