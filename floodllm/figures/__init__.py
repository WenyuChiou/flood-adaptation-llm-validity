"""Figure entry-point registry.

The registry is lazy so importing floodllm.figures does not import matplotlib.
"""

import os
from importlib import import_module

os.environ.setdefault("SOURCE_DATE_EPOCH", "0")


def _main(module_name, fn="main"):
    def run(*args, **kwargs):
        return getattr(import_module(f"{__name__}.{module_name}"), fn)(*args, **kwargs)
    return run


FIGURE_REGISTRY = {
    "levels_spread": _main("levels_spread"),
    "structure": _main("structure"),
    "dumbbell": _main("dumbbell"),
    "equity": _main("equity"),
    "equity_concordance_si": _main("equity_concordance_si"),
    "equity_dumbbell": _main("dumbbell", "main_equity"),
}

__all__ = ["FIGURE_REGISTRY"]
