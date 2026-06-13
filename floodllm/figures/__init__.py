"""Figure entry-point registry.

The registry is lazy so importing floodllm.figures does not import matplotlib.
"""

import os
from importlib import import_module

os.environ.setdefault("SOURCE_DATE_EPOCH", "0")


def _main(module_name):
    def run(*args, **kwargs):
        return import_module(f"{__name__}.{module_name}").main(*args, **kwargs)
    return run


FIGURE_REGISTRY = {
    "levels_spread": _main("levels_spread"),
    "structure": _main("structure"),
    "equity": _main("equity"),
}

__all__ = ["FIGURE_REGISTRY"]
