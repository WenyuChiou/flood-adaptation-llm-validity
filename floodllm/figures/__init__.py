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
    "measurement": _main("measurement"),
    "levels_spread": _main("levels_spread"),
    "structure": _main("structure"),
    "equity": _main("equity"),
    "prompt_design": _main("prompt_design"),
    "attr_corr": _main("attr_corr"),
    "determinism": _main("determinism"),
}

__all__ = ["FIGURE_REGISTRY"]
