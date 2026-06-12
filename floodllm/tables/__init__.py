"""Lazy text-table registry for the paper workflow."""

from importlib import import_module


def _main(module_name):
    def run(*args, **kwargs):
        return import_module(f"{__name__}.{module_name}").main(*args, **kwargs)
    return run


TABLE_REGISTRY = {
    "t1": _main("reliability"),
    "t2": _main("levels"),
    "t3": _main("structure"),
    "t4": _main("equity"),
}

__all__ = ["TABLE_REGISTRY"]
