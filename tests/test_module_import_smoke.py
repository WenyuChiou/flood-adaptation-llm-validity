"""Every figure and table module must at least import.

Written after a syntax error sat in floodllm/figures/equity.py through a full green suite: no test
imports the figure modules, so a module that cannot even be parsed still reported 185 passed. These
tests do not check what a figure looks like — only that the module is loadable, which is the cheap
half of the problem and the half that was completely uncovered.

Imports happen INSIDE the tests, never at module scope: several of these pull in matplotlib, and the
chain used to pull in semopy, whose module-level import breaks pytest's output capture for the whole
session (see tests/test_composite_item_sets.py).
"""
import importlib
import pkgutil

import pytest


def _modules(package_name):
    package = importlib.import_module(package_name)
    return sorted(m.name for m in pkgutil.iter_modules(package.__path__)
                  if not m.name.startswith("_"))


@pytest.mark.parametrize("pkg", ["floodllm.figures", "floodllm.tables", "floodllm.analysis"])
def test_every_submodule_imports(pkg):
    broken = {}
    for name in _modules(pkg):
        try:
            importlib.import_module(f"{pkg}.{name}")
        except Exception as exc:                       # noqa: BLE001 - report them all at once
            broken[f"{pkg}.{name}"] = f"{type(exc).__name__}: {exc}"
    assert not broken, "modules failed to import:\n" + "\n".join(
        f"  {k}: {v}" for k, v in broken.items())


def test_the_figure_and_table_registries_resolve_to_real_callables():
    """A registry entry pointing at a renamed or deleted function is the same class of break: it
    passes collection and fails only when someone builds that output."""
    from floodllm.figures import FIGURE_REGISTRY
    from floodllm.tables import TABLE_REGISTRY

    for label, reg in (("figure", FIGURE_REGISTRY), ("table", TABLE_REGISTRY)):
        for key, fn in reg.items():
            assert callable(fn), f"{label} registry entry {key!r} is not callable"
