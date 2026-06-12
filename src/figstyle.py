"""Back-compat import shim for floodllm.figures.style."""

import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root on sys.path

from floodllm.figures import style as _style

os = _style.os
np = _style.np
matplotlib = _style.matplotlib
mpl = _style.mpl
plt = _style.plt

OI = _style.OI
CONSTRUCT_COLOR = _style.CONSTRUCT_COLOR
CONSTRUCT_EDGE = _style.CONSTRUCT_EDGE
CONS_ORDER = _style.CONS_ORDER
CONSTRUCT_FULL = _style.CONSTRUCT_FULL
HUMAN = _style.HUMAN
LLM = _style.LLM
MM = _style.MM
W1 = _style.W1
W15 = _style.W15
W2 = _style.W2
OUTDIR = _style.OUTDIR

apply_style = _style.apply_style
ccolor = _style.ccolor
cedge = _style.cedge
legend_above = _style.legend_above
panel = _style.panel
preliminary_flag = _style.preliminary_flag
mark_preliminary = _style.mark_preliminary
save = _style.save
boot_stat = _style.boot_stat
boot_ratio = _style.boot_ratio

__all__ = [
    "os",
    "np",
    "matplotlib",
    "mpl",
    "plt",
    "OI",
    "CONSTRUCT_COLOR",
    "CONSTRUCT_EDGE",
    "CONS_ORDER",
    "CONSTRUCT_FULL",
    "HUMAN",
    "LLM",
    "MM",
    "W1",
    "W15",
    "W2",
    "OUTDIR",
    "apply_style",
    "ccolor",
    "cedge",
    "legend_above",
    "panel",
    "preliminary_flag",
    "mark_preliminary",
    "save",
    "boot_stat",
    "boot_ratio",
]
