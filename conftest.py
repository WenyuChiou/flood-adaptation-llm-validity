"""pytest path bootstrap (post-2026-06-02 src/ move).

Analysis scripts moved into src/; the experiment trio (config.py,
run_elicitation.py, llm_backends.py) stays at the repo root for the running
full-sample. This makes BOTH importable from the test suite.
"""
import os
import sys

_ROOT = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(_ROOT, "src"), _ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)
