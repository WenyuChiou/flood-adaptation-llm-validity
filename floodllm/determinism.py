"""Make numeric output reproducible across processes.

semopy's estimates are not stable from one process to the next: the same code on the same data
gives standardised loadings, CR and AVE that differ in the third decimal, and structural betas that
differ by up to ~1e-3 — enough to flip a reported 2-decimal value. Rebuilding a committed SI table
therefore produced a spurious diff every time, which trains a reader to ignore diffs in exactly the
files where a real change matters most.

Diagnosed by elimination (2026-08-13/14), each hypothesis tested by rebuilding four times:

    pinning OPENBLAS/OMP/MKL threads to 1   -> still 3 distinct results   (not BLAS threading)
    seeding numpy and random before fitting -> still 4 distinct results   (semopy draws no randomness)
    PYTHONHASHSEED=0                        -> 4 identical results        (this is it)

The cause is Python's per-process hash randomisation: it changes set/dict iteration order, which
changes the ORDER semopy assembles its free parameters in, which changes the optimiser's path, which
lands on a slightly different point of a flat likelihood surface. Nothing here is a semopy bug —
the fits are all converged, they are just different converged points.

PYTHONHASHSEED cannot be set from inside a running interpreter -- it is read before any user code
executes -- so it has to come from the environment. Re-execing to apply it was tried and rejected:
it cannot faithfully reconstruct a `python -c` or `python -m` invocation and segfaulted on exit. So
this WARNS instead, loudly and with the exact command, and lets the caller decide.

    PYTHONHASHSEED=0 python -m paper.build_si_tables
    PYTHONHASHSEED=0 python scripts/rebuild_survey_results.py
"""
import os
import sys

_WARNED = False


def require_deterministic_hashing(strict=False):
    """Warn (or raise, with strict=True) when PYTHONHASHSEED is not pinned.

    Call it at the top of anything that WRITES numeric artefacts. Returns True when the run is
    reproducible, False when it is not -- so a caller can label its own output honestly."""
    global _WARNED
    if os.environ.get("PYTHONHASHSEED") == "0":
        return True
    msg = ("PYTHONHASHSEED is not pinned. semopy's estimates depend on hash-dependent parameter "
           "ordering, so the numbers written by this run will differ in the third decimal from "
           "another run of the same code on the same data, and committing them produces a "
           "spurious diff every time. Re-run as: "
           f"    PYTHONHASHSEED=0 python {' '.join(sys.argv) or '<entry point>'}")
    if strict:
        raise RuntimeError(msg)
    if not _WARNED:
        _WARNED = True
        print(f"[determinism] {msg}", file=sys.stderr)
    return False
