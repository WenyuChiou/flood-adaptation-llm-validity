# =============================================================
# path_hypothesis_check.py
# Per-path hypothesis check (H1-H13) with a FORMAL MG-vs-NMG cross-group
# difference test — the test the rigor audit required, instead of the
# "significant in one group, n.s. in the other" fallacy.
#
#   H1-H3  (Group main effect)  -> read from POOLED; check hypothesised sign.
#   H4-H13 (per-group paths)    -> MG beta vs NMG beta + an independent-samples
#                                  Wald test on the RAW coefficients
#                                  z = (b_MG - b_NMG) / sqrt(SE_MG^2 + SE_NMG^2),
#                                  SE recovered from the reported two-sided p.
#                                  (MG and NMG are disjoint samples, so this is
#                                  a valid between-group difference test.)
#
# Works on any sem_paths_<label>.csv (survey ground truth or an LLM run).
# Usage:  python path_hypothesis_check.py --paths outputs/sem_paths_survey.csv
# =============================================================
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root on sys.path (config / run_elicitation live there)
import argparse

import numpy as np
import pandas as pd
from scipy.stats import norm

import config  # noqa: F401  (keeps construct config importable / consistent)
from sem_analysis import HYPOTHESES, GROUP_PREDICTOR

# Hypothesised directions (Hypothesis.docx). None = "differs between MG and NMG"
# with no a-priori sign claim (H4-H7, H11-H13 are difference hypotheses).
HYP = {
    "H1": ("MG lower social capital", "-"),
    "H2": ("MG lower place attachment", "-"),
    "H3": ("MG more flood experience", "+"),
    "H4": ("SC->TP differs MG/NMG", None),
    "H5": ("SC->CP differs MG/NMG", None),
    "H6": ("PA->TP differs MG/NMG", None),
    "H7": ("PA->CP differs MG/NMG", None),
    "H8": ("FE->TP positive & differs", "+"),
    "H9": ("FE->CP positive & differs", "+"),
    "H10": ("FE->SP positive & differs", "+"),
    "H11": ("TP->INS differs MG/NMG", None),
    "H12": ("CP->INS differs MG/NMG", None),
    "H13": ("SP->INS differs MG/NMG", None),
}


def _se(est_raw, p):
    """Recover a coefficient SE from its estimate and two-sided p-value."""
    if not (np.isfinite(est_raw) and np.isfinite(p)):
        return np.nan
    p = min(max(p, 1e-16), 1 - 1e-9)
    z = norm.ppf(1 - p / 2.0)
    return abs(est_raw) / z if z > 0 else np.nan


# Hypothesised directions for the TENURE parallel (RENTER vs OWNER). H1-H3
# are read from POOLED where the group dummy is repointed to RENTER=1, so a
# negative SC/PA coefficient means renters report LOWER SC/PA than owners.
# H4-H13 are difference hypotheses (no a-priori sign) just as in MG/NMG.
HYP_TENURE = {
    "H1": ("RENTER lower social capital", "-"),
    "H2": ("RENTER lower place attachment", "-"),
    "H3": ("RENTER more flood experience", "+"),
    "H4": ("SC->TP differs R/O", None),
    "H5": ("SC->CP differs R/O", None),
    "H6": ("PA->TP differs R/O", None),
    "H7": ("PA->CP differs R/O", None),
    "H8": ("FE->TP positive & differs", "+"),
    "H9": ("FE->CP positive & differs", "+"),
    "H10": ("FE->SP positive & differs", "+"),
    "H11": ("TP->INS differs R/O", None),
    "H12": ("CP->INS differs R/O", None),
    "H13": ("SP->INS differs R/O", None),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", default="outputs/sem_paths_survey.csv")
    ap.add_argument("--grouping", choices=["mgnmg", "tenure"], default="mgnmg",
                    help="which two groups the sem_paths CSV holds: mgnmg "
                         "(MG/NMG, default) or tenure (RENTER/OWNER).")
    args = ap.parse_args()

    # Parameterise the per-group label pair + hypothesis text by --grouping.
    if args.grouping == "tenure":
        gA, gB, hyp = "RENTER", "OWNER", HYP_TENURE
    else:
        gA, gB, hyp = "MG", "NMG", HYP

    df = pd.read_csv(args.paths)
    df = df[df["kind"] == "structural"]

    def g(group, path, col):
        r = df[(df["group"] == group) & (df["path"] == path)]
        return float(r[col].iloc[0]) if len(r) else np.nan

    sig = lambda p: "sig " if (np.isfinite(p) and p < 0.05) else "n.s."

    print(f"\n=== Per-path hypothesis check — {args.paths} ===")
    print(f"(H1-H3 = POOLED group effect; H4-H13 = {gA} vs {gB} + Wald "
          f"difference test)\n")
    print(f"{'H':4}{'path':13}{'hypothesis':28} result")
    print("-" * 92)
    for h, lhs, rhs in HYPOTHESES:
        path = f"{lhs}~{rhs}"
        htext, hdir = hyp[h]
        if rhs == GROUP_PREDICTOR:                       # H1-H3
            b, p = g("POOLED", path, "est_std"), g("POOLED", path, "p_value")
            verdict = ("OK" if (np.sign(b) == (1 if hdir == "+" else -1))
                       else "MISS") if hdir else "-"
            res = f"POOLED beta={b:+.3f} ({sig(p)})  -> hyp-dir {verdict}"
        else:                                            # H4-H13
            bM, pM = g(gA, path, "est_std"), g(gA, path, "p_value")
            bN, pN = g(gB, path, "est_std"), g(gB, path, "p_value")
            rM, rN = g(gA, path, "est_raw"), g(gB, path, "est_raw")
            seM, seN = _se(rM, pM), _se(rN, pN)
            # Wald difference test uses RAW betas (rM, rN) + recovered SEs;
            # est_std shown below is for display only. Guard on the SE *sum*
            # (not float-truthiness) so a near-zero SE can't pass and yield a
            # spurious astronomically-large z / false-significant p.
            if np.isfinite(seM) and np.isfinite(seN) and (seM + seN) > 1e-9:
                z = (rM - rN) / np.sqrt(seM ** 2 + seN ** 2)
                pdiff = 2 * (1 - norm.cdf(abs(z)))
                difftxt = f"{gA}/{gB} diff p={pdiff:.3f}{'*' if pdiff < 0.05 else ' '}"
            else:
                pdiff, difftxt = np.nan, f"{gA}/{gB} diff p=n/a"
            dirtxt = ""
            if hdir:
                dirtxt = (" dir-OK" if np.sign(bM) == np.sign(bN) ==
                          (1 if hdir == "+" else -1) else " dir-MIXED")
            res = (f"{gA}={bM:+.2f}({sig(pM)}) {gB}={bN:+.2f}({sig(pN)})  "
                   f"{difftxt}{dirtxt}")
        print(f"{h:4}{path:13}{htext:28} {res}")
    print(f"\n* = {gA} and {gB} paths differ at p<0.05 (formal cross-group test).")


if __name__ == "__main__":
    main()
