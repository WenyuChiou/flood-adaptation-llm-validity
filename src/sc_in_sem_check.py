"""SC-in-SEM stability check (decides sec 4.3 path count under score-only).

Question: SC recovers in RELIABILITY under score-only (alpha .78) but stays
near-constant (composite SD 0.20). Does forcing the near-zero-variance SC back into
the SEM still blow up (SC~PA standardized correlation -> ~1, standardized structural
|b| > 1, Heywood loadings)? Fit three nested models on human (reference) and AI
(score-only) and report stability diagnostics.

Run:  python src/sc_in_sem_check.py
"""
import os, sys
sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import numpy as np
import pandas as pd
from semopy import Model
import config
from sem_analysis import build_survey_dataset, load_llm_dataset, INSURANCE

AI_CSV = "outputs/llm_sem_data_fiwg12bD3_itemwise_nothink.csv"   # score-only, run-averaged SEM input
FI = INSURANCE
M = {c: config.CONSTRUCT_ITEMS[c] for c in ["SC", "PA", "TP", "CP", "SP"]}


def meas(cons):
    return "\n".join(f"{c} =~ {' + '.join(M[c])}" for c in cons)


MODELS = {
    "FULL (with SC, SP)": meas(["SC", "PA", "TP", "CP", "SP"]) + f"""
TP ~ SC + PA
CP ~ SC + PA
SP ~ SC + PA
{FI} ~ TP + CP + SP""",
    "drop SC (keep SP)": meas(["PA", "TP", "CP", "SP"]) + f"""
TP ~ PA
CP ~ PA
SP ~ PA
{FI} ~ TP + CP + SP""",
    "drop SC + SP (4-path)": meas(["PA", "TP", "CP"]) + f"""
TP ~ PA
CP ~ PA
{FI} ~ TP + CP""",
}


def diagnose(desc, df, items):
    sub = df.dropna(subset=[c for c in items if c in df.columns])
    try:
        m = Model(desc)
        m.fit(sub[[c for c in items if c in df.columns]])
        ins = m.inspect(std_est=True)
    except Exception as e:                                       # noqa: BLE001
        return f"FIT FAILED: {e}"
    sc = next((c for c in ["Est. Std", "Estimate Std", "est_std"] if c in ins.columns), None)
    ins["_std"] = pd.to_numeric(ins[sc], errors="coerce")
    struct = ins[(ins["op"] == "~")]
    # measurement loadings appear as op '~' too (item ~ factor); structural = both sides latent
    LAT = {"SC", "PA", "TP", "CP", "SP", FI}
    struct_only = struct[struct["lval"].isin(LAT) & struct["rval"].isin(LAT)]
    load = struct[~(struct["lval"].isin(LAT) & struct["rval"].isin(LAT))]
    maxb = struct_only["_std"].abs().max()
    maxload = load["_std"].abs().max()
    cov = ins[(ins["op"] == "~~") & (ins["lval"] != ins["rval"])]
    scpa = cov[((cov["lval"] == "SC") & (cov["rval"] == "PA")) |
               ((cov["lval"] == "PA") & (cov["rval"] == "SC"))]["_std"]
    scpa = float(scpa.iloc[0]) if len(scpa) else np.nan
    var = ins[(ins["op"] == "~~") & (ins["lval"] == ins["rval"])]
    minvar = pd.to_numeric(var["Estimate"], errors="coerce").min()
    oob = (maxb > 1.0) or (maxload > 1.05) or (abs(scpa) > 0.95 if not np.isnan(scpa) else False) or (minvar < -1e-6)
    return ("OOB/HEYWOOD" if oob else "clean ") + \
        f"| max|struct b|={maxb:.2f}  max|loading|={maxload:.2f}  " + \
        (f"SC~PA r={scpa:+.2f}  " if not np.isnan(scpa) else "SC~PA n/a   ") + \
        f"min var={minvar:.3f}  n={len(sub)}"


def main():
    H = build_survey_dataset(grouping="mgnmg")
    A = load_llm_dataset(AI_CSV)
    print(f"AI score-only SEM input: {AI_CSV}\n")
    for name, desc in MODELS.items():
        items = sum([M[c] for c in ["SC", "PA", "TP", "CP", "SP"] if f"{c} =~" in desc], []) + [FI]
        print(f"### {name}")
        print(f"  HUMAN : {diagnose(desc, H, items)}")
        print(f"  AI(so): {diagnose(desc, A, items)}")
        print()
    print("OOB flag if: max|struct std b|>1.0, max|loading|>1.05, |SC~PA|>0.95, or negative variance.")


if __name__ == "__main__":
    main()
