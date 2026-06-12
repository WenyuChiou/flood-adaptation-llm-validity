"""STRUCTURAL SEM with the AI-unmeasurable SC construct DROPPED (decision, 2026-06-10).

WHY (verified from raw data, NOT a conflation): the AI answers the social-capital (SC)
items with a uniformly positive, near-constant value (~4 for almost every household;
one item SD as low as 0.19, alpha 0.46 in NMG). SC therefore has almost no between-
household variance and is not identifiable as a latent factor; forcing it into the SEM
produced spurious standardized estimates (a SC~PA factor correlation pushed to ~0.99 and
structural |std b| up to ~5 -- an optimizer artifact of an under-identified factor, NOT
evidence that SC and PA are the same construct: the OBSERVED SC/PA composite correlation
is only ~0.42, LOWER than the human 0.68).

We therefore DROP SC from the structural model and represent community sentiment by the
reliable place-attachment (PA) factor (alpha ~0.82). Every standardized path then returns
to |b| <= 1 and is directly comparable human vs AI. The r=0.99 / collapse framing is
RETIRED. SC's failure is reported at the measurement level (sec 4.1) as a uniformly-positive
near-constant response, the most-compressed construct (sec 4.2 SD ratio ~0.40).

Outputs (tidy, same format as sem_analysis, so fig_struct_dropsc.py can read it):
  outputs/sem_paths_survey_s.csv   and   outputs/sem_paths_<ai_label>_s.csv
columns: label, group, kind, lval, rval, path, est_std, p_value, n

Usage:  python src/sem_struct_dropsc.py [ai_csv] [ai_label]
  default ai_csv   = outputs/llm_sem_data_fiwg12bD3_itemwise.csv  (run-averaged SEM input)
  default ai_label = fiwg12bD3
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import numpy as np
import pandas as pd
from semopy import Model
import config
from sem_analysis import build_survey_dataset, load_llm_dataset, INSURANCE, GROUP_PREDICTOR

# COMPARISON measurement model = only the AI-RELIABLE latent constructs (PA, TP, CP).
# SC (AI alpha .57) and SP (AI alpha .50) do NOT cohere for the AI, so they are excluded from
# the human-AI STRUCTURAL comparison (their AI failure is the sec-4.1 measurement finding). Both
# sides are fit on this identical reduced model so the path coefficients are apples-to-apples.
ITEMS = {"PA": config.CONSTRUCT_ITEMS["PA"], "TP": config.CONSTRUCT_ITEMS["TP"],
         "CP": config.CONSTRUCT_ITEMS["CP"]}
# COMPARISON model (2026-06-11), fit identically on human + AI for an apples-to-apples test.
# FE DROPPED: flood experience is a SUPPLIED background attribute (answer-blind persona), not a
# latent perception -> sec-5 attribute analysis, not a SEM node. SC DROPPED from the COMPARISON:
# the AI answers SC near-constant (unmeasurable), so BOTH sides are fit WITHOUT SC (the human
# baseline model in Methods keeps SC->{TP,CP,SP}; those human SC paths have no AI counterpart).
# SP is predicted by PA (SP~PA), per the revised human model -- a respecification of the original
# H1-H13 (which had SP~FE / H10 only); FE's removal moved SP's antecedent to the latent factor PA.
STRUCT = [("TP", ["PA"]), ("CP", ["PA"]), (INSURANCE, ["TP", "CP"])]
DISPLAY = [("TP~PA", "place attachment -> TP"), ("CP~PA", "place attachment -> CP"),
           (f"{INSURANCE}~TP", "TP -> FI"), (f"{INSURANCE}~CP", "CP -> FI")]


def desc(pooled):
    lines = [f"{lat} =~ {' + '.join(its)}" for lat, its in ITEMS.items()]
    if pooled:
        lines += [f"PA ~ {GROUP_PREDICTOR}"]
    lines += [f"{lhs} ~ {' + '.join(rhs)}" for lhs, rhs in STRUCT]
    return "\n".join(lines)


def _col(ins, *names):
    for n in names:
        if n in ins.columns:
            return n
    return None


def fit_group(df, label, group, fit_cols, pooled):
    sub = df if group == "POOLED" else df[df["group"] == group]
    sub = sub.dropna(subset=[c for c in fit_cols if c != GROUP_PREDICTOR])
    if len(sub) < 30:
        print(f"  [skip] {label}/{group}: n={len(sub)}<30")
        return []
    m = Model(desc(pooled))
    try:
        m.fit(sub[fit_cols])
    except Exception as e:                                   # noqa: BLE001
        print(f"  [error] {label}/{group} fit failed: {e}")
        return []
    ins = m.inspect(std_est=True)
    sc = _col(ins, "Est. Std", "Estimate Std", "est_std")
    pc = _col(ins, "p-value", "p_value", "p-val")
    rows = []
    for _, r in ins.iterrows():
        kind = ("structural" if r["op"] == "~" else
                "loading" if r["op"] == "=~" else "variance")
        p = pd.to_numeric(r[pc], errors="coerce") if pc else np.nan
        rows.append({"label": label, "group": group, "kind": kind,
                     "lval": r["lval"], "rval": r["rval"],
                     "path": f"{r['lval']}~{r['rval']}",
                     "est_std": pd.to_numeric(r[sc], errors="coerce"),
                     "p_value": float(p) if pd.notna(p) else np.nan, "n": len(sub)})
    struct = [x for x in rows if x["kind"] == "structural" and x["rval"] != GROUP_PREDICTOR]
    mx = max((abs(x["est_std"]) for x in struct if pd.notna(x["est_std"])), default=0)
    print(f"  [{label}/{group}] n={len(sub)}  max|struct std b|={mx:.2f}"
          f"  {'(<=1: estimable)' if mx <= 1.0 else '(OOB!)'}")
    return rows


def run(df, label):
    item_cols = sum(ITEMS.values(), []) + [INSURANCE]
    present = [c for c in item_cols if c in df.columns]
    allrows = []
    for group in ["POOLED", "MG", "NMG"]:
        pooled = group == "POOLED"
        fit_cols = present + ([GROUP_PREDICTOR] if pooled else [])
        allrows += fit_group(df, label, group, fit_cols, pooled)
    out = f"outputs/sem_paths_{label}_s.csv"
    pd.DataFrame(allrows).to_csv(out, index=False)
    print(f"  saved -> {out}")
    return pd.DataFrame(allrows)


def _lookup(d, path, group):
    r = d[(d["path"] == path) & (d["group"] == group) & (d["kind"] == "structural")]
    if not len(r):
        return np.nan, 1.0
    p = r["p_value"].iloc[0]
    return float(r["est_std"].iloc[0]), (float(p) if pd.notna(p) else 1.0)


def _star(p):
    return "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ""


def tables(H, A):
    def cell(d, path, g):
        b, p = _lookup(d, path, g)
        return "n/a" if np.isnan(b) else f"{b:+.2f}{_star(p)}"

    print("\nTABLE (sec 4.3 structure, SC dropped): decision-path concordance, human vs AI.")
    print("SC omitted (AI cannot measure it; near-constant answers). Community = place attachment.")
    print(" %-28s %-12s %-12s" % ("path", "Human (POOLED)", "AI (POOLED)"))
    for path, lab in DISPLAY:
        print(" %-28s %-12s %-12s" % (lab, cell(H, path, "POOLED"), cell(A, path, "POOLED")))

    print("\nTABLE (sec 4.4 within-group structure, SC dropped): per-group paths, human vs AI.")
    print(" %-28s %-18s %-18s" % ("path", "MG  Human / AI", "NMG  Human / AI"))
    for path, lab in DISPLAY:
        mg = f"{cell(H, path, 'MG')} / {cell(A, path, 'MG')}"
        nmg = f"{cell(H, path, 'NMG')} / {cell(A, path, 'NMG')}"
        print(" %-28s %-18s %-18s" % (lab, mg, nmg))
    print("  Note: SC and SP are EXCLUDED from the structural comparison -- the AI cannot")
    print("  coherently measure them (AI alpha SC .57 / SP .50; near-constant / single-indicator),")
    print("  reported at sec 4.1. The comparison is restricted to the AI-reliable constructs")
    print("  (PA, TP, CP) + observed FI so human and AI paths are apples-to-apples. Humans")
    print("  measure all constructs well; the full human model is the Methods theoretical baseline.")


def main():
    ai_csv = sys.argv[1] if len(sys.argv) > 1 else "outputs/llm_sem_data_fiwg12bD3_itemwise.csv"
    ai_label = sys.argv[2] if len(sys.argv) > 2 else "fiwg12bD3"
    print("=== HUMAN (survey) SC-dropped fit ===")
    H = run(build_survey_dataset(grouping="mgnmg"), "survey")
    print(f"=== AI ({ai_label}) SC-dropped fit ===")
    A = run(load_llm_dataset(ai_csv), ai_label)
    tables(H, A)


if __name__ == "__main__":
    main()
