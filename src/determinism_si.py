"""SI: how DETERMINISTIC is the AI? (sec 5 mechanism evidence; user chose option A 2026-06-10)

Cross-validated R^2 of each construct COMPOSITE regressed on the SUPPLIED profile attributes
(STRUCT + the 6 demographics), surveyed vs AI -- OLS LINEAR regression, 5-fold CV. The reading is
about DETERMINISM: "how much of the appraisal is a (linear) FUNCTION of the attributes given".
The contrast is method-independent (OLS, ridge, and random forest all give human ~0 vs AI ~0.7,
2026-06-10), so linear regression is reported as the familiar, interpretable choice.

METHOD PRECEDENT (verified 2026-06-10, arXiv 2402.10811): regressing a response on persona /
demographic attributes and reading the variance explained (R^2) is the lens of Hu & Collier
2024, "Quantifying the Persona Effect in LLM Simulations" (ACL 2024.acl-long.554). They fit a
mixed-effect regression annotation ~ persona + (1|text_id) and report the MARGINAL R^2 on HUMAN
annotations, finding persona variables explain only 1.4-10.6% of the variance. We EXTEND that
lens: compute the same R^2 for BOTH the surveyed and the AI-generated households and CONTRAST
them. The surveyed R^2 ~ 0 here reproduces their <10% finding; the AI R^2 ~ 0.7 (the determinism)
is the new, contrasting result they did not test (they ran the human side only). Our instantiation
uses OLS with 5-fold CV (out-of-sample) rather than a mixed-effect marginal R^2, because each
household contributes ONE construct composite (no repeated-annotator / text_id structure).

  R2_AI  high  AND  R2_human ~ 0   ==>  the AI reduces psychological appraisal to an attribute
  LOOKUP, while real households' appraisals are NOT a function of those attributes -- so the AI
  manufactures a determinism real respondents do not have. This is the Discussion-level mechanism
  behind the level bias (sec 4.2) and the manufactured/reversed paths (sec 4.3).

FRAMING GUARD (do NOT violate): report this as "the attitude is/ isn't a FUNCTION of the supplied
attributes" (determinism). NEVER phrase it as "attributes cannot predict attitudes" -- that
over-generalises and self-scoops future attribute-based simulation work. The human ~0 is the
estimability ceiling for THIS instrument, not a claim that attitudes are unpredictable in general.

The R2 is read alongside each AI construct's reliability (alpha): a high R2 on a low-reliability
construct (institutional trust) reflects a noisy target, so do not over-read it.

Usage:  python src/determinism_si.py [TAG]   (default fiwg12b; single-run for an honest target)
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, "src")
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import numpy as np, pandas as pd
import config
import run_elicitation as RE
from sem_analysis import build_survey_dataset
import feature_ceiling as FC
from sklearn.linear_model import LinearRegression

CONS = ["SC", "PA", "TP", "CP", "SP"]
NM = {"SC": "social capital", "PA": "place attachment", "TP": "threat appraisal",
      "CP": "coping appraisal", "SP": "institutional trust"}
NAME = {"fiwg12b": "gemma4:12b", "fiwg12bD3": "gemma4:12b+demo", "fiwllama": "llama3.1:8b",
        "fiwe4b": "gemma4:e4b", "fiwolmo": "olmo2:7b", "fiwq38": "qwen3:8b", "fiwq35": "qwen3.5:4b"}
TAG = sys.argv[1] if len(sys.argv) > 1 else "fiwg12b"


def _csv_for(tag):
    for p in (f"outputs/llm_sem_data_{tag}_itemwise.csv",
              f"outputs/itemwise_full/llm_sem_data_{tag}_itemwise.csv"):
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"no itemwise CSV for {tag}")


def alpha(df, c):
    its = [i for i in config.CONSTRUCT_ITEMS[c] if i in df.columns]
    X = df[its].apply(pd.to_numeric, errors="coerce").dropna()
    k = X.shape[1]
    if k < 2 or X.shape[0] < 3:
        return float("nan")
    iv = X.var(0, ddof=1).sum(); tv = X.sum(1).var(ddof=1)
    return (k / (k - 1)) * (1 - iv / tv) if tv else float("nan")


def main():
    raw = RE.load_survey().reset_index(drop=True)
    model = build_survey_dataset(grouping="mgnmg").reset_index(drop=True)
    assert len(raw) == len(model), f"row-count mismatch raw={len(raw)} model={len(model)} -- alignment unsafe"
    raw["group"] = model["group"].values
    raw["profile_id"] = raw.groupby("group").cumcount()
    A = pd.read_csv(_csv_for(TAG))
    A["profile_id"] = pd.to_numeric(A["profile_id"], errors="coerce").astype(int)
    # Alignment assumes a FULL, unsampled run (profile_id == within-group row index). For a
    # capped / sampled run profile_id maps to a sampled source row, not cumcount -> AI would be
    # paired to the wrong human. Guard: each group's AI profile_ids must be the contiguous 0..n-1.
    for g, sub in raw.groupby("group"):
        ai_ids = set(A[A["group"] == g]["profile_id"])
        if ai_ids and ai_ids != set(range(len(sub))):
            print(f"[WARN] {g}: AI profile_ids are not the contiguous full-run set "
                  f"-> (group, profile_id)->attribute alignment may be WRONG (capped/sampled run?).")
    # Q12 generations-at-address is NOT supplied to the model (DESIGN_LOCKED sec 3); exclude it so
    # R2 is strictly "how much of the attitude is a function of the SUPPLIED attributes".
    demo_supplied = [c for c in FC.DEMO_COLS if c != "Q12"]
    X = FC.design(raw, FC.STRUCT_COLS + demo_supplied)
    lm = lambda: LinearRegression()

    print(f"\nSI -- DETERMINISM: construct score as a function of supplied attributes ({NAME.get(TAG, TAG)})")
    print("5-fold CV R^2, OLS linear regression, %d profile-attribute dummies, n=%d." % (X.shape[1], len(raw)))
    print("%-20s %10s %10s %8s   %s" % ("construct", "R2_surv", "R2_AI", "gap", "AI alpha (context)"))
    for c in CONS:
        yh = FC.composite(raw, c)
        A2 = A[["group", "profile_id"]].copy(); A2["ai"] = FC.composite(A, c).values
        ya = raw[["group", "profile_id"]].merge(A2, on=["group", "profile_id"], how="left")["ai"]
        rh = FC.cv_r2(X, yh, lm()); ra = FC.cv_r2(X, ya, lm())
        note = "  <- low reliability, noisy target" if alpha(A, c) < 0.60 else ""
        print("%-20s %+10.3f %+10.3f %+8.3f   %.2f%s" % (NM[c], rh, ra, ra - rh, alpha(A, c), note))
    print("\nReading: R2_AI high while R2_surv ~ 0  =>  the AI reduces appraisal to an attribute")
    print("FUNCTION; real households' appraisals are not such a function (this instrument's ceiling).")
    print("Frame as DETERMINISM, never as 'attributes cannot predict attitudes'.")


if __name__ == "__main__":
    main()
