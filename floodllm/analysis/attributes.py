"""Feature-predictability ceiling: can a household's SUPPLIED profile attributes
predict each PMT/PADM construct at all? 5-fold cross-validated R^2 of each HUMAN
construct composite regressed on the persona features (one-hot). Read-only; human
data only (no LLM).

Two feature sets, side by side, to settle the reviewer concern that the original
ceiling omitted the strongest demographic predictors:
  STRUCT = the original persona set (income, housing, employment, vehicle, tenure,
           dwelling, construction, SFHA, household size, dependents, disability,
           years, flood history).
  +DEMO  = STRUCT plus the 7 added demographics (age Q36, education Q37, race Q38,
           gender Q35, English Q40, generations Q12, occupation Q42).

If +DEMO R^2 stays ~0 (esp. for CP/SP), the "attributes under-determine attitudes"
ceiling holds and is STRONGER (it survives age+education). If it jumps, the omission
mattered and the headline numbers must be recomputed on the demographic-rich persona.

Caveat: STRUCT_COLS and DEMO_COLS are hardcoded Qualtrics Q-lists. They are the
documented exception to construct-registry derivation and require a manual update if
the survey instrument changes.
"""
import sys
import numpy as np, pandas as pd
from floodllm import config
from floodllm import personas as RE
from sklearn.model_selection import KFold, cross_val_score
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor

CONS = ["SC", "PA", "TP", "CP", "SP"]
STRUCT_COLS = ["Q43", "Q41", "Q39", "Q8", "Q5", "Q4", "Q6", "Q7", "Q10",
               "Q13_1", "Q13_2", "Q13_3", "Q9", "Q11", "Q14", "Q15", "Q16", "Q17"]
DEMO_COLS = ["Q36", "Q37", "Q38", "Q35", "Q40", "Q12", "Q42"]
SEED = 0


def _ensure_utf8_stdout():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def composite(df, c):
    its = [i for i in config.CONSTRUCT_ITEMS[c] if i in df.columns]
    return pd.to_numeric(df[its].apply(pd.to_numeric, errors="coerce").mean(axis=1), errors="coerce")


def design(df, cols):
    """One-hot the categorical codes (missing -> its own indicator)."""
    sub = df[cols].astype("string")
    return pd.get_dummies(sub, dummy_na=True).astype(float)


def cv_r2(X, y, model):
    m = y.notna().values
    Xv, yv = X.loc[m].values, y.loc[m].values
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    return float(np.mean(cross_val_score(model, Xv, yv, cv=kf, scoring="r2")))


def main(arm="nothink"):
    _ensure_utf8_stdout()
    df = RE.load_survey()                       # 937 rows, label row dropped
    print(f"n = {len(df)} households")
    Xs = design(df, STRUCT_COLS)
    Xf = design(df, STRUCT_COLS + DEMO_COLS)
    print(f"features: STRUCT={Xs.shape[1]} dummies | +DEMO={Xf.shape[1]} dummies\n")
    ridge = lambda: Ridge(alpha=1.0)
    rf = lambda: RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1)

    print("                STRUCT-only            +DEMOGRAPHICS")
    print("construct    Ridge_R2   RF_R2        Ridge_R2   RF_R2     delta(RF)")
    for c in CONS:
        y = composite(df, c)
        sr, sf = cv_r2(Xs, y, ridge()), cv_r2(Xs, y, rf())
        fr, ff = cv_r2(Xf, y, ridge()), cv_r2(Xf, y, rf())
        print("%-4s        %+.3f     %+.3f        %+.3f     %+.3f     %+.3f"
              % (c, sr, sf, fr, ff, ff - sf))
    print("\n(R^2 ~ 0 => attributes do not predict the construct; negative = worse than mean.)")


if __name__ == "__main__":
    main()
