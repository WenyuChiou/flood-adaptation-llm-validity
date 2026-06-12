"""Table 1 (sec 4.1): measurement reliability, human survey vs AI-generated household
(MAIN TEXT = score-only elicitation). Per construct: Cronbach alpha + composite
reliability (CR) + average variance extracted (AVE), Full sample. CR/AVE from a joint
5-factor CFA (semopy, standardized loadings); alpha single-run (design lock). The AI
side reads run_id=1 of the score-only checkpoint.

Run:  python src/reliability_table.py
"""
import os, sys, json
sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import numpy as np
import pandas as pd
from semopy import Model
import config
from sem_analysis import build_survey_dataset

CONS = ["SC", "PA", "TP", "CP", "SP"]
FULL = {"SC": "social capital", "PA": "place attachment", "TP": "threat perception",
        "CP": "coping perception", "SP": "stakeholder perception"}
ITEMS = {c: config.CONSTRUCT_ITEMS[c] for c in CONS}
ALL_ITEMS = [i for c in CONS for i in ITEMS[c]]
AI_CP = "outputs/llm_checkpoint_fiwg12bD3_itemwise_nothink.jsonl"   # score-only


def cronbach(M):
    M = np.asarray(M, float)
    if M.ndim != 2 or M.shape[0] < 5 or M.shape[1] < 2:
        return np.nan
    k = M.shape[1]
    iv = M.var(axis=0, ddof=1).sum()
    tv = M.sum(axis=1).var(ddof=1)
    return np.nan if tv == 0 else (k / (k - 1)) * (1 - iv / tv)


def cfa_cr_ave(df):
    cols = [c for c in ALL_ITEMS if c in df.columns]
    sub = df[cols].apply(pd.to_numeric, errors="coerce").dropna()
    desc = "\n".join(f"{c} =~ {' + '.join([i for i in ITEMS[c] if i in cols])}" for c in CONS)
    m = Model(desc)
    m.fit(sub)
    ins = m.inspect(std_est=True)
    scol = next((c for c in ["Est. Std", "Estimate Std", "est_std"] if c in ins.columns), None)
    load = ins[ins["op"] == "~"]
    out = {}
    for c in CONS:
        sel = load[(load["rval"] == c) | (load["lval"] == c)]
        lam = pd.to_numeric(sel[scol], errors="coerce").dropna().values
        lam = np.clip(lam, -0.999, 0.999)
        if len(lam) == 0:
            out[c] = (np.nan, np.nan)
            continue
        sl, s2, err = lam.sum(), (lam ** 2).sum(), (1 - lam ** 2).sum()
        out[c] = (sl ** 2 / (sl ** 2 + err), s2 / len(lam))
    return out, len(sub)


def alpha_by(df):
    return {c: cronbach(df[[i for i in ITEMS[c] if i in df.columns]]
                        .apply(pd.to_numeric, errors="coerce").dropna().values) for c in CONS}


def metrics(df):
    a = alpha_by(df)
    cra, n = cfa_cr_ave(df)
    return {c: (a[c], cra[c][0], cra[c][1]) for c in CONS}, n


def ai_df_run1(path, run_id=1):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("run_id") != run_id:
                continue
            ratings = r.get("ratings", {})
            row, ok = {"group": r.get("group")}, True
            for c in CONS:
                got = ratings.get(c, {})
                for col in ITEMS[c]:
                    if col not in got:
                        ok = False
                        break
                    row[col] = float(got[col])
                if not ok:
                    break
            if ok:
                rows.append(row)
    return pd.DataFrame(rows)


def main():
    H = build_survey_dataset(grouping="mgnmg")
    A = ai_df_run1(AI_CP)
    hm, hn = metrics(H)
    am, an = metrics(A)

    def fl(v, thr):
        return f"{v:.2f}" if v >= thr else f"{v:.2f}*"

    print(f"TABLE 1  Measurement reliability, human survey (n={hn}) vs "
          f"AI-generated household, score-only (n={an}).")
    print(f"{'construct':<24}{'a_H':>6}{'CR_H':>6}{'AVE_H':>7}   {'a_AI':>6}{'CR_AI':>6}{'AVE_AI':>7}")
    for c in CONS:
        aH, crH, avH = hm[c]
        aA, crA, avA = am[c]
        print(f"{FULL[c]:<24}{fl(aH,.60):>6}{fl(crH,.60):>6}{fl(avH,.50):>7}   "
              f"{fl(aA,.60):>6}{fl(crA,.60):>6}{fl(avA,.50):>7}")
    print("\n* = below threshold (alpha & CR < .60; AVE < .50).")
    print("alpha single-run (design lock); CR/AVE from joint 5-factor CFA (standardized loadings).")


if __name__ == "__main__":
    main()
