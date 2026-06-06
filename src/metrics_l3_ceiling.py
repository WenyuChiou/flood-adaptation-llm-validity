"""L3 (person-level fidelity) + reliability-adjusted ceiling.

Pairs each AI respondent with its real household by REPLAYING run_elicitation's
load_survey + build_profiles with the same seed / cap / group order, recovering
each profile's source_row. Exact for both the pilot (cap=N) and the full 1-to-1
run (cap=None). Per construct it reports:
  - ICC(A,1): two-way random, absolute-agreement, single measures (human vs AI
    as two raters of the same household) — the standard rebuttal to "the means match".
  - Pearson r and MAE (household by household).
  - reliability-adjusted ceiling = sqrt(alpha_human * alpha_AI) (Spearman
    disattenuation); the observed r is expressed as "% of ceiling" so a model is
    not faulted for noise it cannot beat.

Usage:
  python metrics_l3_ceiling.py --llm outputs/llm_sem_data_full-gemma4-e4b.csv         # full run
  python metrics_l3_ceiling.py --llm outputs/llm_runs/t1_roster/llm_sem_data_t1-gemma4-e4b.csv --cap 30   # pilot
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root on sys.path (config / run_elicitation live there)
import argparse
import os

import numpy as np
import pandas as pd

import config
from run_elicitation import load_survey, build_profiles
from cfa_fit import cronbach_alpha

CONS = ["SC", "PA", "TP", "CP", "SP"]


def icc_a1(h, a):
    """ICC(A,1): two-way random, absolute agreement, single measures."""
    M = np.column_stack([h, a]).astype(float)
    n, k = M.shape
    grand = M.mean()
    row, col = M.mean(1), M.mean(0)
    msr = k * ((row - grand) ** 2).sum() / (n - 1)
    msc = n * ((col - grand) ** 2).sum() / (k - 1)
    mse = ((M - row[:, None] - col[None, :] + grand) ** 2).sum() / ((n - 1) * (k - 1))
    den = msr + (k - 1) * mse + (k / n) * (msc - mse)
    return (msr - mse) / den if den else float("nan")


def cscore(df, c):
    items = [i for i in config.CONSTRUCT_ITEMS[c] if i in df.columns]
    return df[items].apply(pd.to_numeric, errors="coerce").mean(axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", required=True)
    ap.add_argument("--cap", type=int, default=None, help="None = full 1-to-1 run; "
                    "for a pilot pass the same --profiles cap used at elicitation")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--label", default=None)
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args()
    lab = a.label or os.path.basename(a.llm).replace("llm_sem_data_", "").replace(".csv", "")

    survey = load_survey()
    rng = np.random.RandomState(a.seed)
    src = {}                                   # (group, profile_id) -> survey source_row
    for g in config.GROUPS:                    # same order run_experiment used
        for p in build_profiles(survey, g, a.cap, rng):
            src[(g, p.profile_id)] = p.source_row

    ai = pd.read_csv(a.llm)
    hsc = {c: cscore(survey, c) for c in CONS}      # indexed by survey source_row
    asc = {c: cscore(ai, c) for c in CONS}          # indexed by ai row position
    ai_keys = list(zip(ai["group"], ai["profile_id"].astype(int)))

    out = []
    def o(s=""):
        try:
            print(s)
        except UnicodeEncodeError:
            print(s.encode("ascii", "replace").decode("ascii"))
        out.append(s)

    npair = sum(1 for k in ai_keys if k in src)
    o(f"=== L3 person-level + reliability-adjusted ceiling - {lab} (cap={a.cap}, seed={a.seed}) ===")
    o(f"  paired households: {npair} / {len(ai_keys)} AI rows")
    if npair < len(ai_keys):
        o(f"  [warn] {len(ai_keys)-npair} AI rows unmatched (profile_id absent from replay -- check cap/seed)")
    o(f"  {'construct':10}{'n':>5}{'ICC':>7}{'r':>7}{'MAE':>7}{'aH':>6}{'aAI':>6}{'ceil':>7}{'%ceil':>7}")
    for c in CONS:
        hv, av = [], []
        for j, k in enumerate(ai_keys):
            if k in src:
                hh, vv = hsc[c].get(src[k]), asc[c].iloc[j]
                if pd.notna(hh) and pd.notna(vv):
                    hv.append(float(hh)); av.append(float(vv))
        if len(hv) < 10:
            o(f"  {c:10}{len(hv):>5}  too few pairs")
            continue
        hv, av = np.array(hv), np.array(av)
        icc = icc_a1(hv, av)
        r = float(np.corrcoef(hv, av)[0, 1])
        mae = float(np.abs(hv - av).mean())
        aH = cronbach_alpha(survey, config.CONSTRUCT_ITEMS[c])
        aA = cronbach_alpha(ai, config.CONSTRUCT_ITEMS[c])
        ceil = float(np.sqrt(aH * aA)) if (aH == aH and aA == aA and aH > 0 and aA > 0) else float("nan")
        pct = (r / ceil * 100) if (ceil == ceil and ceil > 0) else float("nan")
        o(f"  {c:10}{len(hv):>5}{icc:>7.2f}{r:>7.2f}{mae:>7.2f}{aH:>6.2f}{aA:>6.2f}{ceil:>7.2f}{pct:>6.0f}%")

    out_dir = a.out_dir or (os.path.dirname(a.llm) or "outputs")
    path = os.path.join(out_dir, f"l3_ceiling_{lab}.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    o(f"\nsaved -> {path}")


if __name__ == "__main__":
    main()
