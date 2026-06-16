"""Measurement reliability helpers shared by tables, scripts, and figures."""

import json

import numpy as np
import pandas as pd

from floodllm import config, paths

CONS = ["SC", "PA", "TP", "CP", "SP"]
FULL = {
    "SC": "social capital",
    "PA": "place attachment",
    "TP": "threat perception",
    "CP": "coping perception",
    "SP": "stakeholder perception",
}
ITEMS = {c: config.CONSTRUCT_ITEMS[c] for c in CONS}
ALL_ITEMS = [i for c in CONS for i in ITEMS[c]]
AI_CP = paths.ARMS["nothink"]["checkpoint"]  # score-only; single source of truth (data/ canonical, outputs/ fallback)


def cronbach(M):
    M = np.asarray(M, float)
    if M.ndim != 2 or M.shape[0] < 5 or M.shape[1] < 2:
        return np.nan
    k = M.shape[1]
    iv = M.var(axis=0, ddof=1).sum()
    tv = M.sum(axis=1).var(ddof=1)
    return np.nan if tv == 0 else (k / (k - 1)) * (1 - iv / tv)


def _all_items(cons=CONS, items_by_con=ITEMS):
    return [i for c in cons for i in items_by_con[c]]


def cfa_cr_ave(df, cons=CONS, items_by_con=ITEMS, clip=True):
    # clip=True (default) bounds standardized loadings to (-0.999, 0.999) before CR/AVE
    # -- the Table-1 / reliability_table behavior, needed for the over-consistent AI loadings.
    # human_reliability passes clip=False to preserve its prior (unclipped) reference numbers
    # for the AMOS cross-check (human loadings are well-behaved; this only matters if a
    # subgroup loading sits in (0.999, 1.0)).
    from semopy import Model

    cols = [c for c in _all_items(cons, items_by_con) if c in df.columns]
    sub = df[cols].apply(pd.to_numeric, errors="coerce").dropna()
    desc = "\n".join(f"{c} =~ {' + '.join([i for i in items_by_con[c] if i in cols])}" for c in cons)
    m = Model(desc)
    m.fit(sub)
    ins = m.inspect(std_est=True)
    scol = next((c for c in ["Est. Std", "Estimate Std", "est_std"] if c in ins.columns), None)
    load = ins[ins["op"] == "~"]
    out = {}
    for c in cons:
        sel = load[(load["rval"] == c) | (load["lval"] == c)]
        lam = pd.to_numeric(sel[scol], errors="coerce").dropna().values
        if clip:
            lam = np.clip(lam, -0.999, 0.999)
        if len(lam) == 0:
            out[c] = (np.nan, np.nan)
            continue
        sl, s2, err = lam.sum(), (lam ** 2).sum(), (1 - lam ** 2).sum()
        out[c] = (sl ** 2 / (sl ** 2 + err), s2 / len(lam))
    return out, len(sub)


def htmt(df, cons=CONS, items_by_con=ITEMS):
    """Heterotrait-monotrait ratio of correlations (Henseler et al. 2015) per construct
    pair, from item Pearson correlations. Discriminant validity holds when HTMT < .85:
    HTMT_ij = mean(cross-construct item r) / sqrt(mean within-i item r * mean within-j item r)."""
    import itertools
    items = {c: [i for i in items_by_con[c] if i in df.columns] for c in cons}
    cols = [i for c in cons for i in items[c]]
    X = df[cols].apply(pd.to_numeric, errors="coerce").dropna()
    C = X.corr().values
    idx = {col: k for k, col in enumerate(X.columns)}
    mono = {c: (float(np.mean([C[idx[a], idx[b]] for a, b in itertools.combinations(items[c], 2)]))
                if len(items[c]) > 1 else np.nan) for c in cons}
    out = {}
    for c, d in itertools.combinations(cons, 2):
        denom = mono[c] * mono[d]
        hetero = float(np.mean([C[idx[a], idx[b]] for a in items[c] for b in items[d]]))
        out[(c, d)] = hetero / np.sqrt(denom) if denom > 0 else np.nan
    return out


def max_htmt(df, cons=CONS, items_by_con=ITEMS):
    """(pair, signed value) with the largest |HTMT|; the discriminant-validity headline."""
    h = htmt(df, cons, items_by_con)
    pair, val = max(h.items(), key=lambda kv: abs(kv[1]))
    return pair, val, h


def alpha_for_construct(df, construct, items_by_con=ITEMS):
    cols = [i for i in items_by_con[construct] if i in df.columns]
    return cronbach(df[cols].apply(pd.to_numeric, errors="coerce").dropna().values)


def alpha_by(df, cons=CONS, items_by_con=ITEMS):
    return {c: alpha_for_construct(df, c, items_by_con) for c in cons}


def metrics(df, cons=CONS, items_by_con=ITEMS):
    a = alpha_by(df, cons, items_by_con)
    cra, n = cfa_cr_ave(df, cons, items_by_con)
    return {c: (a[c], cra[c][0], cra[c][1]) for c in cons}, n


def ai_df_run1(path, run_id=1, cons=CONS, items_by_con=ITEMS):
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
            for c in cons:
                got = ratings.get(c, {})
                for col in items_by_con[c]:
                    if col not in got:
                        ok = False
                        break
                    row[col] = float(got[col])
                if not ok:
                    break
            if ok:
                rows.append(row)
    return pd.DataFrame(rows)


def items_run1(cp_path, run_id=1, cons=CONS, items_by_con=ITEMS):
    data = {c: {"ALL": [], "MG": [], "NMG": []} for c in cons}
    with open(cp_path, encoding="utf-8") as f:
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
            g = r.get("group")
            ratings = r.get("ratings", {})
            for c in cons:
                got = ratings.get(c, {})
                cols = items_by_con[c]
                if all(col in got for col in cols):
                    vec = [float(got[col]) for col in cols]
                    data[c]["ALL"].append(vec)
                    if g in ("MG", "NMG"):
                        data[c][g].append(vec)
    return data


__all__ = [
    "AI_CP",
    "ALL_ITEMS",
    "CONS",
    "FULL",
    "ITEMS",
    "ai_df_run1",
    "alpha_by",
    "alpha_for_construct",
    "cfa_cr_ave",
    "cronbach",
    "items_run1",
    "metrics",
]
