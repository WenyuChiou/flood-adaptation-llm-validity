"""Field-standard measurement-model validity metrics, human vs AI arm, mirroring
the prior SEM paper SI (Tables S2-S6):
  - Cronbach alpha
  - Spearman-Brown split-half reliability (rsb)  <- the answer key's reliability metric
  - Composite Reliability (CR)
  - Average Variance Extracted (AVE, convergent validity)
  - HTMT discriminant-validity matrix (Henseler et al. 2015; threshold 0.85)

Correlation / PC1-based so it stays robust on AI data that can be near-degenerate
(semopy CFA may not converge on flat AI ratings). Run on the human baseline and on
each model CSV for an apples-to-apples fidelity comparison (same code both arms).

Usage:
  python src/validity_compare.py --data human
  python src/validity_compare.py --data outputs/llm_sem_data_full-llama31-8b.csv --label llama-base
"""
import os, sys, argparse, itertools
_HERE = os.path.dirname(os.path.abspath(__file__))      # .../src
_ROOT = os.path.dirname(_HERE)                           # repo root (config.py lives here)
for _p in (_ROOT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import numpy as np, pandas as pd, config

CONS = ["SC", "PA", "TP", "CP", "SP"]


def load(data, group):
    if data == "human":
        from sem_analysis import build_survey_dataset
        df = build_survey_dataset(grouping="mgnmg")
        gcol = "_group" if "_group" in df.columns else None
    else:
        df = pd.read_csv(data)
        gcol = "group" if "group" in df.columns else None
    if group != "all" and gcol:
        df = df[df[gcol].astype(str).str.upper() == group]
    return df


def items_of(df, c):
    return [i for i in config.CONSTRUCT_ITEMS[c] if i in df.columns]


def cronbach(X):
    X = X.dropna()
    if X.shape[1] < 2 or X.shape[0] < 3:
        return np.nan
    k = X.shape[1]; iv = X.var(0, ddof=1).sum(); tv = X.sum(1).var(ddof=1)
    return np.nan if tv == 0 else (k / (k - 1)) * (1 - iv / tv)


def split_half_sb(X):
    """Spearman-Brown corrected first-half / second-half split-half reliability."""
    X = X.dropna()
    if X.shape[1] < 2 or X.shape[0] < 3:
        return np.nan
    h = X.shape[1] // 2
    a = X.iloc[:, :h].sum(1); b = X.iloc[:, h:].sum(1)
    if a.std() == 0 or b.std() == 0:
        return np.nan
    r = np.corrcoef(a, b)[0, 1]
    return np.nan if (1 + r) == 0 else 2 * r / (1 + r)


def pc1_loadings(X):
    """Standardized loadings = corr(item, first principal component score)."""
    X = X.dropna()
    if X.shape[1] < 2 or X.shape[0] < 3:
        return None
    sd = X.std(ddof=1).replace(0, np.nan)
    Z = ((X - X.mean()) / sd).fillna(0.0)
    R = np.corrcoef(Z.values.T)
    if np.isnan(R).any():
        return None
    w, V = np.linalg.eigh(R)
    score = Z.values @ V[:, -1]
    if score.std() == 0:
        return None
    load = np.array([np.corrcoef(Z.values[:, j], score)[0, 1] for j in range(Z.shape[1])])
    if np.nansum(load) < 0:
        load = -load
    return load


def ave_cr(X):
    L = pc1_loadings(X)
    if L is None or np.isnan(L).any():
        return np.nan, np.nan
    L = np.abs(L)
    ave = float(np.mean(L ** 2))
    s = L.sum()
    cr = float(s ** 2 / (s ** 2 + np.sum(1 - L ** 2)))
    return ave, cr


def htmt_matrix(df):
    items = {c: items_of(df, c) for c in CONS}

    def mono(c):
        it = items[c]
        if len(it) < 2:
            return np.nan
        rs = [abs(df[a].corr(df[b])) for a, b in itertools.combinations(it, 2)]
        return np.nanmean(rs)

    monos = {c: mono(c) for c in CONS}
    out = pd.DataFrame(index=CONS, columns=CONS, dtype=float)
    for i, j in itertools.combinations(CONS, 2):
        het = np.nanmean([abs(df[a].corr(df[b])) for a in items[i] for b in items[j]])
        denom = np.sqrt(monos[i] * monos[j]) if (monos[i] > 0 and monos[j] > 0) else np.nan
        v = het / denom if denom and not np.isnan(denom) else np.nan
        out.loc[i, j] = v; out.loc[j, i] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="'human' or a model CSV path")
    ap.add_argument("--label", default=None)
    ap.add_argument("--group", default="all", help="all | MG | NMG")
    a = ap.parse_args()
    df = load(a.data, a.group)
    label = a.label or a.data
    print(f"\n===== {label}  (group={a.group}, n={len(df)}) =====")
    print(f"{'con':4}{'k':>3}{'alpha':>8}{'rsb':>8}{'CR':>8}{'AVE':>8}   flags")
    for c in CONS:
        it = items_of(df, c)
        if len(it) < 2:
            print(f"{c:4}{len(it):>3}  (insufficient items)"); continue
        X = df[it]
        al = cronbach(X); rsb = split_half_sb(X); ave, cr = ave_cr(X)
        flag = []
        if not np.isnan(rsb) and rsb < 0.60: flag.append("rsb<.60")
        if not np.isnan(ave) and ave < 0.50: flag.append("AVE<.50")
        print(f"{c:4}{len(it):>3}{al:>8.3f}{rsb:>8.3f}{cr:>8.3f}{ave:>8.3f}   {','.join(flag)}")
    print("\nHTMT (discriminant; >0.85 = constructs blur):")
    H = htmt_matrix(df)
    print(H.to_string(float_format=lambda x: f"{x:.3f}" if pd.notna(x) else "  -  "))
    hi = [(i, j, H.loc[i, j]) for i, j in itertools.combinations(CONS, 2) if pd.notna(H.loc[i, j]) and H.loc[i, j] >= 0.85]
    if hi:
        print("  HTMT>=0.85:", ", ".join(f"{i}-{j} {v:.2f}" for i, j, v in hi))


if __name__ == "__main__":
    main()
