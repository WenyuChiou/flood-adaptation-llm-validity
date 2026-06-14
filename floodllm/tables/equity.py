"""T4.4 within-group spread and structure table."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd

from floodllm.analysis.stats_providers import MODEL_DISPLAY, compute_equity_runs
from floodllm.paths import ROOT




def star(p_value):
    return "***" if p_value < .001 else "**" if p_value < .01 else "*" if p_value < .05 else ""


def _fmt_beta(value, p_value):
    return "n/a" if pd.isna(value) else f"{value:+.2f}{star(p_value)}"


def render(arm="nothink", model="figure3"):
    # AI side = MEDIAN across the N complete runs (not run-averaged); spread shows the [min,max]
    # run range; per-path structure run range lives in structural_betas_by_group.csv.
    stats = compute_equity_runs(arm, model)
    name = stats["model_name"].iloc[0]
    n_runs = int(stats["n_runs"].iloc[0])
    spread = stats[stats["section"] == "spread"]
    structure = stats[stats["section"] == "structure"]
    ordered = (structure[["path_key", "path_label", "path_num"]]
               .drop_duplicates().sort_values("path_num"))   # 9 (figure3) or 12 (fe)
    by_group = {
        group: {
            row.path_key: (row.human_beta, row.human_p, row.ai_beta, row.ai_p)
            for row in structure[structure["group"] == group].itertuples(index=False)
        }
        for group in ["MG", "NMG"]
    }

    out = io.StringIO()
    print(f"TABLE A (sec 4.4 within-group SPREAD): SD ratio AI/human per construct ({name}); "
          f"AI = median of {n_runs} runs, [.,.] = min-max across runs (not run-averaged).", file=out)
    print("ratio < ~0.9 = AI compresses within-group household-to-household variation.", file=out)
    # wide: one row per construct; MG | NMG columns, each = SD ratio [run range]
    print("%-28s %-24s %-24s" % ("", "------ MG (n=148) ------", "----- NMG (n=789) -----"), file=out)
    print("%-28s %-24s %-24s" % ("construct", "SD ratio [run range]", "SD ratio [run range]"), file=out)
    by_gc = {(r.group, r.construct): r for r in spread.itertuples(index=False)}
    order = list(dict.fromkeys((r.construct, r.construct_label) for r in spread.itertuples(index=False)))
    for construct, clabel in order:
        def cell(group, _c=construct):
            r = by_gc.get((group, _c))
            return "—" if r is None else f"{r.sd_ratio:.2f} [{r.sd_ratio_min:.2f}, {r.sd_ratio_max:.2f}]"
        print("%-28s %-24s %-24s" % (f"{clabel} ({construct})", cell("MG"), cell("NMG")), file=out)

    print(f"\nTABLE B (sec 4.4 within-group STRUCTURE): per-group standardized beta, human / AI "
          f"({name}, {MODEL_DISPLAY.get(model, model)} model); AI = median of {n_runs} runs.", file=out)
    print("significance: *** p<.001  ** p<.01  * p<.05  (blank = n.s.); "
          "per-path run range is in structural_betas_by_group.csv. MG (n=148) is power-limited.", file=out)
    print(" #  %-26s %-22s %-22s" % ("path", "MG  H / AI", "NMG  H / AI"), file=out)
    for prow in ordered.itertuples(index=False):
        key, label, path_num = prow.path_key, prow.path_label, int(prow.path_num)

        def pair(group, _key=key):   # _key binds the loop var explicitly (closure-safe)
            human_beta, human_p, ai_beta, ai_p = by_group[group].get(_key, (np.nan, 1, np.nan, 1))
            return f"{_fmt_beta(human_beta, human_p)} / {_fmt_beta(ai_beta, ai_p)}"

        print(" %2d %-26s %-22s %-22s"
              % (path_num, label, pair("MG"), pair("NMG")), file=out)
    return out.getvalue()


def main(arm="nothink", model="figure3"):
    text = render(arm, model)
    out = ROOT / "outputs" / model / "paper_tables" / "T4.4_equity.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"saved -> {out.relative_to(ROOT).as_posix()}")
    return out


__all__ = ["main", "render", "star"]
