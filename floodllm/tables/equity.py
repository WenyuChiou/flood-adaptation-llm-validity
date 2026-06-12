"""T4.4 within-group spread and structure table."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd

from floodllm.analysis.stats_providers import EQUITY_PATHS, compute_equity
from floodllm.paths import ROOT


OUT_PATH = ROOT / "outputs" / "paper_tables" / "T4.4_equity.txt"


def star(p_value):
    return "***" if p_value < .001 else "**" if p_value < .01 else "*" if p_value < .05 else ""


def _fmt_beta(value, p_value):
    return "n/a" if pd.isna(value) else f"{value:+.2f}{star(p_value)}"


def render(arm="nothink"):
    stats = compute_equity(arm)
    name = stats["model_name"].iloc[0]
    spread = stats[stats["section"] == "spread"]
    structure = stats[stats["section"] == "structure"]
    by_group = {
        group: {
            row.path_key: (row.human_beta, row.human_p, row.ai_beta, row.ai_p)
            for row in structure[structure["group"] == group].itertuples(index=False)
        }
        for group in ["MG", "NMG"]
    }

    out = io.StringIO()
    print(f"TABLE A (sec 4.4 within-group SPREAD): SD ratio AI/human per construct ({name}).",
          file=out)
    print("ratio < ~0.9 = AI flattens within-group household-to-household variation.", file=out)
    print("%-4s %-22s %s" % ("grp", "construct", "SD ratio [95% CI]"), file=out)
    for row in spread.itertuples(index=False):
        print("%-4s %-22s %.2f [%.2f, %.2f]"
              % (row.group, row.construct_label.title(), row.sd_ratio,
                 row.sd_ratio_ci_low, row.sd_ratio_ci_high), file=out)

    print(f"\nTABLE B (sec 4.4 within-group STRUCTURE): per-group standardized beta, human / AI ({name}).",
          file=out)
    print("significance: *** p<.001  ** p<.01  * p<.05  "
          "(blank = n.s.) -- the 4 sig states are read here, NOT on the plot.", file=out)
    print(" #  %-26s %-22s %-22s" % ("path", "MG  H / AI", "NMG  H / AI"), file=out)
    for key, label in EQUITY_PATHS:
        def pair(group, _key=key):   # _key binds the loop var explicitly (closure-safe)
            human_beta, human_p, ai_beta, ai_p = by_group[group].get(_key, (np.nan, 1, np.nan, 1))
            return f"{_fmt_beta(human_beta, human_p)} / {_fmt_beta(ai_beta, ai_p)}"

        path_num = int(structure[structure["path_key"] == key]["path_num"].iloc[0])
        print(" %2d %-26s %-22s %-22s"
              % (path_num, label, pair("MG"), pair("NMG")), file=out)
    return out.getvalue()


def main(arm="nothink"):
    text = render(arm)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(text, encoding="utf-8")
    print(f"saved -> {OUT_PATH.relative_to(ROOT).as_posix()}")
    return OUT_PATH


__all__ = ["OUT_PATH", "main", "render", "star"]
