"""T4.2 construct level and spread table."""

from __future__ import annotations

import io

from floodllm.analysis.stats_providers import compute_levels_spread
from floodllm.paths import ROOT


OUT_PATH = ROOT / "outputs" / "paper_tables" / "T4.2_levels_spread.txt"


def render(arm="nothink"):
    stats = compute_levels_spread(arm)
    name = stats["model_name"].iloc[0]
    human_n = int(stats["human_n"].iloc[0])
    ai_n = int(stats["ai_n"].iloc[0])
    out = io.StringIO()
    print(f"Table: levels + spread, human vs AI ({name}); n={human_n} / {ai_n}", file=out)
    print("construct               human mean(SD)   AI mean(SD)     Cohen_d   SD ratio [95% CI]   coheres",
          file=out)
    for row in stats.itertuples(index=False):
        print("%-22s  %.2f (%.2f)      %.2f (%.2f)     %+.2f     %.2f [%.2f, %.2f]    %s"
              % (row.construct_label.title(),
                 row.human_mean, row.human_sd,
                 row.ai_mean, row.ai_sd,
                 row.cohen_d, row.sd_ratio, row.sd_ratio_ci_low, row.sd_ratio_ci_high,
                 "yes" if row.coheres else "no"), file=out)
    return out.getvalue()


def main(arm="nothink"):
    text = render(arm)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(text, encoding="utf-8")
    print(f"saved -> {OUT_PATH.relative_to(ROOT).as_posix()}")
    return OUT_PATH


__all__ = ["OUT_PATH", "main", "render"]
