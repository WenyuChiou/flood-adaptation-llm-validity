"""T4.2 construct level and spread table."""

from __future__ import annotations

import io

from floodllm.analysis.stats_providers import compute_levels_spread_runs
from floodllm.paths import ROOT




def render(arm="nothink"):
    # AI side = MEDIAN across the N complete runs (each a single-run estimate; NOT run-averaged),
    # bracket = [min, max] across runs. The §4.2 violin figure keeps a single representative run.
    stats = compute_levels_spread_runs(arm)
    name = stats["model_name"].iloc[0]
    human_n = int(stats["human_n"].iloc[0])
    n_runs = int(stats["n_runs"].iloc[0])
    out = io.StringIO()
    print(f"Table: levels + spread, human (n={human_n}) vs AI ({name}); "
          f"AI = median of {n_runs} runs, [.,.] = min-max across runs (not run-averaged)", file=out)
    print("construct               human median(SD)   AI median(SD)   Cohen_d   SD ratio [run range]",
          file=out)
    for row in stats.itertuples(index=False):
        print("%-22s  %.2f (%.2f)        %.2f (%.2f)      %+.2f     %.2f [%.2f, %.2f]"
              % (row.construct_label.title(),
                 row.human_median, row.human_sd,
                 row.ai_median, row.ai_sd,
                 row.cohen_d, row.sd_ratio, row.sd_ratio_min, row.sd_ratio_max), file=out)
    return out.getvalue()


def main(arm="nothink", model="figure3"):
    text = render(arm)   # T4.2 levels+spread is model-independent
    out = ROOT / "outputs" / model / "paper_tables" / "T4.2_levels_spread.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"saved -> {out.relative_to(ROOT).as_posix()}")
    return out


__all__ = ["main", "render"]
