"""T4.2 construct level and spread table."""

from __future__ import annotations

import io

from floodllm import registry
from floodllm.analysis.stats_providers import compute_levels_spread_runs, per_source_note
from floodllm.paths import ROOT




def render(arm="nothink"):
    # Grouped table: Median | SD, each split Human / LLM. LLM side = MEDIAN across the N complete
    # runs with [min,max] across runs (NOT run-averaged); human is one fixed dataset (no runs).
    # The §4.2 violin figure keeps a single representative run.
    stats = compute_levels_spread_runs(arm)
    human_n = int(stats["human_n"].iloc[0])
    n_runs = int(stats["n_runs"].iloc[0])

    def ai(val, lo, hi):
        rng = "" if f"{lo:.2f}" == f"{hi:.2f}" else f" [{lo:.2f}, {hi:.2f}]"   # drop degenerate range
        return f"{val:.2f}{rng}"

    out = io.StringIO()
    print(f"Table: construct level (Median) + spread (SD), human (n={human_n}) vs LLM. "
          f"LLM = median of {n_runs} runs, [.,.] = min-max across runs (not run-averaged); human is fixed.",
          file=out)
    # Empty for every arm whose two sides share an item set; non-empty only for a per-source
    # arm, where the medians and SD ratios below are composites of DIFFERENT items.
    print(per_source_note(stats, prefix=""), end="", file=out)
    print("%-28s %-26s %-26s %s" % ("", "----------- Median -----------",
                                    "------------- SD -------------", "SD ratio"), file=out)
    print("%-28s %-7s %-18s %-7s %-18s %s"
          % ("construct", "Human", "LLM [run range]", "Human", "LLM [run range]", "LLM/human [run range]"),
          file=out)
    for row in stats.itertuples(index=False):
        print("%-28s %-7.2f %-18s %-7.2f %-18s %s"
              % (f"{row.construct_label} ({row.construct})",
                 row.human_median, ai(row.ai_median, row.ai_median_min, row.ai_median_max),
                 row.human_sd, ai(row.ai_sd, row.ai_sd_min, row.ai_sd_max),
                 ai(row.sd_ratio, row.sd_ratio_min, row.sd_ratio_max)), file=out)
    return out.getvalue()


def main(arm="nothink", model="figure3"):
    text = render(arm)   # T4.2 levels+spread is model-independent
    out = ROOT / registry.out_root(arm) / model / "paper_tables" / "T4.2_levels_spread.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"saved -> {out.relative_to(ROOT).as_posix()}")
    return out


__all__ = ["main", "render"]
