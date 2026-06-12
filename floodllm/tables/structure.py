"""T4.3 structural beta table."""

from __future__ import annotations

import io

from floodllm.analysis.stats_providers import compute_structure
from floodllm.paths import ROOT


OUT_PATH = ROOT / "outputs" / "paper_tables" / "T4.3_structure.txt"


def render(arm="nothink"):
    stats = compute_structure(arm)
    human_n = int(stats["human_n"].iloc[0])
    ai_n = int(stats["ai_n"].iloc[0])
    out = io.StringIO()
    print(f"Table: structural betas, human (n={human_n}) vs AI score-only (n={ai_n}); "
          "FULL 9-path model", file=out)
    print("%-10s %10s %10s %10s" % ("path", "human b", "AI b", "gap"), file=out)
    for row in stats.itertuples(index=False):
        print("%-10s %+10.2f %+10.2f %+10.2f"
              % (row.path, row.human_beta, row.ai_beta, row.gap), file=out)
    return out.getvalue()


def main(arm="nothink"):
    text = render(arm)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(text, encoding="utf-8")
    print(f"saved -> {OUT_PATH.relative_to(ROOT).as_posix()}")
    return OUT_PATH


__all__ = ["OUT_PATH", "main", "render"]
