"""T4.3 structural beta table."""

from __future__ import annotations

import io

from floodllm.analysis.stats_providers import compute_structure
from floodllm.paths import ROOT




def _star(p_value):
    return "***" if p_value < .001 else "**" if p_value < .01 else "*" if p_value < .05 else ""


def render(arm="nothink", model="figure3"):
    stats = compute_structure(arm, model)
    human_n = int(stats["human_n"].iloc[0])
    ai_n = int(stats["ai_n"].iloc[0])
    out = io.StringIO()
    print(f"Table: structural betas ({model} model, {len(stats)} paths), "
          f"human (n={human_n}) vs AI score-only (n={ai_n}).", file=out)
    print("significance on the standardized path: *** p<.001  ** p<.01  * p<.05  (blank = n.s.)",
          file=out)
    print("%-10s %12s %12s %10s" % ("path", "human b", "AI b", "gap"), file=out)
    for row in stats.itertuples(index=False):
        human = f"{row.human_beta:+.2f}{_star(row.human_p)}"
        ai = f"{row.ai_beta:+.2f}{_star(row.ai_p)}"
        print("%-10s %12s %12s %+10.2f" % (row.path, human, ai, row.gap), file=out)
    return out.getvalue()


def main(arm="nothink", model="figure3"):
    text = render(arm, model)
    out = ROOT / "outputs" / model / "paper_tables" / "T4.3_structure.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"saved -> {out.relative_to(ROOT).as_posix()}")
    return out


__all__ = ["main", "render"]
