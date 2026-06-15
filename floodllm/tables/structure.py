"""T4.3 structural beta table."""

from __future__ import annotations

import io

from floodllm import registry
from floodllm.analysis.stats_providers import MODEL_DISPLAY, compute_structure_runs
from floodllm.paths import ROOT




def _star(p_value):
    return "***" if p_value < .001 else "**" if p_value < .01 else "*" if p_value < .05 else ""


def render(arm="nothink", model="figure3"):
    # LLM side = MEDIAN across the N complete runs per path (each fit independently, not run-
    # averaged); [.,.] = min-max across runs; star from the median per-run p. Human is fixed.
    stats = compute_structure_runs(arm, model)
    human_n = int(stats["human_n"].iloc[0])
    ai_n = int(stats["ai_n"].iloc[0])
    n_runs = int(stats["n_runs"].iloc[0])
    out = io.StringIO()
    print(f"Table (sec 4.3): structural betas, {MODEL_DISPLAY.get(model, model)} model "
          f"({len(stats)} paths), human (n={human_n}) vs LLM (n={ai_n}); "
          f"LLM = median of {n_runs} runs, [.,.] = min-max across runs (not run-averaged).", file=out)
    print("stars: *** p<.001  ** p<.01  * p<.05  (blank = n.s.); LLM star from the median per-run p. "
          "Run-to-run verdict stability is in SI_RUN_STABILITY.", file=out)
    print("n/a = non-estimable (|standardized beta| > 1.2: SEM non-identified, e.g. construct collinearity).",
          file=out)
    # grouped header: 'Standardized beta' spanning Human | LLM; #, path, gap stand alone
    print("%-4s %-10s %-39s %7s" % ("", "", "---------- Standardized beta ----------", ""), file=out)
    print("%-4s %-10s %-12s %-26s %7s" % ("#", "path", "Human", "LLM [run range]", "gap"), file=out)

    def hfmt(beta, p_value):
        return "n/a" if beta != beta else f"{beta:+.2f}{_star(p_value)}"

    def afmt(beta, p_value, lo, hi):
        return "n/a" if beta != beta else f"{beta:+.2f}{_star(p_value)} [{lo:+.2f}, {hi:+.2f}]"

    for row in stats.itertuples(index=False):
        print("%-4s %-10s %-12s %-26s %+7.2f"
              % (f"P{row.path_num}", row.path, hfmt(row.human_beta, row.human_p),
                 afmt(row.ai_beta, row.ai_p, row.ai_beta_min, row.ai_beta_max), row.gap), file=out)
    return out.getvalue()


def main(arm="nothink", model="figure3"):
    text = render(arm, model)
    out = ROOT / registry.out_root(arm) / model / "paper_tables" / "T4.3_structure.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"saved -> {out.relative_to(ROOT).as_posix()}")
    return out


__all__ = ["main", "render"]
