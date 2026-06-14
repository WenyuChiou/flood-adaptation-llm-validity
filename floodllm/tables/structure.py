"""T4.3 structural beta table."""

from __future__ import annotations

import io

from floodllm.analysis.stats_providers import MODEL_DISPLAY, STRUCT_BOOT_N, compute_structure
from floodllm.paths import ROOT




def _star(p_value):
    return "***" if p_value < .001 else "**" if p_value < .01 else "*" if p_value < .05 else ""


def render(arm="nothink", model="figure3"):
    stats = compute_structure(arm, model, n_boot=STRUCT_BOOT_N)
    human_n = int(stats["human_n"].iloc[0])
    ai_n = int(stats["ai_n"].iloc[0])
    out = io.StringIO()
    print(f"Table (sec 4.3): structural betas, {MODEL_DISPLAY.get(model, model)} model "
          f"({len(stats)} paths), human (n={human_n}) vs AI score-only (n={ai_n}); single run, "
          f"{STRUCT_BOOT_N}-resample bootstrap 95% CI.", file=out)
    print("stars on the standardized path: *** p<.001  ** p<.01  * p<.05  (blank = n.s.); "
          "a CI excluding 0 = the path is present.", file=out)
    print("n/a = non-estimable (|standardized beta| > 1.2: SEM non-identified, e.g. construct collinearity).",
          file=out)
    print("%-4s %-10s %-24s %-24s %7s" % ("#", "path", "human b [95% CI]", "AI b [95% CI]", "gap"), file=out)

    def fmt(beta, p_value, lo, hi):
        if beta != beta:                                                   # non-estimable (guarded blow-up)
            return "n/a"
        ci = "[CI n/a]" if (lo != lo or hi != hi) else f"[{lo:+.2f}, {hi:+.2f}]"  # nan CI = <20 resamples
        return f"{beta:+.2f}{_star(p_value)} {ci}"

    for row in stats.itertuples(index=False):
        human = fmt(row.human_beta, row.human_p, row.human_lo, row.human_hi)
        ai = fmt(row.ai_beta, row.ai_p, row.ai_lo, row.ai_hi)
        print("%-4s %-10s %-24s %-24s %+7.2f" % (f"P{row.path_num}", row.path, human, ai, row.gap), file=out)
    return out.getvalue()


def main(arm="nothink", model="figure3"):
    text = render(arm, model)
    out = ROOT / "outputs" / model / "paper_tables" / "T4.3_structure.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"saved -> {out.relative_to(ROOT).as_posix()}")
    return out


__all__ = ["main", "render"]
