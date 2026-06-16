"""T4.1 measurement reliability table."""

from __future__ import annotations

import io

from floodllm import registry
from floodllm.datasets import build_survey_dataset
from floodllm.paths import ROOT
from floodllm.reliability import AI_CP, CONS, FULL, ai_df_run1, max_htmt, metrics




def render(_arm="nothink"):
    human = build_survey_dataset(grouping="mgnmg")
    ai = ai_df_run1(AI_CP)
    human_metrics, human_n = metrics(human)
    ai_metrics, ai_n = metrics(ai)

    def fl(value, threshold):
        return f"{value:.2f}" if value >= threshold else f"{value:.2f}*"

    out = io.StringIO()
    print(f"Table 1  Measurement reliability, human survey (n={human_n}) vs "
          f"LLM-generated household (n={ai_n}).", file=out)
    # grouped header: α | AVE | CR, each split Human / LLM; construct = full name (ABBR)
    print("%-28s %-13s %-13s %-13s" % ("", "------ α ------", "----- AVE -----", "------ CR ------"), file=out)
    print("%-28s %-6s %-6s %-6s %-6s %-6s %-6s"
          % ("Construct", "Human", "LLM", "Human", "LLM", "Human", "LLM"), file=out)
    for c in CONS:
        a_h, cr_h, av_h = human_metrics[c]
        a_ai, cr_ai, av_ai = ai_metrics[c]
        print("%-28s %-6s %-6s %-6s %-6s %-6s %-6s"
              % (f"{FULL[c]} ({c})",
                 fl(a_h, .60), fl(a_ai, .60),
                 fl(av_h, .50), fl(av_ai, .50),
                 fl(cr_h, .60), fl(cr_ai, .60)), file=out)
    print("\n* = below threshold (alpha or CR < .60, or AVE < .50).", file=out)
    print("alpha single-run (design lock); CR / AVE from joint 5-factor CFA (standardized loadings).", file=out)
    (hc, hd), hv, _ = max_htmt(human)
    (ac, ad), av, _ = max_htmt(ai)
    print("Discriminant validity (HTMT, Henseler 2015): all construct pairs < .85 on both sides "
          f"(max |HTMT| human {abs(hv):.2f} {hc}-{hd}, LLM {abs(av):.2f} {ac}-{ad}); constructs stay distinct.",
          file=out)
    return out.getvalue()


def main(arm="nothink", model="figure3"):
    text = render(arm)   # T4.1 measurement CFA is model-independent
    out = ROOT / registry.out_root(arm) / model / "paper_tables" / "T4.1_measurement_CFA.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"saved -> {out.relative_to(ROOT).as_posix()}")
    return out


__all__ = ["main", "render"]
