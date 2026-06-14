"""T4.1 measurement reliability table."""

from __future__ import annotations

import io

from floodllm.datasets import build_survey_dataset
from floodllm.paths import ROOT
from floodllm.reliability import AI_CP, CONS, FULL, ai_df_run1, metrics




def render(_arm="nothink"):
    human = build_survey_dataset(grouping="mgnmg")
    ai = ai_df_run1(AI_CP)
    human_metrics, human_n = metrics(human)
    ai_metrics, ai_n = metrics(ai)

    def fl(value, threshold):
        return f"{value:.2f}" if value >= threshold else f"{value:.2f}*"

    out = io.StringIO()
    print(f"Table 1  Measurement reliability, human survey (n={human_n}) vs "
          f"AI-generated household, score-only (n={ai_n}).", file=out)
    print(f"{'construct':<24}{'a_H':>6}{'CR_H':>6}{'AVE_H':>7}   "
          f"{'a_AI':>6}{'CR_AI':>6}{'AVE_AI':>7}", file=out)
    for construct in CONS:
        a_h, cr_h, av_h = human_metrics[construct]
        a_ai, cr_ai, av_ai = ai_metrics[construct]
        print(f"{FULL[construct]:<24}{fl(a_h,.60):>6}{fl(cr_h,.60):>6}{fl(av_h,.50):>7}   "
              f"{fl(a_ai,.60):>6}{fl(cr_ai,.60):>6}{fl(av_ai,.50):>7}", file=out)
    print("\n* = below threshold (alpha or CR < .60, or AVE < .50).", file=out)
    print("alpha single-run (design lock); CR/AVE from joint 5-factor CFA (standardized loadings).",
          file=out)
    return out.getvalue()


def main(arm="nothink", model="figure3"):
    text = render(arm)   # T4.1 measurement CFA is model-independent
    out = ROOT / "outputs" / model / "paper_tables" / "T4.1_measurement_CFA.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"saved -> {out.relative_to(ROOT).as_posix()}")
    return out


__all__ = ["main", "render"]
