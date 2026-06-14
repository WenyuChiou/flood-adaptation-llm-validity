"""Table 1 (sec 4.1): measurement reliability, human survey vs AI-generated household
(MAIN TEXT = score-only elicitation). Per construct: Cronbach alpha + composite
reliability (CR) + average variance extracted (AVE), Full sample. CR/AVE from a joint
5-factor CFA (semopy, standardized loadings); alpha single-run (design lock). The AI
side reads run_id=1 of the score-only checkpoint.

Run:  python src/reliability_table.py
"""
import os
import sys

sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from floodllm.reliability import (
    AI_CP,
    ALL_ITEMS,
    CONS,
    FULL,
    ITEMS,
    ai_df_run1,
    alpha_by,
    cfa_cr_ave,
    cronbach,
    metrics,
)
from sem_analysis import build_survey_dataset


def main():
    H = build_survey_dataset(grouping="mgnmg")
    A = ai_df_run1(AI_CP)
    hm, hn = metrics(H)
    am, an = metrics(A)

    def fl(v, thr):
        return f"{v:.2f}" if v >= thr else f"{v:.2f}*"

    print(f"Table 1  Measurement reliability, human survey (n={hn}) vs "
          f"AI-generated household, score-only (n={an}).")
    print(f"{'construct':<24}{'a_H':>6}{'CR_H':>6}{'AVE_H':>7}   {'a_AI':>6}{'CR_AI':>6}{'AVE_AI':>7}")
    for c in CONS:
        aH, crH, avH = hm[c]
        aA, crA, avA = am[c]
        print(f"{FULL[c]:<24}{fl(aH,.60):>6}{fl(crH,.60):>6}{fl(avH,.50):>7}   "
              f"{fl(aA,.60):>6}{fl(crA,.60):>6}{fl(avA,.50):>7}")
    print("\n* = below threshold (alpha or CR < .60, or AVE < .50).")
    print("alpha single-run (design lock); CR/AVE from joint 5-factor CFA (standardized loadings).")


if __name__ == "__main__":
    main()
