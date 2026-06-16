"""Human survey reliability REFERENCE (cross-check against AMOS later).
Per construct: Cronbach alpha + composite reliability (CR) + average variance
extracted (AVE), for Full / MG / NMG. CR & AVE from a joint 5-factor CFA
(semopy, standardized loadings); alpha from the standard formula. Items =
config.CONSTRUCT_ITEMS (no reverse-coding applied -- matches the pipeline; flag
if AMOS reverse-scores any item).

  CR  = (sum lambda)^2 / [ (sum lambda)^2 + sum(1 - lambda^2) ]
  AVE = mean(lambda^2)          (lambda = standardized loading)

Run:  python src/human_reliability.py
"""
import os, sys
sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
from floodllm.reliability import CONS, FULL, ITEMS, alpha_by, cfa_cr_ave, cronbach
from sem_analysis import build_survey_dataset


def main():
    H = build_survey_dataset(grouping="mgnmg")
    groups = {"Full": H, "MG": H[H["group"] == "MG"], "NMG": H[H["group"] == "NMG"]}

    print("HUMAN survey reliability reference (cross-check vs AMOS)\n")
    for gname, gdf in groups.items():
        a = alpha_by(gdf)
        cra, n = cfa_cr_ave(gdf, clip=False)   # human loadings well-behaved; keep prior unclipped reference
        print(f"=== {gname} (n={n}) ===")
        print("%-24s %4s %7s %7s %7s" % ("construct", "k", "alpha", "CR", "AVE"))
        for c in CONS:
            cr, ave = cra[c]
            k = len([i for i in ITEMS[c] if i in gdf.columns])
            print("%-24s %4d %7.3f %7.3f %7.3f"
                  % (FULL[c], k, a[c], cr, ave))
        print()
    print("thresholds: alpha & CR >= .70 (acceptable; .60 marginal),  AVE >= .50")
    print("note: items taken raw from config.CONSTRUCT_ITEMS; if AMOS reverse-scores")
    print("any item, re-run with that item flipped before comparing.")


if __name__ == "__main__":
    main()
