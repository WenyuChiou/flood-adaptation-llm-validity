"""Phase-0 capture: hash the frozen inputs + pin the current paper numbers
(reliability alpha/CR/AVE + the 9-path structural betas) so the refactor cannot
silently change a published result. Writes:
  data/elicited/fiwg12bD3/FROZEN.sha256   (input integrity)
  tests/repro_expected.json               (pinned numbers the test asserts against)
Run once now (and re-run only if the frozen data is intentionally replaced).
"""
import os, sys, json, hashlib
sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import config
from sem_analysis import build_survey_dataset, load_llm_dataset
import reliability_table as RT
import fig_structure_full as FS

# Route through the single source of truth so a re-run regenerates the SAME
# FROZEN.sha256 the package actually reads (data/ canonical, outputs/ fallback).
from floodllm.paths import ARMS as _ARMS
THINK_CP = _ARMS["think"]["checkpoint"]
NT_CP = _ARMS["nothink"]["checkpoint"]
SURVEY = config.SURVEY_CSV


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    # 1) frozen-input hashes
    os.makedirs("data/elicited/fiwg12bD3", exist_ok=True)
    inputs = [THINK_CP, NT_CP, SURVEY]
    with open("data/elicited/fiwg12bD3/FROZEN.sha256", "w", encoding="utf-8") as f:
        for p in inputs:
            f.write(f"{sha(p)}  {p}\n")

    # 2) reliability (human + AI score-only): alpha / CR / AVE, 5 constructs
    H = build_survey_dataset(grouping="mgnmg")
    A = RT.ai_df_run1(RT.AI_CP)
    hm, hn = RT.metrics(H)
    am, an = RT.metrics(A)
    rel = {c: {"human": [round(x, 4) for x in hm[c]],
               "ai": [round(x, 4) for x in am[c]]} for c in RT.CONS}

    # 3) structural betas: full 9-path, human + AI(score-only)
    hb, _ = FS.fit_betas(build_survey_dataset(grouping="mgnmg"))
    ab, _ = FS.fit_betas(load_llm_dataset(FS.AI_CSV))
    beta = {f"{iv}->{dv}": {"human": round(hb[(iv, dv)], 4), "ai": round(ab[(iv, dv)], 4)}
            for iv, dv in FS.PATHS}

    expected = {
        "_note": "Pinned 2026-06-12 from frozen fiwg12bD3 data. tests/test_reproducibility.py "
                 "recomputes these via the project functions and asserts they are unchanged. "
                 "metric order = [alpha, CR, AVE]. beta = standardized path coefficient.",
        "n": {"human": hn, "ai_singlerun": an},
        "reliability_alpha_cr_ave": rel,
        "structure_beta": beta,
    }
    with open("tests/repro_expected.json", "w", encoding="utf-8") as f:
        json.dump(expected, f, indent=2)
    print("wrote data/elicited/fiwg12bD3/FROZEN.sha256 + tests/repro_expected.json")
    print(f"  human n={hn}  AI single-run n={an}")
    print("  reliability (alpha, human/AI):",
          {c: (rel[c]["human"][0], rel[c]["ai"][0]) for c in RT.CONS})
    print("  beta PA->TP human/AI:", beta["PA->TP"], " TP->INS:", beta.get("TP->INS"))


if __name__ == "__main__":
    main()
