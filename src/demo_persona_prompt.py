"""DEMO ONLY: print a real MG and NMG persona prompt + one itemwise (TP)
measurement prompt, straight from the production pipeline. The 7 demographics
(age/gender/race/education/English/generations/occupation) are now built natively
by run_elicitation._PERSONA_SENTENCE_BUILDERS, so this demo just calls the real
build_profile -> build_persona_prompt (no local label maps, no manual prepend).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, "src")
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import run_elicitation as RE
import config


def main():
    df = RE.load_survey()
    first_persona = None
    for grp in ("MG", "NMG"):
        idx = df.index[df["_group"] == grp][0]
        prof = RE.build_profile(df.loc[idx], grp, int(idx))   # demographics included natively
        persona = RE.build_persona_prompt(prof)
        if first_persona is None:
            first_persona = persona
        print("=" * 78)
        print(f"PERSONA EXAMPLE  ({grp}, source row {idx})")
        print("=" * 78)
        print(persona, "\n")
    items = [(c, config.ITEM_TEXT[c]) for c in config.CONSTRUCT_ITEMS["TP"]]
    mp = RE.build_measurement_prompt(first_persona, items, variant="itemwise", construct="TP")
    print("=" * 78)
    print("ITEMWISE MEASUREMENT PROMPT  (construct = TP / threat perception)")
    print("=" * 78)
    print(mp)


if __name__ == "__main__":
    main()
