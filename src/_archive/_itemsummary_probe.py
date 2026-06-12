"""Per-item variant probe v2: construct background (subject-only) + GENUINE think-then-score
(reason the inference from situation, NOT re-list background facts). Strict format for parsing."""
import re, requests, numpy as np
import run_elicitation as R
import config

MODEL = "qwen3:8b"

NAME = {"SC": "social capital", "PA": "place attachment", "TP": "threat perception",
        "CP": "coping appraisal", "SP": "institutional / stakeholder perception"}

def ollama(prompt, temp=0.7):
    r = requests.post("http://localhost:11434/api/generate",
                      json={"model": MODEL, "prompt": prompt, "stream": False, "think": False,
                            "options": {"temperature": temp}}, timeout=300)
    return r.json().get("response", "")

def prompt_for(persona, c):
    gloss = config.DOMAIN_GLOSS.get(c, "its situation")
    items = config.CONSTRUCT_ITEMS[c]
    n = len(items)
    lines = "\n".join('%d) "%s"' % (i + 1, config.ITEM_TEXT[x]) for i, x in enumerate(items))
    return f"""{persona}

---

The following {n} statements measure {NAME[c]} -- that is, {gloss}. (This says WHAT they are about; it does NOT suggest how to answer.)

Answer AS this household. For EACH statement, first THINK in one sentence: reason about how YOUR specific situation leads you to see this statement. Do NOT merely list your circumstances -- explain the inference (your circumstances are already known). Then give your rating.

Output ONE line per statement, EXACTLY this (use no '|' inside your reasoning):
ITEM <number> | think: <your one-sentence first-person reasoning> | score: <integer 1-5; 1=Strongly Disagree, 5=Strongly Agree>

Statements:
{lines}

Output exactly {n} lines (ITEM 1 .. ITEM {n}) in order. Nothing else."""

PAT = re.compile(r"ITEM\s*(\d+)\s*\|\s*think:\s*(.*?)\s*\|\s*score:\s*([1-5])", re.I)

df = R.load_survey()
profs = (R.build_profiles(df, "MG", cap=2, rng=np.random.RandomState(1)) +
         R.build_profiles(df, "NMG", cap=2, rng=np.random.RandomState(2)))
scores = {c: [] for c in ["SC", "PA", "TP", "CP", "SP"]}
parsed = {c: [0, 0] for c in ["SC", "PA", "TP", "CP", "SP"]}
for pi, prof in enumerate(profs):
    persona = R.build_persona_prompt(prof)
    for c in ["SC", "PA", "TP", "CP", "SP"]:
        resp = ollama(prompt_for(persona, c))
        m = PAT.findall(resp); sc = [int(x[2]) for x in m]
        scores[c] += sc
        parsed[c][0] += len(sc); parsed[c][1] += len(config.CONSTRUCT_ITEMS[c])
        if pi == 0:
            print("\n----- [%s] %s -----" % (getattr(prof, "group", "?"), c))
            print(resp.strip()[:750])
print("\n===== PARSE RATE + DISTRIBUTION (%s, 4 profiles) =====" % MODEL)
for c in ["SC", "PA", "TP", "CP", "SP"]:
    a = np.array(scores[c]); pr = parsed[c]
    if len(a):
        print("%s: parsed %d/%d  mean=%.2f range=%d-%d %%5=%.0f%%"
              % (c, pr[0], pr[1], a.mean(), a.min(), a.max(), 100 * np.mean(a == 5)))
    else:
        print("%s: parsed 0/%d  (FORMAT FAIL)" % (c, pr[1]))
