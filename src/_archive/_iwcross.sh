#!/bin/bash
# CLEAN itemwise-only cross-model batch. Consistent n, separate from baseline.
# Per model: distribution (mean) / SDratio (compression vs human) / alpha (coherence) / cap / ICC.
cd /c/Users/wenyu/Desktop/SurveyPaper
log=outputs/_iwcross.log; sum=outputs/_iwcross_SUMMARY.txt
echo "=== ITEMWISE-ONLY cross-model batch (NOT baseline) $(date) ===" | tee "$sum" > "$log"
export PYTHONIOENCODING=utf-8
echo "[iwcross] pulling gemma4:12b if needed..." >> "$log"; ollama pull gemma4:12b >> "$log" 2>&1

metrics() {  # $1=model  $2=sem_data_csv  $3=tag
  python - "$1" "$2" >> "$sum" 2>> "$log" <<'PY'
import sys; sys.path.insert(0, "src")
import pandas as pd, numpy as np, config
from sem_analysis import build_survey_dataset
model, f = sys.argv[1], sys.argv[2]
try:
    d = pd.read_csv(f)
except Exception as e:
    print("\n### %s : NO DATA (%s)" % (model, e)); raise SystemExit
H = build_survey_dataset(grouping="mgnmg")
def hsd(c):
    i = [x for x in config.CONSTRUCT_ITEMS[c] if x in H.columns]; return H[i].mean(axis=1).std()
def cron(items):
    its = [i for i in items if i in d.columns]; X = d[its].dropna()
    if X.shape[1] < 2 or X.shape[0] < 3: return float("nan")
    k = X.shape[1]; iv = X.var(0, ddof=1).sum(); tv = X.sum(1).var(ddof=1)
    return float("nan") if tv == 0 else (k/(k-1))*(1 - iv/tv)
print("\n### %s  (itemwise, n=%d) ###" % (model, len(d)))
print("con   mean  SDratio  alpha   cap")
for c in ["SC", "PA", "TP", "CP", "SP"]:
    its = [i for i in config.CONSTRUCT_ITEMS[c] if i in d.columns]
    comp = d[its].mean(axis=1); mx = int(d[its].max().max())
    print("%-4s %5.2f  %6.2f  %6.2f  %s" % (c, comp.mean(), comp.std()/hsd(c), cron(config.CONSTRUCT_ITEMS[c]),
                                            "5ok" if mx >= 5 else "cap%d" % mx))
PY
}

run_one() {  # $1=model $2=tag $3=profiles/grp
  echo "[iwcross] >>> $1  n=$(( $3 * 2 ))  $(date)" >> "$log"
  python run_elicitation.py --profiles "$3" --runs 1 --model "$1" --temperature 0.7 \
        --prompt-variant itemwise --thinking disabled --tag "$2" --fresh >> "$log" 2>&1
  f=$(ls outputs/llm_sem_data_${2}*.csv 2>/dev/null | head -1)
  metrics "$1" "$f" "$2"
  echo "  -- ICC (validity, vs human ceiling):" >> "$sum"
  python src/metrics_l3_ceiling.py --llm "$f" --label "$2" 2>>"$log" | grep -E "^  (SC|PA|TP|CP|SP) " >> "$sum"
  echo "[iwcross] <<< $2 done $(date)" >> "$log"
}

run_one "llama3.1:8b" "iwx-llama"  25
run_one "gemma4:e4b"  "iwx-e4b"    25
run_one "qwen3.5:4b"  "iwx-qwen35" 25
run_one "qwen3:8b"    "iwx-qwen3"  25
run_one "gemma4:12b"  "iwx-g12b"   25
mv outputs/llm_sem_data_iwx* outputs/llm_checkpoint_iwx* outputs/llm_raw_iwx* outputs/sem_paths_iwx* outputs/l3_ceiling_iwx* outputs/itemwise/ 2>/dev/null
echo "" >> "$sum"; echo "=== ALL DONE $(date) ===" >> "$sum"; touch outputs/_iwcross.DONE
