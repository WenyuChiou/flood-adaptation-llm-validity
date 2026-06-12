#!/bin/bash
# ADD-ON to the FULL-SAMPLE itemwise panel: Mistral (Mistral AI) + OLMo-2 (AllenAI), to widen
# vendor/family coverage beyond Google/Alibaba/Meta (Wenyu 2026-06-07; "not a single-family
# artifact" robustness for SCOPE's model-contingency claim). WAITS for outputs/_iwfull.DONE
# (g12b finished + files moved, GPU free) so it never competes with the main batch, then runs the
# two sequentially with the EXACT same config as _iwfull.sh and appends to the same SUMMARY.
cd /c/Users/wenyu/Desktop/SurveyPaper || exit 1
log=outputs/_iwadd.log; sum=outputs/_iwfull_SUMMARY.txt
export PYTHONIOENCODING=utf-8

# wait for the main 5-model batch to finish (DONE marker = g12b done + move complete), cap ~9h
i=0
while [ ! -f outputs/_iwfull.DONE ] && [ $i -lt 540 ]; do sleep 60; i=$((i+1)); done
echo "" >> "$sum"
echo "=== ADD-ON models (vendor diversity: Mistral + OLMo-2)  $(date) ===" | tee -a "$sum" >> "$log"

metrics() {  # $1=model  $2=EXACT csv path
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
print("\n### %s  (itemwise FULL, n=%d) ###" % (model, len(d)))
print("con   mean  SDratio  alpha   cap")
for c in ["SC", "PA", "TP", "CP", "SP"]:
    its = [i for i in config.CONSTRUCT_ITEMS[c] if i in d.columns]
    comp = d[its].mean(axis=1); mx = int(d[its].max().max())
    print("%-4s %5.2f  %6.2f  %6.2f  %s" % (c, comp.mean(), comp.std()/hsd(c), cron(config.CONSTRUCT_ITEMS[c]),
                                            "5ok" if mx >= 5 else "cap%d" % mx))
PY
}

run_one() {  # $1=model $2=tag
  echo "[iwadd] >>> $1  (full 1-to-1, runs=1)  $(date)" >> "$log"
  python run_elicitation.py --full --runs 1 --model "$1" --temperature 0.7 \
        --prompt-variant itemwise --thinking disabled --tag "$2" --fresh >> "$log" 2>&1
  csv="outputs/llm_sem_data_${2}_itemwise.csv"   # EXACT path; no ls|head glob
  metrics "$1" "$csv"
  echo "  -- ICC (SI robustness, vs human ceiling):" >> "$sum"
  python src/metrics_l3_ceiling.py --llm "$csv" --label "$2" 2>>"$log" | grep -E "^  (SC|PA|TP|CP|SP) " >> "$sum"
  echo "[iwadd] <<< $2 done $(date)" >> "$log"
}

run_one "mistral:latest" "fiwmistral"
run_one "olmo2:7b"       "fiwolmo"
mv outputs/llm_sem_data_fiwmistral* outputs/llm_checkpoint_fiwmistral* outputs/llm_raw_fiwmistral* outputs/sem_paths_fiwmistral* outputs/l3_ceiling_fiwmistral* outputs/itemwise_full/ 2>/dev/null
mv outputs/llm_sem_data_fiwolmo* outputs/llm_checkpoint_fiwolmo* outputs/llm_raw_fiwolmo* outputs/sem_paths_fiwolmo* outputs/l3_ceiling_fiwolmo* outputs/itemwise_full/ 2>/dev/null
echo "" >> "$sum"; echo "=== ADD-ON DONE $(date) ===" >> "$sum"; touch outputs/_iwadd.DONE
