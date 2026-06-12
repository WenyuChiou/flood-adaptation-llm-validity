#!/bin/bash
# RECOVER g12b (gemma4:12b): the 5-model batch's g12b crashed at 596/937 on a 180s ollama
# TimeoutError (no retry). Fix: llm_backends.py default timeout 180->600 (already applied).
# This WAITS for _iwadd.DONE (mistral+olmo finished, GPU free), restores the 596-row checkpoint,
# then RESUMES g12b (NO --fresh) so only the remaining ~341 households are generated. Same config
# + metrics + ICC as _iwfull.sh; appends to the same SUMMARY.
cd /c/Users/wenyu/Desktop/SurveyPaper || exit 1
log=outputs/_iwg12b.log; sum=outputs/_iwfull_SUMMARY.txt
export PYTHONIOENCODING=utf-8

# wait for the add-on (mistral->olmo) to finish so we never compete for GPU, cap ~12h
i=0
while [ ! -f outputs/_iwadd.DONE ] && [ $i -lt 720 ]; do sleep 60; i=$((i+1)); done

# restore the 596-row checkpoint to outputs/ so run_elicitation resumes from it
mv outputs/itemwise_full/llm_checkpoint_fiwg12b_itemwise.jsonl outputs/ 2>/dev/null
echo "" >> "$sum"
echo "=== g12b RESUME (timeout 600, from 596-ckpt)  $(date) ===" | tee -a "$sum" >> "$log"
echo "[iwg12b] resume start; ckpt lines=$(wc -l < outputs/llm_checkpoint_fiwg12b_itemwise.jsonl 2>/dev/null)" >> "$log"

# RESUME (no --fresh): loads the 596 done, generates the rest, writes the full CSV
python run_elicitation.py --full --runs 1 --model "gemma4:12b" --temperature 0.7 \
      --prompt-variant itemwise --thinking disabled --tag fiwg12b >> "$log" 2>&1

csv="outputs/llm_sem_data_fiwg12b_itemwise.csv"
python - "gemma4:12b" "$csv" >> "$sum" 2>> "$log" <<'PY'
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
echo "  -- ICC (SI robustness, vs human ceiling):" >> "$sum"
python src/metrics_l3_ceiling.py --llm "$csv" --label fiwg12b 2>>"$log" | grep -E "^  (SC|PA|TP|CP|SP) " >> "$sum"
mv outputs/llm_sem_data_fiwg12b* outputs/llm_checkpoint_fiwg12b* outputs/llm_raw_fiwg12b* outputs/sem_paths_fiwg12b* outputs/l3_ceiling_fiwg12b* outputs/itemwise_full/ 2>/dev/null
echo "" >> "$sum"; echo "=== g12b RESUME DONE $(date) ===" >> "$sum"; touch outputs/_iwg12b.DONE
