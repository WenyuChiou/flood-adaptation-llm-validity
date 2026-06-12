#!/bin/bash
# FULL-SAMPLE itemwise cross-model batch (1-to-1, n~937/model: MG 148 + NMG 789, --runs 1).
# Decision-value ORDER: e4b canary (fast, validates full pipeline) -> the two anchor
#   candidates qwen3:8b + llama (so the anchor can be decided ~mid-run) -> qwen3.5 + g12b.
# EXACT csv paths (no glob) -> structurally kills the iwx-qwen3 / iwx-qwen35 prefix-collision bug.
cd /c/Users/wenyu/Desktop/SurveyPaper || exit 1
mkdir -p outputs/itemwise_full
log=outputs/_iwfull.log; sum=outputs/_iwfull_SUMMARY.txt
echo "=== FULL-SAMPLE itemwise batch (n~937/model, runs=1, itemwise) $(date) ===" | tee "$sum" > "$log"
export PYTHONIOENCODING=utf-8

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
  echo "[iwfull] >>> $1  (full 1-to-1, runs=1)  $(date)" >> "$log"
  python run_elicitation.py --full --runs 1 --model "$1" --temperature 0.7 \
        --prompt-variant itemwise --thinking disabled --tag "$2" --fresh >> "$log" 2>&1
  csv="outputs/llm_sem_data_${2}_itemwise.csv"   # EXACT path; no ls|head glob
  metrics "$1" "$csv"
  echo "  -- ICC (SI robustness, vs human ceiling):" >> "$sum"
  python src/metrics_l3_ceiling.py --llm "$csv" --label "$2" 2>>"$log" | grep -E "^  (SC|PA|TP|CP|SP) " >> "$sum"
  echo "[iwfull] <<< $2 done $(date)" >> "$log"
}

run_one "gemma4:e4b"  "fiwe4b"
run_one "qwen3:8b"    "fiwq38"
run_one "llama3.1:8b" "fiwllama"
run_one "qwen3.5:4b"  "fiwq35"
run_one "gemma4:12b"  "fiwg12b"
mv outputs/llm_sem_data_fiw* outputs/llm_checkpoint_fiw* outputs/llm_raw_fiw* outputs/sem_paths_fiw* outputs/l3_ceiling_fiw* outputs/itemwise_full/ 2>/dev/null
echo "" >> "$sum"; echo "=== ALL DONE $(date) ===" >> "$sum"; touch outputs/_iwfull.DONE
