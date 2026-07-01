#!/usr/bin/env bash
# Re-copy the CURATED paper asset set from their generation sources (outputs/, figures_source/)
# into paper/{main,SM}/{figures,tables,text}. Single source of truth = outputs/; paper/ is a
# curated submission copy. Run this AFTER regenerating any figure/table so the copy stays current.
#   bash paper/sync_assets.sh
set -u
cd "$(dirname "$0")/.."   # repo root
P=paper
mkdir -p $P/main/figures $P/main/tables $P/main/text $P/SM/figures $P/SM/tables $P/SM/text
c(){ if [ -e "$1" ]; then cp "$1" "$2" && echo "  ok  $1"; else echo "  MISS $1"; fi; }

echo "== MAIN figures =="
for e in png; do   # PNG only (no PDF) per author preference
  c outputs/gemma_vs_sonnet/figures/fig_levels_spread_3way.$e   $P/main/figures/   # F1 distribution
  c outputs/gemma_vs_sonnet/figures/fig_structure_2panel.$e     $P/main/figures/   # Fig 7 pooled structure concordance
  c outputs/gemma_vs_sonnet/figures/fig_structure_bygroup.$e    $P/main/figures/   # Fig 8 by-group structure concordance
  c outputs/gemma_vs_sonnet/figures/fig_levels_bygroup_3way.$e  $P/main/figures/   # Fig 9 equity by-group + AI-vs-human test
  c outputs/gemma4-12b/fe/paper_figs/fig_rq1_human_structure.$e $P/main/figures/   # human pooled paths (RQ1)
done
# F4 = MG/NMG human path coefficients -> Wenyu makes this; placeholder noted in README.

echo "== MAIN tables =="
c outputs/gemma_vs_sonnet/tables/T4.2_levels_spread.txt   $P/main/tables/   # Table 2 distribution (readable)
c outputs/gemma_vs_sonnet/tables/T4.2_distribution.csv    $P/main/tables/
c outputs/gemma_vs_sonnet/tables/T4.3_structure.txt       $P/main/tables/   # Table 3 structure
c outputs/gemma_vs_sonnet/tables/T4.3_structure.csv       $P/main/tables/
c outputs/gemma_vs_sonnet/tables/T4.4_equity.txt          $P/main/tables/   # Table 4 equity manufacture (readable)
c outputs/gemma_vs_sonnet/tables/T4.4B_manufacture.csv    $P/main/tables/
# Table 1 = demographics by stratum -> to build; placeholder noted in README.

echo "== SM figures =="
for e in png; do   # PNG only (no PDF) per author preference
  c outputs/gemma4-12b/fe/paper_figs/fig_equity.$e $P/SM/figures/            # per-model MG/NMG 2x2
done
c figures_source/Prompt_design.png $P/SM/figures/                   # prompt design schematic

echo "== SM tables =="
c outputs/cross_model_si/SI_reliability_human.txt      $P/SM/tables/   # measurement gate, human
c outputs/cross_model_si/SI_reliability_human.csv      $P/SM/tables/
c outputs/cross_model_si/SI_reliability_AI.txt         $P/SM/tables/   # measurement gate, gemma+sonnet
c outputs/cross_model_si/SI_reliability_AI.csv         $P/SM/tables/
c outputs/cross_model_si/TS_level_bias_bygroup.txt     $P/SM/tables/   # MG/NMG AI-vs-human level test
c outputs/cross_model_si/TS_level_bias_bygroup.csv     $P/SM/tables/
c outputs/cross_model_si/T4.1_reliability_4model.csv   $P/SM/tables/   # 4-model cross-model set
c outputs/cross_model_si/T4.2_distribution_4model.csv  $P/SM/tables/
c outputs/cross_model_si/T4.4A_spread_bygroup_4model.csv  $P/SM/tables/
c outputs/cross_model_si/T4.4C_structure_bygroup_4model.csv $P/SM/tables/
c outputs/cross_model_si/TS_SQ2_levels_4model.csv      $P/SM/tables/
c outputs/cross_model_si/TS_SQ3_structure_4model.csv   $P/SM/tables/

echo "== SM text =="
c outputs/sonnet-4-6/COMPUTE.md $P/SM/text/   # compute accounting (Sonnet)

echo "done."
