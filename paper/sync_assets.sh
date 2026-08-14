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
  c outputs/gemma_vs_sonnet/figures/fig_levels_spread_3way.$e   $P/main/figures/   # Fig 7  distribution + FI
  c outputs/gemma_vs_sonnet/figures/fig_structure_2panel.$e     $P/main/figures/   # Fig 8  pooled structure concordance
  c outputs/gemma_vs_sonnet/figures/fig_structure_bygroup.$e    $P/main/figures/   # Fig 9  by-group structure concordance
  c outputs/gemma_vs_sonnet/figures/fig_levels_bygroup_3way.$e  $P/main/figures/   # Fig 10 by-group levels + AI-vs-human test
done
# Fig 11 (cue ablation) self-syncs from floodllm.figures.ablation_levels; not copied here.
# Fig 5 / Fig 6 (human overall + MG/NMG path diagrams) are AUTHOR-DRAWN -> dropped in by hand.
# Deliberately NOT synced: outputs/gemma4-12b/fe/paper_figs/fig_rq1_human_structure.png -- the old
# auto Fig 5, dropped when Fig 5/6 became author-drawn (README). Its source file still exists, so
# copying it would silently re-introduce a retired figure into the manuscript figure set.

# == MAIN tables ==  none -- the main text carries no tables (every result is Fig 7-11).

echo "== SM figures =="
for e in png; do   # PNG only (no PDF) per author preference
  c outputs/gemma4-12b/fe/paper_figs/fig_equity.$e $P/SM/figures/            # per-model MG/NMG 2x2
done
c figures_source/Prompt_design.png $P/SM/figures/                   # prompt design schematic

echo "== SM tables =="
# Not copied: every SI table is computed + rendered straight into paper/SM/tables/ by its own
# builder (self-writes CSV+DOCX), so there is no source to sync from. No number is written here --
# paper/si_numbering.py owns the SI order and each builder asks for its filename by key.
echo "  SI tables are self-written by their builders; run the roster in paper/README.md:"
echo "    build_instrument_tables / build_demographics_table / build_prompts_table /"
echo "    build_si_tables / build_run_measurement_fit / build_runrange_table /"
echo "    build_verdict_stability_table   (PYTHONPATH=. python -m paper.<module>)"

echo "== SM text =="
c outputs/sonnet-4-6/COMPUTE.md $P/SM/text/   # compute accounting (Sonnet)

echo "done."
