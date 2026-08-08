#!/usr/bin/env bash
set -euo pipefail

echo "============================================================"
echo "1. Reproduce strict structural experiment"
echo "============================================================"
./scripts/runners/reproduce_strict_structural_experiment.sh

echo "============================================================"
echo "2. Bootstrap structural AUROC gains"
echo "============================================================"
./scripts/runners/run_bootstrap_strict_structural_significance.sh

python scripts/analysis/make_strict_structural_significance_table.py \
  --csv outputs/statistics/strict_structural_auc_diffs.csv \
  --out_tex outputs/tables_semantic_strict/strict_structural_auc_diff_table.tex \
  --out_csv outputs/tables_semantic_strict/strict_structural_auc_diff_table.csv

echo "============================================================"
echo "3. MMLU domain figure and table"
echo "============================================================"
python scripts/plots/plot_mmlu_domain_breakdown.py \
  --csv outputs/mmlu_breakdown_strict_rf/mmlu_domain_breakdown.csv \
  --out_png outputs/figures/mmlu_domain_breakdown_rf.png \
  --out_pdf outputs/figures/mmlu_domain_breakdown_rf.pdf

python scripts/analysis/make_mmlu_domain_table.py \
  --csv outputs/mmlu_breakdown_strict_rf/mmlu_domain_breakdown.csv \
  --out_tex outputs/tables_semantic_strict/mmlu_domain_breakdown_rf_table.tex \
  --out_csv outputs/tables_semantic_strict/mmlu_domain_breakdown_rf_table.csv

echo "============================================================"
echo "4. Repair/hurt/utility prediction"
echo "============================================================"
./scripts/runners/run_repair_hurt_utility_experiments.sh

python scripts/analysis/build_predicted_utility_scores.py \
  --oof_dir outputs/utility_oof_strict \
  --out_dir outputs/utility_scores_strict \
  --model logistic

python scripts/analysis/build_predicted_utility_scores.py \
  --oof_dir outputs/utility_oof_strict \
  --out_dir outputs/utility_scores_strict \
  --model rf

python scripts/analysis/evaluate_utility_budget_routing.py \
  --utility_dir outputs/utility_scores_strict \
  --features_dir outputs/rich_features \
  --model logistic \
  --out_csv outputs/utility_scores_strict/utility_budget_routing_logistic.csv

python scripts/analysis/evaluate_utility_budget_routing.py \
  --utility_dir outputs/utility_scores_strict \
  --features_dir outputs/rich_features \
  --model rf \
  --out_csv outputs/utility_scores_strict/utility_budget_routing_rf.csv

echo "============================================================"
echo "Done. Key outputs:"
echo "============================================================"
echo "Strict structural summary:"
echo "  outputs/tables_semantic_strict/semantic_no_answer_summary.csv"
echo
echo "Bootstrap AUROC difference:"
echo "  outputs/tables_semantic_strict/strict_structural_auc_diff_table.csv"
echo "  outputs/tables_semantic_strict/strict_structural_auc_diff_table.tex"
echo
echo "MMLU domain analysis:"
echo "  outputs/tables_semantic_strict/mmlu_domain_breakdown_rf_table.csv"
echo "  outputs/tables_semantic_strict/mmlu_domain_breakdown_rf_table.tex"
echo "  outputs/figures/mmlu_domain_breakdown_rf.pdf"
echo
echo "Utility routing:"
echo "  outputs/utility_scores_strict/utility_budget_routing_logistic.csv"
echo "  outputs/utility_scores_strict/utility_budget_routing_rf.csv"
