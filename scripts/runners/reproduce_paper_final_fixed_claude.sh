#!/usr/bin/env bash
set -euo pipefail

# Reproduce the current main-paper outputs.
# Safe to run from repo root, scripts/, or scripts/runners/.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -d "${SCRIPT_DIR}/scripts" && -d "${SCRIPT_DIR}/data" ]]; then
  ROOT="${SCRIPT_DIR}"
elif [[ -d "${SCRIPT_DIR}/../scripts" && -d "${SCRIPT_DIR}/../data" ]]; then
  ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
elif [[ -d "${SCRIPT_DIR}/../../scripts" && -d "${SCRIPT_DIR}/../../data" ]]; then
  ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
else
  echo "ERROR: could not determine repo root from ${SCRIPT_DIR}" >&2
  exit 1
fi

cd "${ROOT}"

RAW="${ROOT}/data/raw_candidate_pools"
LLAMA="${ROOT}/data/llama_transfer"
OUT="${ROOT}/outputs"

export PYTHONHASHSEED=0
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

mkdir -p \
  "${OUT}/features" \
  "${OUT}/oof" \
  "${OUT}/oof_rf" \
  "${OUT}/tables" \
  "${OUT}/figures" \
  "${OUT}/transfer" \
  "${OUT}/rich_features" \
  "${OUT}/rich_oof_semantic_strict" \
  "${OUT}/tables_semantic_strict" \
  "${OUT}/statistics" \
  "${OUT}/utility_oof_strict" \
  "${OUT}/utility_scores_strict"

echo "=== 1. Build canonical features ==="
python scripts/01_build_repairability_features.py --predictions_jsonl "${RAW}/fever_gpt_candidate_pool.jsonl" --dataset FEVER --out_csv "${OUT}/features/fever_features.csv"
python scripts/01_build_repairability_features.py --predictions_jsonl "${RAW}/simpleqa_gpt_candidate_pool.jsonl" --dataset SimpleQA --out_csv "${OUT}/features/simpleqa_features.csv"
python scripts/01_build_repairability_features.py --predictions_jsonl "${RAW}/truthfulqa_gpt_candidate_pool.jsonl" --dataset TruthfulQA --out_csv "${OUT}/features/truthfulqa_features.csv"
python scripts/01_build_repairability_features.py --predictions_jsonl "${RAW}/mmlu_gpt_candidate_pool_3000.jsonl" --dataset MMLU --out_csv "${OUT}/features/mmlu_features.csv"

echo "=== 2. Train canonical OOF logistic predictors ==="
for ds in fever simpleqa truthfulqa mmlu; do
  for fg in uncertainty diversity uncertainty_plus_diversity all_no_answer_length all_prefallback; do
    python scripts/02_train_repairability_predictor_oof.py \
      --features_csv "${OUT}/features/${ds}_features.csv" \
      --dataset "${ds}" \
      --out_dir "${OUT}/oof" \
      --target repair \
      --model logistic \
      --feature_group "${fg}" \
      --folds 5 \
      --seed 7
  done
done

echo "=== 3. Train canonical RF predictors ==="
for ds in fever simpleqa truthfulqa mmlu; do
  python scripts/02_train_repairability_predictor_oof.py \
    --features_csv "${OUT}/features/${ds}_features.csv" \
    --dataset "${ds}" \
    --out_dir "${OUT}/oof_rf" \
    --target repair \
    --model rf \
    --feature_group all_no_answer_length \
    --folds 5 \
    --seed 7
done

echo "=== 4. Build rich structural features ==="
python scripts/rich_features/build_rich_features_no_api.py \
  --features_dir "${OUT}/features" \
  --raw_dir "${RAW}" \
  --out_dir "${OUT}/rich_features"

echo "=== 5. Strict structural experiments, summary, importance, MMLU breakdown ==="
# This replaces the partial manual strict block and the non-strict semantic runner.
bash scripts/runners/reproduce_strict_structural_experiment.sh

echo "=== 6. Bootstrap strict structural AUROC gains ==="
bash scripts/runners/run_bootstrap_strict_structural_significance.sh
python scripts/analysis/make_strict_structural_significance_table.py \
  --csv "${OUT}/statistics/strict_structural_auc_diffs.csv" \
  --out_tex "${OUT}/tables_semantic_strict/strict_structural_auc_diff_table.tex" \
  --out_csv "${OUT}/tables_semantic_strict/strict_structural_auc_diff_table.csv"

echo "=== 7. Canonical metric verification ==="
python scripts/04_verify_repairability_metrics.py \
  --oof_dir "${OUT}/oof" \
  --out_csv "${OUT}/tables/verified_repairability_metrics_logistic.csv"
python scripts/04_verify_repairability_metrics.py \
  --oof_dir "${OUT}/oof_rf" \
  --out_csv "${OUT}/tables/verified_repairability_metrics_rf.csv"

echo "=== 8. Legacy budgeted routing bootstrap ==="
python scripts/05_bootstrap_budgeted_routing.py \
  --oof_dir "${OUT}/oof" \
  --out_csv "${OUT}/tables/budgeted_routing_bootstrap.csv" \
  --out_tex "${OUT}/tables/table10_budgeted_routing_bootstrap.tex" \
  --n_boot 5000 \
  --seed 7

echo "=== 9. Transfer tables ==="
python scripts/06_regenerate_transfer_tables.py \
  --gpt_features_dir "${OUT}/features" \
  --llama_features_dir "${LLAMA}" \
  --out_dir "${OUT}/tables"

echo "=== 10. Legacy feature importance ==="
python scripts/07_feature_importance.py \
  --features_csv "${OUT}/features/mmlu_features.csv" \
  --dataset MMLU \
  --feature_group all_no_answer_length \
  --top_k 7 \
  --out_csv "${OUT}/tables/table13_mmlu_feature_importance.csv" \
  --out_tex "${OUT}/tables/table13_mmlu_feature_importance.tex"

echo "=== 11. Figures ==="
for ds in fever simpleqa truthfulqa mmlu; do
  python scripts/08_plot_score_distributions.py \
    --oof_csv "${OUT}/oof/${ds}_all_no_answer_length_logistic_repair_oof.csv" \
    --dataset "${ds}" \
    --out_png "${OUT}/figures/repairability_distribution_${ds}.png"
  python scripts/09_plot_repairability_reliability.py \
    --oof_csv "${OUT}/oof/${ds}_all_no_answer_length_logistic_repair_oof.csv" \
    --dataset "${ds}" \
    --out_png "${OUT}/figures/repairability_reliability_${ds}.png"
done

echo "=== 12. Utility-aware routing: repair/hurt predictors ==="
bash scripts/runners/run_repair_hurt_utility_experiments.sh

echo "=== 13. Utility-aware routing: build P(repair)-P(hurt) scores ==="
python scripts/analysis/build_predicted_utility_scores.py \
  --oof_dir "${OUT}/utility_oof_strict" \
  --out_dir "${OUT}/utility_scores_strict" \
  --model logistic
python scripts/analysis/build_predicted_utility_scores.py \
  --oof_dir "${OUT}/utility_oof_strict" \
  --out_dir "${OUT}/utility_scores_strict" \
  --model rf

echo "=== 14. Utility-aware routing: non-bootstrap budget table ==="
python scripts/analysis/evaluate_utility_budget_routing.py \
  --utility_dir "${OUT}/utility_scores_strict" \
  --features_dir "${OUT}/rich_features" \
  --model logistic \
  --out_csv "${OUT}/utility_scores_strict/utility_budget_routing_logistic.csv"
python scripts/analysis/evaluate_utility_budget_routing.py \
  --utility_dir "${OUT}/utility_scores_strict" \
  --features_dir "${OUT}/rich_features" \
  --model rf \
  --out_csv "${OUT}/utility_scores_strict/utility_budget_routing_rf.csv"

echo "=== 15. Utility-aware routing: paired bootstrap CIs ==="
bash scripts/runners/run_utility_budget_bootstrap.sh
python scripts/analysis/make_utility_budget_table.py \
  --csv "${OUT}/utility_scores_strict/utility_budget_routing_bootstrap.csv" \
  --model logistic \
  --out_tex "${OUT}/tables_semantic_strict/utility_budget_routing_logistic_table.tex" \
  --out_csv "${OUT}/tables_semantic_strict/utility_budget_routing_logistic_table.csv"
python scripts/analysis/make_utility_budget_table.py \
  --csv "${OUT}/utility_scores_strict/utility_budget_routing_bootstrap.csv" \
  --model rf \
  --out_tex "${OUT}/tables_semantic_strict/utility_budget_routing_rf_table.tex" \
  --out_csv "${OUT}/tables_semantic_strict/utility_budget_routing_rf_table.csv"

echo "=== 16. MMLU domain figure/table from strict RF breakdown ==="
python scripts/plots/plot_mmlu_domain_breakdown.py \
  --csv "${OUT}/mmlu_breakdown_strict_rf/mmlu_domain_breakdown.csv" \
  --out_png "${OUT}/figures/mmlu_domain_breakdown_rf.png" \
  --out_pdf "${OUT}/figures/mmlu_domain_breakdown_rf.pdf"
python scripts/analysis/make_mmlu_domain_table.py \
  --csv "${OUT}/mmlu_breakdown_strict_rf/mmlu_domain_breakdown.csv" \
  --out_tex "${OUT}/tables_semantic_strict/mmlu_domain_breakdown_rf_table.tex" \
  --out_csv "${OUT}/tables_semantic_strict/mmlu_domain_breakdown_rf_table.csv"

echo "=== 17. Post-run sanity checks ==="
test -f "${OUT}/tables_semantic_strict/semantic_no_answer_summary.csv"
test -f "${OUT}/tables_semantic_strict/strict_structural_auc_diff_table.csv"
test -f "${OUT}/utility_scores_strict/utility_budget_routing_bootstrap.csv"
test -f "${OUT}/tables_semantic_strict/utility_budget_routing_rf_table.csv"
test -f "${OUT}/tables_semantic_strict/utility_budget_routing_logistic_table.csv"

echo "=== 18. Three Predictor Decomposition ==="
bash scripts/runners/run_three_predictor_decomposition.sh

echo "=== 19. Phase 3: additional routing baselines and content features ==="
bash scripts/runners/run_additional_baselines_experiment.sh


echo "=== DONE ==="
echo "Outputs written to: ${OUT}"
echo "Key utility table: ${OUT}/tables_semantic_strict/utility_budget_routing_rf_table.csv"
