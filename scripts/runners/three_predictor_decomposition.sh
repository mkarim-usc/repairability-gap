#!/usr/bin/env bash
set -euo pipefail

# Reproduces the three-predictor utility decomposition experiment
# (professor comment 5 / paper Section 13.6). Assumes rich_features and the
# direct two-predictor utility scores already exist -- run this AFTER
# reproduce_paper_final_fixed.sh's steps 4 and 13 (or the full script).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${ROOT}"

OUT="${ROOT}/outputs"
mkdir -p "${OUT}/utility_scores_composed" "${OUT}/statistics"

echo "=== Three-predictor decomposition: train baseline_wrong / fallback_correct ==="
for ds in fever simpleqa truthfulqa mmlu; do
  for target in baseline_wrong fallback_correct; do
    for model in logistic rf; do
      python scripts/modeling/train_rich_repairability_oof.py \
        --features_csv "${OUT}/rich_features/${ds}_rich_features.csv" \
        --dataset "${ds}" --target "${target}" --model "${model}" \
        --feature_group rich_semantic_no_answer \
        --out_dir "${OUT}/utility_oof_strict" --folds 5 --seed 7
    done
  done
done

echo "=== Three-predictor decomposition: compose utility scores ==="
python scripts/analysis/build_composed_utility_scores.py \
  --oof_dir "${OUT}/utility_oof_strict" \
  --out_dir "${OUT}/utility_scores_composed" \
  --model rf --feature_group rich_semantic_no_answer

echo "=== Three-predictor decomposition: head-to-head vs direct 2-predictor ==="
for ds in fever simpleqa truthfulqa mmlu; do
  python scripts/statistics/bootstrap_two_utility_scores_difference.py \
    --features_csv "${OUT}/rich_features/${ds}_rich_features.csv" \
    --direct_utility_csv "${OUT}/utility_scores_strict/${ds}_rf_rich_semantic_no_answer_utility_scores.csv" \
    --composed_utility_csv "${OUT}/utility_scores_composed/${ds}_rf_rich_semantic_no_answer_utility_scores_composed.csv" \
    --dataset "${ds}" --budgets 0.1,0.2,0.3,0.5 --n_boot 5000 --seed 7 \
    --out_csv "${OUT}/statistics/three_predictor_vs_direct_${ds}.csv"
done

echo "=== DONE: three-predictor decomposition ==="
echo "Key outputs: ${OUT}/statistics/three_predictor_vs_direct_{fever,simpleqa,truthfulqa,mmlu}.csv"
