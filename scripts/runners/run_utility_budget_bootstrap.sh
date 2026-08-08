#!/usr/bin/env bash
set -euo pipefail

OUT_CSV="outputs/utility_scores_strict/utility_budget_routing_bootstrap.csv"
rm -f "${OUT_CSV}"

BUDGETS="0.1 0.2 0.3 0.5"
MODELS="logistic rf"

DATASETS="fever simpleqa truthfulqa mmlu"

for model in ${MODELS}; do
  for ds in ${DATASETS}; do
    for budget in ${BUDGETS}; do
      echo "dataset=${ds} model=${model} budget=${budget}"

      python scripts/statistics/bootstrap_budget_routing_difference.py \
        --features_csv "outputs/rich_features/${ds}_rich_features.csv" \
        --utility_csv "outputs/utility_scores_strict/${ds}_${model}_rich_semantic_no_answer_utility_scores.csv" \
        --dataset "${ds}" \
        --model "${model}" \
        --budget "${budget}" \
        --n_boot 5000 \
        --seed 7 \
        --out_csv "${OUT_CSV}"
    done
  done
done

echo
echo "Final utility-routing bootstrap results:"
cat "${OUT_CSV}"
