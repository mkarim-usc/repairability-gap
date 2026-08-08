#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="outputs/utility_oof_strict"
FOLDS=5
SEED=7

rm -rf "${OUT_DIR}"
mkdir -p "${OUT_DIR}"

DATASET_CSV_PAIRS="
fever outputs/rich_features/fever_rich_features.csv
simpleqa outputs/rich_features/simpleqa_rich_features.csv
truthfulqa outputs/rich_features/truthfulqa_rich_features.csv
mmlu outputs/rich_features/mmlu_rich_features.csv
"

TARGETS="
repair
hurt
net_gain_positive
"

MODELS="
logistic
rf
"

set -- ${DATASET_CSV_PAIRS}

while [ "$#" -gt 0 ]; do
  dataset="$1"
  csv="$2"
  shift 2

  echo "============================================================"
  echo "Dataset: ${dataset}"
  echo "CSV: ${csv}"
  echo "============================================================"

  for target in ${TARGETS}; do
    for model in ${MODELS}; do
      echo "--- target=${target} model=${model}"

      python scripts/modeling/train_rich_repairability_oof.py \
        --features_csv "${csv}" \
        --dataset "${dataset}" \
        --target "${target}" \
        --model "${model}" \
        --feature_group rich_semantic_no_answer \
        --out_dir "${OUT_DIR}" \
        --folds "${FOLDS}" \
        --seed "${SEED}"
    done
  done
done

echo
echo "Done:"
echo "${OUT_DIR}/all_metrics.csv"
cat "${OUT_DIR}/all_metrics.csv"
