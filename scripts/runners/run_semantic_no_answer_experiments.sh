#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="outputs/rich_oof_semantic"
FOLDS=5
SEED=7

mkdir -p "${OUT_DIR}"

FEATURE_GROUP_LIST="
standard
question_only
candidate_only
standard_plus_question
standard_plus_candidate
rich_semantic_no_answer
baseline_answer_safe
label_artifacts_only
"

DATASET_CSV_PAIRS="
fever outputs/rich_features/fever_rich_features.csv
simpleqa outputs/rich_features/simpleqa_rich_features.csv
truthfulqa outputs/rich_features/truthfulqa_rich_features.csv
mmlu outputs/rich_features/mmlu_rich_features.csv
"

echo "Using bash: $BASH_VERSION"
echo "Output directory: ${OUT_DIR}"
echo

set -- ${DATASET_CSV_PAIRS}

while [ "$#" -gt 0 ]; do
  dataset="$1"
  csv="$2"
  shift 2

  echo "============================================================"
  echo "Dataset: ${dataset}"
  echo "CSV: ${csv}"
  echo "============================================================"

  if [ ! -f "${csv}" ]; then
    echo "ERROR: missing CSV: ${csv}" >&2
    exit 1
  fi

  for feature_group in ${FEATURE_GROUP_LIST}; do
    echo "--- logistic / ${feature_group}"
    python scripts/modeling/train_rich_repairability_oof.py \
      --features_csv "${csv}" \
      --dataset "${dataset}" \
      --target repair \
      --model logistic \
      --feature_group "${feature_group}" \
      --out_dir "${OUT_DIR}" \
      --folds "${FOLDS}" \
      --seed "${SEED}"
  done

  echo "--- RF / rich_semantic_no_answer"
  python scripts/modeling/train_rich_repairability_oof.py \
    --features_csv "${csv}" \
    --dataset "${dataset}" \
    --target repair \
    --model rf \
    --feature_group rich_semantic_no_answer \
    --out_dir "${OUT_DIR}" \
    --folds "${FOLDS}" \
    --seed "${SEED}"

  echo
done

echo "Done. Combined metrics:"
echo "${OUT_DIR}/all_metrics.csv"
