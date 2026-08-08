#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="outputs/statistics"
OUT_CSV="${OUT_DIR}/strict_structural_auc_diffs.csv"
OOF_DIR="outputs/rich_oof_semantic_strict"

mkdir -p "${OUT_DIR}"
rm -f "${OUT_CSV}"

# Use the best strict structural model from your summary:
# FEVER      RF
# SimpleQA   logistic
# TruthfulQA RF
# MMLU       RF

python scripts/statistics/bootstrap_auc_difference.py \
  --baseline_oof "${OOF_DIR}/fever_repair_logistic_standard_oof.csv" \
  --challenger_oof "${OOF_DIR}/fever_repair_rf_rich_semantic_no_answer_oof.csv" \
  --dataset fever \
  --baseline_name standard_logistic \
  --challenger_name strict_structural_rf \
  --n_boot 5000 \
  --seed 7 \
  --out_csv "${OUT_CSV}"

python scripts/statistics/bootstrap_auc_difference.py \
  --baseline_oof "${OOF_DIR}/simpleqa_repair_logistic_standard_oof.csv" \
  --challenger_oof "${OOF_DIR}/simpleqa_repair_logistic_rich_semantic_no_answer_oof.csv" \
  --dataset simpleqa \
  --baseline_name standard_logistic \
  --challenger_name strict_structural_logistic \
  --n_boot 5000 \
  --seed 7 \
  --out_csv "${OUT_CSV}"

python scripts/statistics/bootstrap_auc_difference.py \
  --baseline_oof "${OOF_DIR}/truthfulqa_repair_logistic_standard_oof.csv" \
  --challenger_oof "${OOF_DIR}/truthfulqa_repair_rf_rich_semantic_no_answer_oof.csv" \
  --dataset truthfulqa \
  --baseline_name standard_logistic \
  --challenger_name strict_structural_rf \
  --n_boot 5000 \
  --seed 7 \
  --out_csv "${OUT_CSV}"

python scripts/statistics/bootstrap_auc_difference.py \
  --baseline_oof "${OOF_DIR}/mmlu_repair_logistic_standard_oof.csv" \
  --challenger_oof "${OOF_DIR}/mmlu_repair_rf_rich_semantic_no_answer_oof.csv" \
  --dataset mmlu \
  --baseline_name standard_logistic \
  --challenger_name strict_structural_rf \
  --n_boot 5000 \
  --seed 7 \
  --out_csv "${OUT_CSV}"

echo
echo "Final bootstrap results:"
cat "${OUT_CSV}"
