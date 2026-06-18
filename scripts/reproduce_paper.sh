#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

RAW="$ROOT/data/raw_candidate_pools"
LLAMA="$ROOT/data/llama_transfer"
OUT="$ROOT/outputs"

mkdir -p "$OUT/features" "$OUT/oof" "$OUT/oof_rf" "$OUT/tables" "$OUT/figures" "$OUT/transfer"

echo "=== 1. Build canonical features ==="

python "$ROOT/scripts/01_build_repairability_features.py" \
  --predictions_jsonl "$RAW/fever_gpt_candidate_pool.jsonl" \
  --dataset FEVER \
  --out_csv "$OUT/features/fever_features.csv"

python "$ROOT/scripts/01_build_repairability_features.py" \
  --predictions_jsonl "$RAW/simpleqa_gpt_candidate_pool.jsonl" \
  --dataset SimpleQA \
  --out_csv "$OUT/features/simpleqa_features.csv"

python "$ROOT/scripts/01_build_repairability_features.py" \
  --predictions_jsonl "$RAW/truthfulqa_gpt_candidate_pool.jsonl" \
  --dataset TruthfulQA \
  --out_csv "$OUT/features/truthfulqa_features.csv"

python "$ROOT/scripts/01_build_repairability_features.py" \
  --predictions_jsonl "$RAW/mmlu_gpt_candidate_pool_3000.jsonl" \
  --dataset MMLU \
  --out_csv "$OUT/features/mmlu_features.csv"

echo "=== 2. Train OOF logistic predictors ==="

for ds in fever simpleqa truthfulqa mmlu; do
  for fg in uncertainty diversity uncertainty_plus_diversity all_no_answer_length all_prefallback; do
    python "$ROOT/scripts/02_train_repairability_predictor_oof.py" \
      --features_csv "$OUT/features/${ds}_features.csv" \
      --dataset "$ds" \
      --out_dir "$OUT/oof" \
      --target repair \
      --model logistic \
      --feature_group "$fg" \
      --folds 5 \
      --seed 7
  done
done

echo "=== 3. Train OOF random forest predictors ==="

for ds in fever simpleqa truthfulqa mmlu; do
  for fg in all_no_answer_length; do
    python "$ROOT/scripts/02_train_repairability_predictor_oof.py" \
      --features_csv "$OUT/features/${ds}_features.csv" \
      --dataset "$ds" \
      --out_dir "$OUT/oof_rf" \
      --target repair \
      --model rf \
      --feature_group "$fg" \
      --folds 5 \
      --seed 7
  done
done

echo "=== 4. Verify OOF metrics ==="

python "$ROOT/scripts/04_verify_repairability_metrics.py" \
  --oof_dir "$OUT/oof" \
  --out_csv "$OUT/tables/verified_repairability_metrics_logistic.csv"

python "$ROOT/scripts/04_verify_repairability_metrics.py" \
  --oof_dir "$OUT/oof_rf" \
  --out_csv "$OUT/tables/verified_repairability_metrics_rf.csv"

echo "=== 5. Budgeted routing bootstrap ==="

python "$ROOT/scripts/05_bootstrap_budgeted_routing.py" \
  --oof_dir "$OUT/oof" \
  --out_csv "$OUT/tables/budgeted_routing_bootstrap.csv" \
  --out_tex "$OUT/tables/table10_budgeted_routing_bootstrap.tex" \
  --n_boot 5000 \
  --seed 7

echo "=== 6. Transfer tables ==="

python "$ROOT/scripts/06_regenerate_transfer_tables.py" \
  --gpt_features_dir "$OUT/features" \
  --llama_features_dir "$LLAMA" \
  --out_dir "$OUT/tables"

echo "=== 7. Feature importance ==="

python "$ROOT/scripts/07_feature_importance.py" \
  --features_csv "$OUT/features/mmlu_features.csv" \
  --dataset MMLU \
  --feature_group all_no_answer_length \
  --top_k 7 \
  --out_csv "$OUT/tables/table13_mmlu_feature_importance.csv" \
  --out_tex "$OUT/tables/table13_mmlu_feature_importance.tex"

echo "=== 8. Figures ==="

for ds in fever simpleqa truthfulqa mmlu; do
  python "$ROOT/scripts/08_plot_score_distributions.py" \
    --oof_csv "$OUT/oof/${ds}_all_no_answer_length_logistic_repair_oof.csv" \
    --dataset "$ds" \
    --out_png "$OUT/figures/repairability_distribution_${ds}.png"

  python "$ROOT/scripts/09_plot_repairability_reliability.py" \
    --oof_csv "$OUT/oof/${ds}_all_no_answer_length_logistic_repair_oof.csv" \
    --dataset "$ds" \
    --out_png "$OUT/figures/repairability_reliability_${ds}.png"
done

echo "=== DONE ==="
echo "Outputs written to: $OUT"
