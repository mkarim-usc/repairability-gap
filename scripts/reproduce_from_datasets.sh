#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

DATA="$ROOT/data/prepared"
RAW="$ROOT/data/raw_candidate_pools"
OUT="$ROOT/outputs"

mkdir -p "$DATA" "$RAW" "$OUT"

if [ -z "${OPENAI_API_KEY:-}" ]; then
  echo "ERROR: OPENAI_API_KEY is not set."
  echo "Run: export OPENAI_API_KEY='your_key'"
  exit 1
fi

export GPT_BASE_MODEL="${GPT_BASE_MODEL:-gpt-4o-mini}"
export GPT_STRONG_MODEL="${GPT_STRONG_MODEL:-gpt-4o}"

echo "=== 1. Prepare datasets ==="

python "$ROOT/scripts/00_prepare_datasets.py" \
  --out_dir "$DATA" \
  --fever_n 3000 \
  --simpleqa_n 3000 \
  --truthfulqa_n -1 \
  --mmlu_n 3000 \
  --seed 7

echo "=== 2. Run GPT candidate-pool generation ==="

python "$ROOT/scripts/00_run_gpt_candidate_pool.py" \
  --dataset fever \
  --input_csv "$DATA/fever.csv" \
  --out_jsonl "$RAW/fever_gpt_candidate_pool.jsonl" \
  --base_model "$GPT_BASE_MODEL" \
  --strong_model "$GPT_STRONG_MODEL" \
  --k 5 \
  --temperature 0.7 \
  --seed 7

python "$ROOT/scripts/00_run_gpt_candidate_pool.py" \
  --dataset simpleqa \
  --input_csv "$DATA/simpleqa.csv" \
  --out_jsonl "$RAW/simpleqa_gpt_candidate_pool.jsonl" \
  --base_model "$GPT_BASE_MODEL" \
  --strong_model "$GPT_STRONG_MODEL" \
  --k 5 \
  --temperature 0.7 \
  --seed 7

python "$ROOT/scripts/00_run_gpt_candidate_pool.py" \
  --dataset truthfulqa_mc \
  --input_csv "$DATA/truthfulqa_mc.csv" \
  --out_jsonl "$RAW/truthfulqa_gpt_candidate_pool.jsonl" \
  --base_model "$GPT_BASE_MODEL" \
  --strong_model "$GPT_STRONG_MODEL" \
  --k 5 \
  --temperature 0.7 \
  --seed 7

python "$ROOT/scripts/00_run_gpt_candidate_pool.py" \
  --dataset mmlu \
  --input_csv "$DATA/mmlu.csv" \
  --out_jsonl "$RAW/mmlu_gpt_candidate_pool_3000.jsonl" \
  --base_model "$GPT_BASE_MODEL" \
  --strong_model "$GPT_STRONG_MODEL" \
  --k 5 \
  --temperature 0.7 \
  --seed 7

echo "=== 3. Run downstream paper reproduction ==="

"$ROOT/scripts/reproduce_paper.sh"
