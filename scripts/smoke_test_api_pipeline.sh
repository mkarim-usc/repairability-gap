#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA="$ROOT/data/prepared_smoke"
RAW="$ROOT/data/raw_candidate_pools_smoke"

mkdir -p "$DATA" "$RAW"

python "$ROOT/scripts/00_prepare_datasets.py" \
  --out_dir "$DATA" \
  --fever_n 20 \
  --simpleqa_n 20 \
  --truthfulqa_n 20 \
  --mmlu_n 20 \
  --seed 7

python "$ROOT/scripts/00_run_gpt_candidate_pool.py" \
  --dataset mmlu \
  --input_csv "$DATA/mmlu.csv" \
  --out_jsonl "$RAW/mmlu_gpt_smoke.jsonl" \
  --k 2 \
  --temperature 0.7 \
  --limit 20 \
  --seed 7

echo "Smoke test complete: $RAW/mmlu_gpt_smoke.jsonl"
