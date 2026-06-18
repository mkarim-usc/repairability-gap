# Llama Cross-Family Dataset Files

These files were created from the uploaded datasets:
- fever_test_500.jsonl
- simpleqa_llmselector_test_500.jsonl
- truthfulqa_mc_test.jsonl

Use these for the Llama cross-family experiment so the evaluation uses the same examples as the GPT-4o/GPT-4o-mini experiments.

## Recommended files for first Llama experiment

FEVER smoke test:
`fever_50_smoke_for_llama.csv`

FEVER full small validation:
`fever_300_for_llama.csv`

SimpleQA smoke test:
`simpleqa_50_smoke_for_llama.csv`

SimpleQA full small validation:
`simpleqa_300_for_llama.csv`

TruthfulQA is included for completeness, but I recommend **not** using it for the first cross-family repairability validation because your current paper demotes TruthfulQA from learned repairability routing due to sparse repair positives.

## Required columns

### FEVER
- `id`
- `dataset`
- `claim`
- `label`
- `answer_gold`
- `question`

### SimpleQA
- `id`
- `dataset`
- `question`
- `answer`
- `answer_gold`
- `query`

### TruthfulQA MC
- `id`
- `dataset`
- `raw_question`
- `question`
- `choices_json`
- `answer`
- `answer_gold`
- `answer_gold_text`

## Counts

- FEVER: 500 examples
- SimpleQA: 500 examples
- TruthfulQA MC: 300 examples
