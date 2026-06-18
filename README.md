# Repairability Gap

This repository reproduces the experiments for:

**Difficulty does not necessarily imply repairability: The Repairability Gap in Uncertainty-Aware Compound AI Routing**

## Main idea

Uncertainty-aware routing assumes that uncertain examples should be escalated to a stronger fallback model. This repository studies whether those examples are actually repairable.

## Key result

Repair opportunities are abundant, but standard uncertainty and disagreement features weakly predict repairability.

| Dataset | Repairs/Hurts | Oracle Gain | Repair AUROC |
|---|---:|---:|---:|
| FEVER | 646 / 156 | +0.215 | 0.558 |
| SimpleQA | 595 / 56 | +0.198 | 0.529 |
| TruthfulQA | 107 / 13 | +0.156 | 0.538 |
| MMLU | 349 / 143 | +0.116 | 0.568 |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Outputs will be written to:

outputs/

## Data

The repository includes the candidate-pool JSONL files and Llama transfer feature files used in the paper.

Repository layout
data/raw_candidate_pools/: saved GPT candidate-pool outputs
data/llama_transfer/: Llama cross-family feature files
scripts/: reproducibility scripts
notebooks/: interactive notebooks
outputs/: generated tables and figures
paper/: paper artifacts
Notes

## Reproduction modes

### Mode A: Reproduce paper from saved candidate pools

This does not call any model APIs.

```bash
./scripts/reproduce_paper.sh


Mode B: Reproduce from datasets and model APIs

This prepares datasets, calls OpenAI models, creates candidate-pool JSONL files, and then runs all downstream analyses.

export OPENAI_API_KEY="YOUR_KEY"
export GPT_BASE_MODEL="gpt-4o-mini"
export GPT_STRONG_MODEL="gpt-4o"

./scripts/reproduce_from_datasets.sh

This mode incurs API cost and may not exactly match paper numbers if model versions change.
The repo reproduces analysis from saved candidate-pool outputs. It does not rerun paid API calls by default.


## Important recommendation

Keep the **saved JSONL candidate pools** as the official paper-reproduction path. Use the **dataset-to-API path** as an optional extension because API model behavior can change over time.

So the release should say:

```text
The paper numbers are reproduced from saved candidate-pool outputs.
The full API pipeline is provided for transparency and extension, but newly generated results may differ because hosted model behavior can change.



