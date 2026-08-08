#!/usr/bin/env bash
set -euo pipefail

# Reproduce strict pre-fallback structural repairability experiment.
#
# This script:
# 1. Runs standard and strict structural repairability prediction.
# 2. Generates summary tables.
# 3. Generates feature-importance tables.
# 4. Attaches MMLU subject/domain metadata.
# 5. Runs MMLU subject/domain breakdown.
#
# Expected aggregate strict results:
# FEVER      standard ~0.558, strict best ~0.633
# SimpleQA   standard ~0.529, strict best ~0.597
# TruthfulQA standard ~0.538, strict best ~0.654
# MMLU       standard ~0.568, strict best ~0.693

export PYTHONHASHSEED=0
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

SEED=7
FOLDS=5

OUT_DIR="outputs/rich_oof_semantic_strict"
TABLE_DIR="outputs/tables_semantic_strict"

MMLU_SUBJECT_FEATURES="outputs/rich_features/mmlu_rich_features_with_subject.csv"
MMLU_SUBJECT_OUT="outputs/rich_oof_semantic_strict_mmlu_subject"
MMLU_BREAKDOWN_LOGISTIC="outputs/mmlu_breakdown_strict_logistic"
MMLU_BREAKDOWN_RF="outputs/mmlu_breakdown_strict_rf"

echo "============================================================"
echo "Strict structural repairability reproducibility run"
echo "============================================================"
echo "Repo: $(pwd)"
echo "Python: $(python --version)"
echo "Seed: ${SEED}"
echo "Folds: ${FOLDS}"
echo

echo "Checking required files..."
for f in \
  "scripts/modeling/train_rich_repairability_oof.py" \
  "scripts/analysis/summarize_semantic_no_answer_results.py" \
  "scripts/analysis/inspect_semantic_feature_importance.py" \
  "scripts/analysis/attach_mmlu_subject_metadata.py" \
  "scripts/analysis/mmlu_subject_domain_breakdown.py" \
  "outputs/rich_features/fever_rich_features.csv" \
  "outputs/rich_features/simpleqa_rich_features.csv" \
  "outputs/rich_features/truthfulqa_rich_features.csv" \
  "outputs/rich_features/mmlu_rich_features.csv" \
  "data/raw_candidate_pools/mmlu_gpt_candidate_pool_3000.jsonl"
do
  if [ ! -f "$f" ]; then
    echo "ERROR: missing required file: $f" >&2
    exit 1
  fi
done

echo "Cleaning output directories..."
rm -rf "${OUT_DIR}" "${TABLE_DIR}" "${MMLU_SUBJECT_OUT}" "${MMLU_BREAKDOWN_LOGISTIC}" "${MMLU_BREAKDOWN_RF}"
mkdir -p "${OUT_DIR}" "${TABLE_DIR}" "${MMLU_SUBJECT_OUT}" "${MMLU_BREAKDOWN_LOGISTIC}" "${MMLU_BREAKDOWN_RF}"

echo
echo "============================================================"
echo "Step 1: Run aggregate strict structural experiments"
echo "============================================================"

FEATURE_GROUP_LIST="
standard
question_only
standard_plus_question
rich_semantic_no_answer
baseline_answer_safe
label_artifacts_only
candidate_only
"

DATASET_CSV_PAIRS="
fever outputs/rich_features/fever_rich_features.csv
simpleqa outputs/rich_features/simpleqa_rich_features.csv
truthfulqa outputs/rich_features/truthfulqa_rich_features.csv
mmlu outputs/rich_features/mmlu_rich_features.csv
"

set -- ${DATASET_CSV_PAIRS}

while [ "$#" -gt 0 ]; do
  dataset="$1"
  csv="$2"
  shift 2

  echo
  echo "------------------------------------------------------------"
  echo "Dataset: ${dataset}"
  echo "CSV: ${csv}"
  echo "------------------------------------------------------------"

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
done

echo
echo "============================================================"
echo "Step 2: Summarize aggregate results"
echo "============================================================"

python scripts/analysis/summarize_semantic_no_answer_results.py \
  --metrics_csv "${OUT_DIR}/all_metrics.csv" \
  --out_dir "${TABLE_DIR}"

echo
echo "Aggregate summary:"
cat "${TABLE_DIR}/semantic_no_answer_summary.csv"

echo
echo "============================================================"
echo "Step 3: Feature importance"
echo "============================================================"

python scripts/analysis/inspect_semantic_feature_importance.py \
  --in_dir "${OUT_DIR}" \
  --out_dir "${TABLE_DIR}" \
  --model logistic \
  --top_k 20

python scripts/analysis/inspect_semantic_feature_importance.py \
  --in_dir "${OUT_DIR}" \
  --out_dir "${TABLE_DIR}" \
  --model rf \
  --top_k 20

echo
echo "============================================================"
echo "Step 4: Attach MMLU subject metadata"
echo "============================================================"

python scripts/analysis/attach_mmlu_subject_metadata.py \
  --features_csv outputs/rich_features/mmlu_rich_features.csv \
  --raw_jsonl data/raw_candidate_pools/mmlu_gpt_candidate_pool_3000.jsonl \
  --out_csv "${MMLU_SUBJECT_FEATURES}"

# Fill broad domain labels deterministically.
# The attach script adds subject and domain, but domain may be empty in the raw JSONL.
# This step maps MMLU subjects into broad groups so domain breakdown is reproducible.
python - <<'PY'
from pathlib import Path
import pandas as pd

path = Path("outputs/rich_features/mmlu_rich_features_with_subject.csv")
df = pd.read_csv(path)

domain_map = {
    # STEM
    "abstract_algebra": "STEM",
    "anatomy": "STEM",
    "astronomy": "STEM",
    "college_biology": "STEM",
    "college_chemistry": "STEM",
    "college_computer_science": "STEM",
    "college_mathematics": "STEM",
    "college_physics": "STEM",
    "computer_security": "STEM",
    "conceptual_physics": "STEM",
    "electrical_engineering": "STEM",
    "elementary_mathematics": "STEM",
    "high_school_biology": "STEM",
    "high_school_chemistry": "STEM",
    "high_school_computer_science": "STEM",
    "high_school_mathematics": "STEM",
    "high_school_physics": "STEM",
    "high_school_statistics": "STEM",
    "machine_learning": "STEM",

    # Humanities
    "formal_logic": "Humanities",
    "high_school_european_history": "Humanities",
    "high_school_us_history": "Humanities",
    "high_school_world_history": "Humanities",
    "international_law": "Humanities",
    "jurisprudence": "Humanities",
    "logical_fallacies": "Humanities",
    "moral_disputes": "Humanities",
    "moral_scenarios": "Humanities",
    "philosophy": "Humanities",
    "prehistory": "Humanities",
    "professional_law": "Humanities",
    "world_religions": "Humanities",

    # Social sciences
    "econometrics": "Social Sciences",
    "high_school_geography": "Social Sciences",
    "high_school_government_and_politics": "Social Sciences",
    "high_school_macroeconomics": "Social Sciences",
    "high_school_microeconomics": "Social Sciences",
    "high_school_psychology": "Social Sciences",
    "human_sexuality": "Social Sciences",
    "professional_psychology": "Social Sciences",
    "public_relations": "Social Sciences",
    "security_studies": "Social Sciences",
    "sociology": "Social Sciences",
    "us_foreign_policy": "Social Sciences",

    # Other
    "business_ethics": "Other",
    "clinical_knowledge": "Other",
    "college_medicine": "Other",
    "global_facts": "Other",
    "human_aging": "Other",
    "management": "Other",
    "marketing": "Other",
    "medical_genetics": "Other",
    "miscellaneous": "Other",
    "nutrition": "Other",
    "professional_accounting": "Other",
    "professional_medicine": "Other",
    "virology": "Other",
}

def norm(x):
    if pd.isna(x):
        return "unknown"
    return str(x).strip().lower().replace(" ", "_").replace("-", "_")

df["subject"] = df["subject"].map(norm)
df["domain"] = df["subject"].map(domain_map).fillna("Unknown")

df.to_csv(path, index=False)

print("Wrote domain labels into", path)
print(df["domain"].value_counts(dropna=False).to_string())
PY

echo
echo "============================================================"
echo "Step 5: Re-run MMLU OOF with subject/domain metadata"
echo "============================================================"

python scripts/modeling/train_rich_repairability_oof.py \
  --features_csv "${MMLU_SUBJECT_FEATURES}" \
  --dataset mmlu \
  --target repair \
  --model logistic \
  --feature_group standard \
  --out_dir "${MMLU_SUBJECT_OUT}" \
  --folds "${FOLDS}" \
  --seed "${SEED}"

python scripts/modeling/train_rich_repairability_oof.py \
  --features_csv "${MMLU_SUBJECT_FEATURES}" \
  --dataset mmlu \
  --target repair \
  --model logistic \
  --feature_group rich_semantic_no_answer \
  --out_dir "${MMLU_SUBJECT_OUT}" \
  --folds "${FOLDS}" \
  --seed "${SEED}"

python scripts/modeling/train_rich_repairability_oof.py \
  --features_csv "${MMLU_SUBJECT_FEATURES}" \
  --dataset mmlu \
  --target repair \
  --model rf \
  --feature_group rich_semantic_no_answer \
  --out_dir "${MMLU_SUBJECT_OUT}" \
  --folds "${FOLDS}" \
  --seed "${SEED}"

echo
echo "============================================================"
echo "Step 6: MMLU subject/domain breakdown"
echo "============================================================"

python scripts/analysis/mmlu_subject_domain_breakdown.py \
  --oof_dir "${MMLU_SUBJECT_OUT}" \
  --features_csv "${MMLU_SUBJECT_FEATURES}" \
  --standard_model logistic \
  --semantic_model logistic \
  --out_dir "${MMLU_BREAKDOWN_LOGISTIC}" \
  --min_n 20

python scripts/analysis/mmlu_subject_domain_breakdown.py \
  --oof_dir "${MMLU_SUBJECT_OUT}" \
  --features_csv "${MMLU_SUBJECT_FEATURES}" \
  --standard_model logistic \
  --semantic_model rf \
  --out_dir "${MMLU_BREAKDOWN_RF}" \
  --min_n 20

echo
echo "============================================================"
echo "Final output files"
echo "============================================================"
echo "Aggregate metrics:        ${OUT_DIR}/all_metrics.csv"
echo "Aggregate summary:        ${TABLE_DIR}/semantic_no_answer_summary.csv"
echo "Aggregate LaTeX table:    ${TABLE_DIR}/semantic_no_answer_table.tex"
echo "Logistic importance CSV:  ${TABLE_DIR}/semantic_feature_importance_top20_logistic.csv"
echo "RF importance CSV:        ${TABLE_DIR}/semantic_feature_importance_top20_rf.csv"
echo "MMLU logistic subject:    ${MMLU_BREAKDOWN_LOGISTIC}/mmlu_subject_breakdown.csv"
echo "MMLU logistic domain:     ${MMLU_BREAKDOWN_LOGISTIC}/mmlu_domain_breakdown.csv"
echo "MMLU RF subject:          ${MMLU_BREAKDOWN_RF}/mmlu_subject_breakdown.csv"
echo "MMLU RF domain:           ${MMLU_BREAKDOWN_RF}/mmlu_domain_breakdown.csv"
echo
echo "Done."
