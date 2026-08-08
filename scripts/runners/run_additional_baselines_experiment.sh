#!/usr/bin/env bash
set -euo pipefail

# Reproduces Phase 3 in full: five additional routing baselines (comment 4)
# and the content-feature work behind them (comment 6), plus the FEVER
# convergence analysis. Assumes Phase 2 has already run (needs
# outputs/rich_features/*.csv and outputs/utility_oof_strict/*baseline_wrong*
# for step 3's baseline-error routing) -- run
# runners/run_three_predictor_decomposition.sh first if not.
#
# Two steps make real external calls and cannot be fully unattended:
#   Step 4 (judge confidence) needs OPENAI_API_KEY and costs real API calls.
#   Step 6 (retrieval evidence) makes live Wikipedia requests and is slow
#     (~10-15 min per 3000-row dataset with the default politeness delay).
# Both are resumable if interrupted -- rerunning skips ids already logged.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${ROOT}"

OUT="${ROOT}/outputs"
RAW="${ROOT}/data/raw_candidate_pools"
DATASETS="fever simpleqa truthfulqa mmlu"

mkdir -p "${OUT}/semantic_features" "${OUT}/hybrid_routing" "${OUT}/judge_confidence" \
         "${OUT}/retrieval_evidence" "${OUT}/statistics"

echo "=== Phase 3, Step 1: semantic features (no API cost) ==="
python scripts/semantic_features/build_semantic_no_api_features.py \
  --raw_dir "${RAW}" \
  --features_dir "${OUT}/rich_features" \
  --out_dir "${OUT}/semantic_features" \
  --datasets ${DATASETS}

echo "=== Phase 3, Step 2: hybrid disagreement+confidence score (4c) ==="
python scripts/analysis/build_hybrid_threshold_score.py \
  --features_dir "${OUT}/rich_features" \
  --out_dir "${OUT}/hybrid_routing" \
  --datasets ${DATASETS}

echo "=== Phase 3, Step 3: baseline-error (4a), hybrid (4c), semantic-diversity (4d) routing ==="
for ds in ${DATASETS}; do
  python scripts/statistics/bootstrap_routing_score_vs_uncertainty.py \
    --features_csv "${OUT}/rich_features/${ds}_rich_features.csv" \
    --score_csv "${OUT}/utility_oof_strict/${ds}_baseline_wrong_rf_rich_semantic_no_answer_oof.csv" \
    --score_col y_score --score_id_col example_id \
    --dataset "${ds}" --label baseline_error_routing \
    --budgets 0.1,0.2,0.3,0.5 --n_boot 5000 --seed 7 \
    --out_csv "${OUT}/statistics/baseline_error_routing_${ds}.csv"

  python scripts/statistics/bootstrap_routing_score_vs_uncertainty.py \
    --features_csv "${OUT}/rich_features/${ds}_rich_features.csv" \
    --score_csv "${OUT}/hybrid_routing/${ds}_hybrid_score.csv" \
    --score_col hybrid_score --score_id_col id \
    --dataset "${ds}" --label hybrid_disagreement_confidence \
    --budgets 0.1,0.2,0.3,0.5 --n_boot 5000 --seed 7 \
    --out_csv "${OUT}/statistics/hybrid_routing_${ds}.csv"

  python scripts/statistics/bootstrap_routing_score_vs_uncertainty.py \
    --features_csv "${OUT}/rich_features/${ds}_rich_features.csv" \
    --score_csv "${OUT}/semantic_features/${ds}_semantic_features.csv" \
    --score_col sem_diversity --score_id_col id \
    --dataset "${ds}" --label semantic_diversity_routing \
    --budgets 0.1,0.2,0.3,0.5 --n_boot 5000 --seed 7 \
    --out_csv "${OUT}/statistics/semantic_diversity_routing_${ds}.csv"
done

echo "=== Phase 3, Step 4: judge/verifier confidence (4e, 6f) -- REAL API CALLS ==="
if [[ -z "${OPENAI_API_KEY:-}" ]]; then
  echo "OPENAI_API_KEY not set -- skipping Step 4. Set it and rerun this script" \
       "(it will skip Steps 1-3, which are already done, and resume here)."
else
  for ds in ${DATASETS}; do
    python scripts/semantic_features/build_judge_confidence_features.py \
      --raw_dir "${RAW}" --dataset "${ds}" \
      --judge_model gpt-4o-mini \
      --out_jsonl "${OUT}/judge_confidence/${ds}_judge_raw.jsonl" \
      --out_csv "${OUT}/judge_confidence/${ds}_judge_confidence.csv"
  done
fi

echo "=== Phase 3, Step 5: judge tie-break score + routing (4e) ==="
if [[ -f "${OUT}/judge_confidence/simpleqa_judge_confidence.csv" ]]; then
  for ds in ${DATASETS}; do
    python scripts/analysis/build_judge_tiebreak_score.py \
      --features_csv "${OUT}/rich_features/${ds}_rich_features.csv" \
      --judge_csv "${OUT}/judge_confidence/${ds}_judge_confidence.csv" \
      --dataset "${ds}" \
      --out_csv "${OUT}/judge_confidence/${ds}_judge_tiebreak_score.csv"

    python scripts/statistics/bootstrap_routing_score_vs_uncertainty.py \
      --features_csv "${OUT}/rich_features/${ds}_rich_features.csv" \
      --score_csv "${OUT}/judge_confidence/${ds}_judge_tiebreak_score.csv" \
      --score_col judge_tiebreak_score --score_id_col id \
      --dataset "${ds}" --label judge_verifier_routing_tiebreak \
      --budgets 0.1,0.2,0.3,0.5 --n_boot 5000 --seed 7 \
      --out_csv "${OUT}/statistics/judge_verifier_routing_tiebreak_${ds}.csv"
  done
else
  echo "No judge_confidence files found -- skipping Step 5 (depends on Step 4)."
fi

echo "=== Phase 3, Step 6: retrieval evidence (6e) -- LIVE WIKIPEDIA API CALLS, SLOW ==="
for ds in ${DATASETS}; do
  if [[ -f "${OUT}/retrieval_evidence/${ds}_retrieval_evidence.csv" ]]; then
    echo "  [skip] ${ds}: already has retrieval_evidence.csv"
    continue
  fi
  python scripts/semantic_features/build_retrieval_evidence_features.py \
    --raw_dir "${RAW}" --dataset "${ds}" \
    --out_jsonl "${OUT}/retrieval_evidence/${ds}_retrieval_raw.jsonl" \
    --out_csv "${OUT}/retrieval_evidence/${ds}_retrieval_evidence.csv"
done

echo "=== Phase 3, Step 7: retrieval evidence standalone AUROC + routing (6e) ==="
for ds in ${DATASETS}; do
  python scripts/analysis/compute_standalone_auroc.py \
    --features_csv "${OUT}/rich_features/${ds}_rich_features.csv" \
    --score_csv "${OUT}/retrieval_evidence/${ds}_retrieval_evidence.csv" \
    --score_col retrieval_evidence_frac --score_id_col id \
    --higher_score_means correct --fillna 0 \
    --label "retrieval evidence (${ds})"

  python3 -c "
import pandas as pd
ret = pd.read_csv('${OUT}/retrieval_evidence/${ds}_retrieval_evidence.csv')
ret['no_evidence_score'] = 1 - ret['retrieval_evidence_frac'].fillna(0)
ret[['id','no_evidence_score']].to_csv('${OUT}/retrieval_evidence/${ds}_routing_score.csv', index=False)
"
  python scripts/statistics/bootstrap_routing_score_vs_uncertainty.py \
    --features_csv "${OUT}/rich_features/${ds}_rich_features.csv" \
    --score_csv "${OUT}/retrieval_evidence/${ds}_routing_score.csv" \
    --score_col no_evidence_score --score_id_col id \
    --dataset "${ds}" --label retrieval_evidence_routing \
    --budgets 0.1,0.2,0.3,0.5 --n_boot 5000 --seed 7 \
    --out_csv "${OUT}/statistics/retrieval_evidence_routing_${ds}.csv"
done

echo "=== Phase 3, Step 8: FEVER convergence analysis (semantic diversity x judge confidence) ==="
if [[ -f "${OUT}/semantic_features/fever_semantic_features.csv" && -f "${OUT}/judge_confidence/fever_judge_tiebreak_score.csv" ]]; then
  python scripts/analysis/compute_routing_overlap.py \
    --features_csv "${OUT}/rich_features/fever_rich_features.csv" \
    --score_a_csv "${OUT}/semantic_features/fever_semantic_features.csv" \
    --score_a_col sem_diversity --score_a_id_col id --score_a_label semantic_diversity \
    --score_b_csv "${OUT}/judge_confidence/fever_judge_tiebreak_score.csv" \
    --score_b_col judge_tiebreak_score --score_b_id_col id --score_b_label judge_confidence \
    --budget 0.5 --dataset fever \
    | tee "${OUT}/statistics/fever_convergence_analysis.txt"
else
  echo "Missing FEVER semantic-features or judge-tiebreak file -- skipping Step 8."
fi

echo "=== Phase 3, Step 9: feature-ablation retraining (semantic/judge as classifier features) ==="
mkdir -p "${OUT}/extended_features" "${OUT}/oof_ablation"
python scripts/analysis/build_extended_features.py \
  --features_dir "${OUT}/rich_features" \
  --semantic_dir "${OUT}/semantic_features" \
  --judge_dir "${OUT}/judge_confidence" \
  --out_dir "${OUT}/extended_features" \
  --datasets ${DATASETS}
# NOTE: on FEVER, TruthfulQA, and MMLU (closed-label datasets), the
# "+semantic" and "+both" results are expected to show an inflated AUROC
# from candidate-answer-surface leakage (see the paper's Appendix on this
# ablation) -- validated as real signal only on SimpleQA, where free-text
# answers rule out that leakage mechanism. Do not report the closed-label
# numbers from this step as a genuine finding without that caveat.
for ds in ${DATASETS}; do
  if [[ ! -f "${OUT}/extended_features/${ds}_extended_features.csv" ]]; then
    echo "  [skip] ${ds}: extended_features not built (missing semantic or judge input)"
    continue
  fi
  for fg in rich_semantic_no_answer rich_semantic_plus_semantic rich_semantic_plus_judge rich_semantic_plus_both; do
    python scripts/modeling/train_rich_repairability_oof.py \
      --features_csv "${OUT}/extended_features/${ds}_extended_features.csv" \
      --dataset "${ds}" --target repair --model rf \
      --feature_group "${fg}" \
      --out_dir "${OUT}/oof_ablation" --folds 5 --seed 7
  done
done

echo "=== Phase 3, Step 10: consolidated stronger-baselines table ==="
mkdir -p "${OUT}/tables"
python scripts/analysis/build_consolidated_baselines_table.py \
  --features_dir "${OUT}/rich_features" \
  --baseline_wrong_oof_dir "${OUT}/utility_oof_strict" \
  --repair_oof_dir "${OUT}/utility_oof_strict" \
  --utility_dir "${OUT}/utility_scores_strict" \
  --model rf --budget 0.3 \
  --datasets ${DATASETS} \
  --out_csv "${OUT}/tables/consolidated_baselines_30pct.csv"

echo "=== DONE: Phase 3 ==="
echo "Key outputs: ${OUT}/statistics/*_routing_*.csv, ${OUT}/statistics/fever_convergence_analysis.txt"
echo "             ${OUT}/oof_ablation/*_metrics.csv, ${OUT}/tables/consolidated_baselines_30pct.csv"
