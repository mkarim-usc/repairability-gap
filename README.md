# Repairability Gap — Reproduction Guide

This document maps every experiment in the paper to the script(s) that produce it. It's meant to
live in the repo (not the paper), since it will need to be kept in sync with the code as scripts
are renamed or restructured.

## Environment

- Python 3.12.7, pandas 2.2.2, NumPy 1.26.4, scikit-learn 1.5.1, matplotlib 3.10.0, SciPy 1.13.1
- `PYTHONHASHSEED=0`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`
- All bootstrap CIs: 5000 resamples, seed 7. All OOF predictors: 5-fold stratified, seed 7.
- Some steps require `OPENAI_API_KEY` (judge-confidence features) and make live Wikipedia API
  calls (retrieval-evidence features). Both are resumable — rerunning skips already-completed IDs.

## Primary pipeline (canonical features → utility-aware routing → MMLU domain breakdown)

Run from repo root:

```bash
bash scripts/runners/reproduce_paper_final_fixed_claude.sh
```

This single script runs steps 1–19 in order: canonical feature building, canonical OOF
logistic/RF predictors, rich structural features, the strict-structural experiment suite,
bootstrap AUROC significance, metric verification, legacy budgeted routing, transfer tables,
feature importance, figures, utility-aware routing (repair/hurt predictors → predicted utility
scores → budget tables → bootstrap CIs), the MMLU domain figure/table, the three-predictor
decomposition, and finally Phase 3 (see below).

**Known issue:** step 18 in the current script has a typo (`cripts/runners/...` instead of
`scripts/runners/...`) and will fail as written — fix the missing `s` before running end to end.

## Phase 3: additional routing baselines (paper §13.7)

Orchestrated by:

```bash
bash scripts/runners/run_additional_baselines_experiment.sh
```

Assumes the primary pipeline has already run (needs `outputs/rich_features/*.csv` and
`outputs/utility_oof_strict/*baseline_wrong*`).

| Step | Experiment | Script(s) | Key output |
|---|---|---|---|
| 1 | Semantic candidate-diversity features | `scripts/semantic_features/build_semantic_no_api_features.py` | `outputs/semantic_features/{dataset}_semantic_features.csv` |
| 2 | Hybrid disagreement+confidence score | `scripts/analysis/build_hybrid_threshold_score.py` | `outputs/hybrid_routing/{dataset}_hybrid_score.csv` |
| 3 | Baseline-error / hybrid / semantic-diversity routing vs. uncertainty | `scripts/statistics/bootstrap_routing_score_vs_uncertainty.py` | `outputs/statistics/{baseline_error,hybrid,semantic_diversity}_routing_{dataset}.csv` |
| 4 | Judge/verifier confidence features (**real API calls**, needs `OPENAI_API_KEY`) | `scripts/semantic_features/build_judge_confidence_features.py` | `outputs/judge_confidence/{dataset}_judge_confidence.csv` |
| 5 | Judge tie-break score + routing | `scripts/analysis/build_judge_tiebreak_score.py` | `outputs/judge_confidence/{dataset}_judge_tiebreak_score.csv`; `outputs/statistics/judge_verifier_routing_tiebreak_{dataset}.csv` |
| 6 | Retrieval-evidence features (**live Wikipedia calls**, slow) | `scripts/semantic_features/build_retrieval_evidence_features.py` | `outputs/retrieval_evidence/{dataset}_retrieval_evidence.csv` |
| 7 | Retrieval-evidence standalone AUROC + routing | inline scoring + `scripts/statistics/bootstrap_routing_score_vs_uncertainty.py` | `outputs/statistics/retrieval_evidence_routing_{dataset}.csv` |
| 8 | FEVER convergence analysis (semantic diversity × judge confidence) | `scripts/analysis/compute_routing_overlap.py` | `outputs/statistics/fever_convergence_analysis.txt` |
| 9 | Semantic/judge feature ablation (paper Table 18) | `scripts/analysis/build_extended_features.py` → `scripts/modeling/train_rich_repairability_oof.py` | `outputs/oof_ablation/*_metrics.csv` |
| 10 | Consolidated stronger-baselines table (paper Table 17) | `scripts/analysis/build_consolidated_baselines_table.py` | `outputs/tables/consolidated_baselines_30pct.csv` |

**Caveat baked into step 9:** on FEVER, TruthfulQA, and MMLU (closed-label datasets), the
`+semantic` and `+both` feature-ablation results are expected to show inflated AUROC from
candidate-answer-surface leakage — validated as a real signal only on SimpleQA, where free-text
answers rule out that leakage mechanism. Do not report the closed-label numbers from this step
as a genuine finding without that caveat (see paper §13.7 for the full audit).

## SimpleQA grading-robustness check (paper §13.8)

Not part of either runner above — run manually, in order:

```bash
python scripts/robustness/regrade_simpleqa_official.py \
  --raw_jsonl data/raw_candidate_pools/simpleqa_gpt_candidate_pool.jsonl \
  --grader_model gpt-4o-mini \
  --out_jsonl outputs/robustness/simpleqa_regrade_raw.jsonl \
  --out_csv outputs/robustness/simpleqa_regrade.csv

python scripts/robustness/compare_grading_regrade.py \
  --features_csv outputs/rich_features/simpleqa_rich_features.csv \
  --regrade_csv outputs/robustness/simpleqa_regrade.csv \
  --out_csv outputs/robustness/simpleqa_regrade_comparison.csv
```

This recomputes baseline/strong accuracy, repairs, hurts, repair:hurt ratio, and oracle gain
under the official semantic grader (Wei et al., 2024), and prints a STABLE / MODERATE SHIFT /
LARGE SHIFT recommendation based on how much the core numbers move.

**Note:** the manual check that the flipped baseline/fallback answers are genuine formatting
equivalences (rather than grader error) was a 50-example spot-check, not an exhaustive review of
all ~405 flipped cases. If a full review is later performed, update paper §13.8 accordingly.

If the shift is large enough to warrant it, regenerate SimpleQA's features under the new
correctness labels and rerun the full utility pipeline:

```bash
python scripts/apply_regrade_to_features.py \
  --features_csv outputs/rich_features/simpleqa_rich_features.csv \
  --regrade_csv outputs/robustness/simpleqa_regrade.csv \
  --out_csv outputs/rich_features_regraded/simpleqa_rich_features.csv
```

Then rerun steps 12–15 of `reproduce_paper_final_fixed_claude.sh` (repair/hurt predictors →
predicted utility scores → budget routing → bootstrap CIs), pointing at
`outputs/rich_features_regraded/simpleqa_rich_features.csv` instead of the original features file.

## Not yet a standalone script

The FEVER semantic-diversity label-reconstruction audit (99.8% label-recovery accuracy from
embedding features alone; within-predicted-label AUROC collapse to 0.404–0.571; paper §13.7) was
run as an ad hoc analysis and is not currently a committed script. If reproducing this audit,
add it here as its own entry.
