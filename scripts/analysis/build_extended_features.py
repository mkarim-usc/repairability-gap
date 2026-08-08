#!/usr/bin/env python3
"""
Merge semantic-diversity and judge-confidence features into the rich
(structural) feature set, so the repair/hurt/baseline-wrong predictors can be
retrained WITH them and compared to structural-only -- the feature-ablation
question, distinct from (and complementary to) treating these signals as
standalone routing scores (Phase 3's 4d/4e).

This directly extends Table 10's ablation logic (uncertainty -> structural)
one step further: structural -> structural+semantic -> structural+judge ->
structural+both.

Output columns added to each row (beyond the existing rich_features columns):
  sem_pairwise_sim_mean, sem_pairwise_sim_min, sem_diversity,
  sem_top2_similarity, sem_top2_entailment, sem_top2_contradiction,
  sem_top2_mutually_excl   (from build_semantic_no_api_features.py)
  judge_confidence          (from build_judge_confidence_features.py)

NaN handling (documented, not silently imputed):
  - sem_top2_* are NaN when an example has only one distinct baseline answer
    (no second candidate to compare against). Filled with neutral defaults:
    sem_top2_similarity <- sem_pairwise_sim_mean (best available estimate of
      how similar this example's candidates are to each other)
    sem_top2_entailment <- 0, sem_top2_contradiction <- 0,
      sem_top2_mutually_excl <- 0 (no basis to claim either relation)
  - Semantic features for FEVER/TruthfulQA/MMLU include the NLI-derived
    columns (entailment/contradiction/mutually_excl) even though \u00a713.7 of
    the paper documents these as unreliable (saturated at 100% contradiction)
    for those three datasets. They are left in rather than dropped so the
    ablation itself can show whether a near-constant, low-information column
    hurts, helps, or is ignored by the classifier -- removing it a priori
    would be an assumption, not a finding.

Usage:
python scripts/analysis/build_extended_features.py \
  --features_dir outputs/rich_features \
  --semantic_dir outputs/semantic_features \
  --judge_dir outputs/judge_confidence \
  --out_dir outputs/extended_features \
  --datasets fever simpleqa truthfulqa mmlu
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SEM_TOP2_COLS = ["sem_top2_similarity", "sem_top2_entailment", "sem_top2_contradiction", "sem_top2_mutually_excl"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features_dir", required=True)
    parser.add_argument("--semantic_dir", required=True)
    parser.add_argument("--judge_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--datasets", nargs="+", default=["fever", "simpleqa", "truthfulqa", "mmlu"])
    args = parser.parse_args()

    features_dir = Path(args.features_dir)
    semantic_dir = Path(args.semantic_dir)
    judge_dir = Path(args.judge_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = []
    for ds in args.datasets:
        feat_path = features_dir / f"{ds}_rich_features.csv"
        sem_path = semantic_dir / f"{ds}_semantic_features.csv"
        judge_path = judge_dir / f"{ds}_judge_confidence.csv"

        missing = [p for p in [feat_path, sem_path, judge_path] if not p.exists()]
        if missing:
            print(f"[skip] {ds}: missing {[str(m) for m in missing]}")
            continue

        feat = pd.read_csv(feat_path)
        sem = pd.read_csv(sem_path)
        judge = pd.read_csv(judge_path)

        n0 = len(feat)
        merged = feat.merge(sem, on="id", how="inner").merge(judge, on="id", how="inner")
        if len(merged) != n0:
            raise ValueError(
                f"{ds}: merge lost rows (features={n0}, after merge={len(merged)}). "
                f"semantic/judge files must cover every id in the features file."
            )

        # Documented NaN handling -- see module docstring.
        merged["sem_top2_similarity"] = merged["sem_top2_similarity"].fillna(merged["sem_diversity"].apply(lambda d: 1 - d if pd.notna(d) else np.nan))
        for col in ["sem_top2_entailment", "sem_top2_contradiction", "sem_top2_mutually_excl"]:
            merged[col] = merged[col].fillna(0.0)

        remaining_nan = merged[["sem_pairwise_sim_mean", "sem_pairwise_sim_min", "sem_diversity"] + SEM_TOP2_COLS + ["judge_confidence"]].isna().sum()
        if remaining_nan.sum() > 0:
            raise ValueError(f"{ds}: unexpected remaining NaN after fill:\n{remaining_nan[remaining_nan > 0]}")

        out_path = out_dir / f"{ds}_extended_features.csv"
        merged.to_csv(out_path, index=False)

        summary.append({"dataset": ds, "n": len(merged), "n_columns": len(merged.columns), "out_csv": str(out_path)})
        print(f"[{ds}] wrote {out_path} ({len(merged)} rows, {len(merged.columns)} columns)")

    summary_df = pd.DataFrame(summary)
    summary_path = out_dir / "extended_feature_build_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print("\n=== SUMMARY ===")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
