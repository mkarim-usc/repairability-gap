#!/usr/bin/env python3
"""
Apply the official-grader regrade results to SimpleQA's rich_features.csv,
producing a new features file with updated baseline_correct, strong_correct,
repair, and hurt columns -- everything else (vote share, entropy, question
features, etc.) is unchanged, since those depend only on the candidate vote
pattern, not on which grading scheme judged correctness.

This lets the entire existing pipeline (train_rich_repairability_oof.py,
build_predicted_utility_scores.py, the routing-comparison scripts) be rerun
unmodified against the new file to get fully re-derived, trustworthy
numbers -- no new training/routing code needed, just a corrected input.

Usage:
python scripts/robustness/apply_regrade_to_features.py \
  --features_csv outputs/rich_features/simpleqa_rich_features.csv \
  --regrade_csv outputs/robustness/simpleqa_regrade.csv \
  --out_csv outputs/rich_features_regraded/simpleqa_rich_features.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features_csv", required=True)
    parser.add_argument("--regrade_csv", required=True)
    parser.add_argument("--out_csv", required=True)
    args = parser.parse_args()

    feat = pd.read_csv(args.features_csv)
    regrade = pd.read_csv(args.regrade_csv)

    required = {"id", "baseline_correct_regraded", "strong_correct_regraded"}
    missing = required - set(regrade.columns)
    if missing:
        raise ValueError(f"{args.regrade_csv} missing columns: {missing}")

    n0 = len(feat)
    merged = feat.merge(
        regrade[["id", "baseline_correct_regraded", "strong_correct_regraded"]],
        on="id", how="left",
    )
    if merged["baseline_correct_regraded"].isna().any():
        missing_ids = merged.loc[merged["baseline_correct_regraded"].isna(), "id"].tolist()
        raise ValueError(f"{len(missing_ids)} ids in features_csv missing from regrade_csv, e.g. {missing_ids[:5]}")
    if len(merged) != n0:
        raise ValueError(f"Merge changed row count: {n0} -> {len(merged)}")

    # Overwrite with regraded labels, matching the pipeline's existing dtypes.
    merged["baseline_correct"] = merged["baseline_correct_regraded"].astype(int)
    merged["strong_correct"] = merged["strong_correct_regraded"].astype(int)
    merged["repair"] = ((merged["baseline_correct"] == 0) & (merged["strong_correct"] == 1)).astype(int)
    merged["hurt"] = ((merged["baseline_correct"] == 1) & (merged["strong_correct"] == 0)).astype(int)
    merged = merged.drop(columns=["baseline_correct_regraded", "strong_correct_regraded"])

    # p_err_raw and other uncertainty features are derived from the vote
    # pattern, not correctness, so they are untouched -- verify that
    # assumption holds rather than silently trusting it.
    if "p_err_raw" in feat.columns:
        assert (merged["p_err_raw"] == feat["p_err_raw"]).all(), "p_err_raw changed unexpectedly"

    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(args.out_csv, index=False)

    print(f"Wrote: {args.out_csv} ({len(merged)} rows)")
    print(f"New baseline accuracy: {merged['baseline_correct'].mean():.4f}")
    print(f"New strong accuracy:   {merged['strong_correct'].mean():.4f}")
    print(f"New repairs: {merged['repair'].sum()}  New hurts: {merged['hurt'].sum()}")


if __name__ == "__main__":
    main()
