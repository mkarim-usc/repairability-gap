#!/usr/bin/env python3
"""
Standalone AUROC of any candidate signal for predicting baseline correctness.

Generalizes the ad-hoc checks used for judge confidence (comment 4e/6f) and
retrieval evidence (comment 6e) into one reusable script, so any future
pre-fallback signal can be screened the same way before investing in a full
routing evaluation.

Usage:
python scripts/analysis/compute_standalone_auroc.py \
  --features_csv outputs/rich_features/simpleqa_rich_features.csv \
  --score_csv outputs/judge_confidence/simpleqa_judge_confidence.csv \
  --score_col judge_confidence --score_id_col id \
  --higher_score_means correct \
  --label "judge confidence"
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features_csv", required=True)
    parser.add_argument("--score_csv", required=True)
    parser.add_argument("--score_col", required=True)
    parser.add_argument("--score_id_col", default="id")
    parser.add_argument(
        "--higher_score_means",
        choices=["correct", "wrong"],
        default="correct",
        help="Does a higher raw score value mean the example is MORE likely "
             "correct, or MORE likely wrong? Determines sign before scoring "
             "against baseline_wrong.",
    )
    parser.add_argument("--fillna", type=float, default=None, help="Value to fill NaN scores with (e.g. 0). Errors on NaN if omitted.")
    parser.add_argument("--label", default=None, help="Human-readable name for this signal, for the printed summary")
    args = parser.parse_args()

    feat = pd.read_csv(args.features_csv)
    score_df = pd.read_csv(args.score_csv)

    if "id" not in feat.columns:
        raise ValueError(f"{args.features_csv} is missing 'id'.")
    if args.score_id_col not in score_df.columns:
        raise ValueError(f"{args.score_csv} is missing '{args.score_id_col}'.")
    if args.score_col not in score_df.columns:
        raise ValueError(f"{args.score_csv} is missing '{args.score_col}'.")

    merged = feat[["id", "baseline_correct"]].merge(
        score_df[[args.score_id_col, args.score_col]].rename(columns={args.score_id_col: "id"}),
        on="id",
        how="inner",
    )
    if len(merged) != len(feat):
        raise ValueError(
            f"Merge lost rows: features={len(feat)}, merged={len(merged)}. "
            f"Check that {args.score_csv} covers every id in {args.features_csv}."
        )

    scores = merged[args.score_col].astype(float)
    if scores.isna().any():
        if args.fillna is None:
            raise ValueError(
                f"{args.score_col} has {scores.isna().sum()} NaN value(s). "
                f"Pass --fillna to impute, or clean the input file first."
            )
        scores = scores.fillna(args.fillna)

    baseline_wrong = 1 - merged["baseline_correct"]

    # Orient the score toward "predicts wrong" before scoring, so AUROC > 0.5
    # always means "signal is informative in the expected direction."
    score_toward_wrong = scores if args.higher_score_means == "wrong" else -scores
    auroc = roc_auc_score(baseline_wrong, score_toward_wrong)

    label = args.label or args.score_col
    print(f"n = {len(merged)}")
    print(f"AUROC({label} -> predicting baseline_wrong) = {auroc:.4f}")
    if auroc < 0.5:
        print(
            "NOTE: AUROC below 0.5 means the signal points the opposite "
            "direction from --higher_score_means, or carries no real signal "
            "(check both before concluding it is actively counter-predictive)."
        )


if __name__ == "__main__":
    main()
