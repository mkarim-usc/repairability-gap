#!/usr/bin/env python3
"""
Fix for the judge-confidence tie-clustering problem (professor comment 4e).

Judge confidence rounds to coarse values (0.1 steps, with a huge cluster at
one value -- 50.7% of SimpleQA landed on exactly 0.70), which makes
matched-budget routing effectively arbitrary within the tied group even
though the signal has real standalone discriminative power (AUROC 0.649
on SimpleQA). This composes a tie-broken score:

    composite = judge_uncertainty * 10 + p_err_raw

judge_uncertainty (in [0,1], steps of ~0.1) dominates the ordering since a
single 0.1 step in judge_uncertainty (worth 1.0 in the composite) exceeds
p_err_raw's entire range ([0,1]). Within any judge_uncertainty tie cluster,
p_err_raw breaks ties using the existing vote-based uncertainty signal
instead of arbitrary row order.

Usage:
python scripts/analysis/build_judge_tiebreak_score.py \
  --features_csv outputs/rich_features/simpleqa_rich_features.csv \
  --judge_csv outputs/judge_confidence/simpleqa_judge_confidence.csv \
  --dataset simpleqa \
  --out_csv outputs/judge_confidence/simpleqa_judge_tiebreak_score.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features_csv", required=True)
    parser.add_argument("--judge_csv", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--out_csv", required=True)
    args = parser.parse_args()

    feat = pd.read_csv(args.features_csv)
    judge = pd.read_csv(args.judge_csv)

    if "id" not in feat.columns or "id" not in judge.columns:
        raise ValueError("Both features_csv and judge_csv must have an 'id' column.")
    if "p_err_raw" not in feat.columns:
        raise ValueError(f"{args.features_csv} is missing 'p_err_raw'.")
    if "judge_confidence" not in judge.columns:
        raise ValueError(f"{args.judge_csv} is missing 'judge_confidence'.")

    merged = feat[["id", "p_err_raw"]].merge(judge[["id", "judge_confidence"]], on="id", how="inner")
    if len(merged) != len(feat):
        missing = set(feat["id"].astype(str)) - set(merged["id"].astype(str))
        raise ValueError(f"{args.dataset}: {len(missing)} ids in features_csv missing from judge_csv.")

    merged["judge_uncertainty"] = 1.0 - merged["judge_confidence"]

    # Report the tie severity before and after, so this is visible in the
    # output rather than silently assumed.
    n = len(merged)
    top_judge_tie = merged["judge_uncertainty"].value_counts().iloc[0]
    merged["judge_tiebreak_score"] = merged["judge_uncertainty"] * 10.0 + merged["p_err_raw"]
    top_composite_tie = merged["judge_tiebreak_score"].value_counts().iloc[0]

    print(f"[{args.dataset}] largest tie cluster in judge_uncertainty alone: {top_judge_tie}/{n} ({top_judge_tie/n:.1%})")
    print(f"[{args.dataset}] largest tie cluster in tie-broken composite:    {top_composite_tie}/{n} ({top_composite_tie/n:.1%})")

    out = merged[["id", "judge_confidence", "judge_uncertainty", "p_err_raw", "judge_tiebreak_score"]]
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out_csv, index=False)
    print(f"Wrote: {args.out_csv}")


if __name__ == "__main__":
    main()
