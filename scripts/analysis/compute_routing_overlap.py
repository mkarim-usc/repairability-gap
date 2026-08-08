#!/usr/bin/env python3
"""
Routing-overlap analysis between two candidate routing scores.

Generalizes the ad-hoc check that found the FEVER convergence between
semantic-diversity routing (4d) and judge-confidence routing (4e) at the 50%
budget, so it can be rerun for any pair of scores, any dataset, any budget --
e.g. checking whether the FEVER effect holds at nearby budgets (40%, 60%),
or checking a future signal against these two.

Reports:
  - how many examples each score newly routes relative to uncertainty
  - the overlap between the two newly-routed sets
  - the overlap expected under independence, and the observed/expected ratio
  - the repair/hurt composition of the overlap set, vs. the dataset's overall ratio

Usage:
python scripts/analysis/compute_routing_overlap.py \
  --features_csv outputs/rich_features/fever_rich_features.csv \
  --score_a_csv outputs/semantic_features/fever_semantic_features.csv \
  --score_a_col sem_diversity --score_a_id_col id --score_a_label semantic_diversity \
  --score_b_csv outputs/judge_confidence/fever_judge_tiebreak_score.csv \
  --score_b_col judge_tiebreak_score --score_b_id_col id --score_b_label judge_confidence \
  --budget 0.5 --dataset fever
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd


def load_score(path, id_col, score_col, label):
    df = pd.read_csv(path)
    if id_col not in df.columns:
        raise ValueError(f"{path} ({label}) is missing '{id_col}'.")
    if score_col not in df.columns:
        raise ValueError(f"{path} ({label}) is missing '{score_col}'.")
    return df[[id_col, score_col]].rename(columns={id_col: "id", score_col: "score"})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features_csv", required=True)
    parser.add_argument("--score_a_csv", required=True)
    parser.add_argument("--score_a_col", required=True)
    parser.add_argument("--score_a_id_col", default="id")
    parser.add_argument("--score_a_label", default="score_a")
    parser.add_argument("--score_b_csv", required=True)
    parser.add_argument("--score_b_col", required=True)
    parser.add_argument("--score_b_id_col", default="id")
    parser.add_argument("--score_b_label", default="score_b")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--budget", type=float, required=True)
    args = parser.parse_args()

    feat = pd.read_csv(args.features_csv)
    if "id" not in feat.columns or "p_err_raw" not in feat.columns:
        raise ValueError(f"{args.features_csv} must have 'id' and 'p_err_raw'.")

    score_a = load_score(args.score_a_csv, args.score_a_id_col, args.score_a_col, args.score_a_label)
    score_b = load_score(args.score_b_csv, args.score_b_id_col, args.score_b_col, args.score_b_label)

    merged = (
        feat[["id", "p_err_raw", "baseline_correct", "strong_correct"]]
        .merge(score_a.rename(columns={"score": "score_a"}), on="id", how="inner")
        .merge(score_b.rename(columns={"score": "score_b"}), on="id", how="inner")
    )
    if len(merged) != len(feat):
        raise ValueError(f"Merge lost rows: features={len(feat)}, merged={len(merged)}.")

    n = len(merged)
    k = int(round(args.budget * n))

    top_unc = set(merged.nlargest(k, "p_err_raw")["id"])
    top_a = set(merged.nlargest(k, "score_a")["id"])
    top_b = set(merged.nlargest(k, "score_b")["id"])

    new_a = top_a - top_unc
    new_b = top_b - top_unc
    overlap = new_a & new_b

    pool_size = n - k
    expected = (len(new_a) / pool_size) * len(new_b) if pool_size > 0 else float("nan")
    ratio = len(overlap) / expected if expected > 0 else float("nan")

    print(f"dataset={args.dataset}  budget={args.budget:.0%}  n={n}  routed_per_method={k}")
    print(f"Newly routed by {args.score_a_label} (not by uncertainty): {len(new_a)}")
    print(f"Newly routed by {args.score_b_label} (not by uncertainty): {len(new_b)}")
    print(f"Overlap: {len(overlap)}")
    print(f"Expected overlap if independent: {expected:.1f}")
    print(f"Observed / expected: {ratio:.2f}x")

    if overlap:
        overlap_df = feat[feat["id"].isin(overlap)]
        repairs = int(((overlap_df["baseline_correct"] == 0) & (overlap_df["strong_correct"] == 1)).sum())
        hurts = int(((overlap_df["baseline_correct"] == 1) & (overlap_df["strong_correct"] == 0)).sum())
        overall_repairs = int(((feat["baseline_correct"] == 0) & (feat["strong_correct"] == 1)).sum())
        overall_hurts = int(((feat["baseline_correct"] == 1) & (feat["strong_correct"] == 0)).sum())
        print(f"\nOverlap set composition: {repairs} repairs, {hurts} hurts", end="")
        if hurts > 0:
            print(f"  (ratio {repairs/hurts:.2f}:1)")
        else:
            print("  (no hurts in overlap set)")
        if overall_hurts > 0:
            print(f"Dataset-wide ratio for comparison: {overall_repairs} repairs, {overall_hurts} hurts ({overall_repairs/overall_hurts:.2f}:1)")


if __name__ == "__main__":
    main()
