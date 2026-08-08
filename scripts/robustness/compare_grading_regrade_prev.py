#!/usr/bin/env python3
"""
Compare SimpleQA's exact-match grading (used throughout the paper) against
the official semantic grader (regrade_simpleqa_official.py), and recompute
every downstream number that depends on baseline/strong correctness:
baseline accuracy, strong accuracy, repairs, hurts, repair:hurt ratio,
oracle gain.

This is the arithmetic-only, no-retraining half of the SimpleQA robustness
check (advisor comment 3 / "Experiment 7"). It answers: does the paper's
central SimpleQA claim survive a less brittle grader? It does NOT rerun
feature extraction, OOF training, or routing -- see the printed
recommendation at the end for when that further step is actually needed.

Usage:
python scripts/robustness/compare_grading_regrade.py \
  --features_csv outputs/rich_features/simpleqa_rich_features.csv \
  --regrade_csv outputs/robustness/simpleqa_regrade.csv \
  --out_csv outputs/robustness/simpleqa_regrade_comparison.csv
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

    merged = feat[["id", "baseline_correct", "strong_correct"]].merge(regrade, on="id", how="inner")
    if len(merged) != len(feat):
        raise ValueError(f"Merge lost rows: features={len(feat)}, merged={len(merged)}")

    n = len(merged)

    # --- Flip analysis ---
    base_flips = (merged["baseline_correct"] != merged["baseline_correct_regraded"]).sum()
    strong_flips = (merged["strong_correct"] != merged["strong_correct_regraded"]).sum()

    # Direction of baseline flips: exact-match said wrong, semantic grader
    # says correct -- this is the "brittleness" direction the advisor's
    # concern is actually about (false negatives from strict string
    # matching), as opposed to the semantic grader being stricter.
    false_negatives = ((merged["baseline_correct"] == 0) & (merged["baseline_correct_regraded"] == 1)).sum()
    false_positives = ((merged["baseline_correct"] == 1) & (merged["baseline_correct_regraded"] == 0)).sum()

    print("=== Flip analysis ===")
    print(f"n = {n}")
    print(f"Baseline correctness flips: {base_flips} ({base_flips/n:.1%})")
    print(f"  of which exact-match was too STRICT (wrong->correct): {false_negatives} ({false_negatives/n:.1%})")
    print(f"  of which exact-match was too LENIENT (correct->wrong): {false_positives} ({false_positives/n:.1%})")
    print(f"Strong (fallback) correctness flips: {strong_flips} ({strong_flips/n:.1%})")
    print(f"Baseline NOT_ATTEMPTED rate (semantic grader): {merged['baseline_not_attempted'].mean():.1%}")
    print(f"Strong NOT_ATTEMPTED rate (semantic grader): {merged['strong_not_attempted'].mean():.1%}")

    # --- Recompute core numbers under both gradings ---
    def core_numbers(base_col, strong_col, label):
        base_correct = merged[base_col]
        strong_correct = merged[strong_col]
        baseline_acc = base_correct.mean()
        strong_acc = strong_correct.mean()
        repairs = int(((base_correct == 0) & (strong_correct == 1)).sum())
        hurts = int(((base_correct == 1) & (strong_correct == 0)).sum())
        oracle_gain = (base_correct.sum() + repairs) / n - baseline_acc
        ratio = repairs / hurts if hurts > 0 else float("inf")
        return {
            "grading": label,
            "baseline_acc": round(baseline_acc, 4),
            "strong_acc": round(strong_acc, 4),
            "repairs": repairs,
            "hurts": hurts,
            "repair_hurt_ratio": round(ratio, 2),
            "oracle_gain": round(oracle_gain, 4),
        }

    exact_match = core_numbers("baseline_correct", "strong_correct", "exact_match (paper)")
    semantic = core_numbers("baseline_correct_regraded", "strong_correct_regraded", "semantic (official grader)")

    summary = pd.DataFrame([exact_match, semantic])
    print("\n=== Core numbers: exact-match vs semantic grading ===")
    print(summary.to_string(index=False))

    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out_csv, index=False)
    merged.to_csv(str(args.out_csv).replace(".csv", "_per_example.csv"), index=False)
    print(f"\nWrote: {args.out_csv}")
    print(f"Wrote: {str(args.out_csv).replace('.csv', '_per_example.csv')} (per-example detail)")

    # --- Recommendation, using the same thresholds as the original 50-example spot-check ---
    ratio_shift = abs(semantic["repair_hurt_ratio"] - exact_match["repair_hurt_ratio"]) / exact_match["repair_hurt_ratio"]
    oracle_shift = abs(semantic["oracle_gain"] - exact_match["oracle_gain"]) / exact_match["oracle_gain"]
    print("\n=== Recommendation ===")
    print(f"Repair:hurt ratio shift: {ratio_shift:.1%}")
    print(f"Oracle gain shift: {oracle_shift:.1%}")
    if base_flips / n < 0.05 and ratio_shift < 0.15 and oracle_shift < 0.15:
        print("STABLE: core numbers hold up under semantic grading. No retraining needed;")
        print("report this comparison as robustness evidence for the existing SimpleQA result.")
    elif base_flips / n < 0.15:
        print("MODERATE SHIFT: worth flagging as a limitation, but likely doesn't overturn the")
        print("core SimpleQA claim. Full retrain optional, not urgent.")
    else:
        print("LARGE SHIFT: baseline/strong accuracy, repair/hurt counts, and oracle gain are")
        print("materially different under semantic grading. The SimpleQA result needs")
        print("re-derivation: regenerate features_csv with the new correctness labels, retrain")
        print("repair/hurt/baseline_wrong OOF predictors, and rerun matched-budget routing")
        print("before trusting the existing SimpleQA numbers in the paper.")


if __name__ == "__main__":
    main()
