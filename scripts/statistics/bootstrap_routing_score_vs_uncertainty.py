#!/usr/bin/env python3
"""
Generic matched-budget routing comparison: any candidate score vs.
uncertainty-only routing (p_err_raw), with paired bootstrap CIs.

Reused for three of the five stronger baselines requested in professor
comment 4, so as not to write three near-duplicate scripts:
  4a: --score_csv <baseline_wrong OOF file> --score_col y_score
  4c: --score_csv <hybrid composite CSV>     --score_col hybrid_score
  4d: --score_csv <semantic features CSV>    --score_col sem_diversity

The score CSV must have an 'id' (or 'example_id') column that is verified
against features_csv's 'id' column before any positional use -- same
alignment discipline as the rest of this pipeline.

Usage:
python scripts/statistics/bootstrap_routing_score_vs_uncertainty.py \
  --features_csv outputs/rich_features/simpleqa_rich_features.csv \
  --score_csv outputs/utility_oof_strict/simpleqa_baseline_wrong_rf_rich_semantic_no_answer_oof.csv \
  --score_col y_score --score_id_col example_id \
  --dataset simpleqa --label baseline_error_routing \
  --budgets 0.1,0.2,0.3,0.5 --n_boot 5000 --seed 7 \
  --out_csv outputs/statistics/baseline_error_routing_simpleqa.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--features_csv", required=True)
    p.add_argument("--score_csv", required=True)
    p.add_argument("--score_col", required=True, help="Column in score_csv to rank by (higher = route to fallback)")
    p.add_argument("--score_id_col", default="id", help="id column name in score_csv ('id' or 'example_id')")
    p.add_argument("--dataset", required=True)
    p.add_argument("--label", required=True, help="Short name for this candidate score, e.g. 'baseline_error_routing'")
    p.add_argument("--budgets", default="0.1,0.2,0.3,0.5")
    p.add_argument("--n_boot", type=int, default=5000)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out_csv", required=True)
    return p.parse_args()


def top_budget_accuracy(base_correct, strong_correct, score, budget):
    n = len(score)
    k = int(round(budget * n))
    route = np.zeros(n, dtype=bool)
    if k > 0:
        order = np.argsort(-score, kind="mergesort")
        route[order[:k]] = True
    final_correct = np.where(route, strong_correct, base_correct)
    return float(final_correct.mean())


def bootstrap_diff(base_correct, strong_correct, unc_score, cand_score, budget, n_boot, seed):
    rng = np.random.default_rng(seed)
    n = len(base_correct)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        acc_unc = top_budget_accuracy(base_correct[idx], strong_correct[idx], unc_score[idx], budget)
        acc_cand = top_budget_accuracy(base_correct[idx], strong_correct[idx], cand_score[idx], budget)
        diffs.append(acc_cand - acc_unc)
    diffs = np.asarray(diffs)
    return float(diffs.mean()), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def main():
    args = parse_args()
    budgets = [float(x) for x in args.budgets.split(",")]

    feat = pd.read_csv(args.features_csv)
    score_df = pd.read_csv(args.score_csv)

    if "id" not in feat.columns:
        raise ValueError(f"{args.features_csv} is missing 'id'.")
    if args.score_id_col not in score_df.columns:
        raise ValueError(f"{args.score_csv} is missing '{args.score_id_col}'.")
    if args.score_col not in score_df.columns:
        raise ValueError(f"{args.score_csv} is missing score column '{args.score_col}'.")

    if len(feat) != len(score_df):
        raise ValueError(f"Length mismatch: features={len(feat)}, scores={len(score_df)}")

    feat_ids = feat["id"].astype(str).to_numpy()
    score_ids = score_df[args.score_id_col].astype(str).to_numpy()
    if not (feat_ids == score_ids).all():
        mismatch = np.where(feat_ids != score_ids)[0][:5]
        raise ValueError(
            f"features_csv and score_csv are not row-aligned by id "
            f"(first mismatches at positions {mismatch.tolist()}). "
            f"Sort/join both by id upstream before using this script."
        )

    base_correct = feat["baseline_correct"].astype(int).to_numpy()
    strong_correct = feat["strong_correct"].astype(int).to_numpy()
    unc_score = feat["p_err_raw"].astype(float).to_numpy()
    cand_score = score_df[args.score_col].astype(float).to_numpy()

    if np.isnan(cand_score).any():
        n_nan = int(np.isnan(cand_score).sum())
        raise ValueError(
            f"{args.score_col} has {n_nan} NaN value(s) (e.g. top-2 semantic "
            f"features are NaN when an example has only one distinct baseline "
            f"answer). Fill or drop these before ranking -- e.g. impute NaN "
            f"diversity as 0 (no measurable disagreement)."
        )

    rows = []
    for budget in budgets:
        acc_unc = top_budget_accuracy(base_correct, strong_correct, unc_score, budget)
        acc_cand = top_budget_accuracy(base_correct, strong_correct, cand_score, budget)
        mean_diff, ci_lo, ci_hi = bootstrap_diff(
            base_correct, strong_correct, unc_score, cand_score, budget, args.n_boot, args.seed
        )
        rows.append(
            {
                "dataset": args.dataset,
                "label": args.label,
                "budget": budget,
                "n": len(feat),
                "uncertainty_acc": acc_unc,
                "candidate_acc": acc_cand,
                "diff_mean": mean_diff,
                "diff_ci_low": ci_lo,
                "diff_ci_high": ci_hi,
                "excludes_zero": bool(ci_lo > 0 or ci_hi < 0),
            }
        )

    out = pd.DataFrame(rows)
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out_csv, index=False)
    print(out.to_string(index=False))
    print(f"\nWrote: {args.out_csv}")


if __name__ == "__main__":
    main()
