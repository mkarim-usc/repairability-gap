#!/usr/bin/env python3
"""
Head-to-head comparison: does the literal three-predictor decomposition
(professor comment 5) improve matched-budget routing over the paper's
existing direct two-predictor utility score P(repair) - P(hurt)?

Compares, at each budget:
  route top-B by utility_score            (direct, existing: build_predicted_utility_scores.py)
  route top-B by utility_score_composed   (new: build_composed_utility_scores.py)

Both are paired bootstrapped against each other AND against the raw
uncertainty baseline (p_err_raw), using the same resample for all three so
the three accuracy estimates are directly comparable.

Example:
python scripts/statistics/bootstrap_two_utility_scores_difference.py \
  --features_csv outputs/rich_features/simpleqa_rich_features.csv \
  --direct_utility_csv outputs/utility_scores_strict/simpleqa_rf_rich_semantic_no_answer_utility_scores.csv \
  --composed_utility_csv outputs/utility_scores_composed/simpleqa_rf_rich_semantic_no_answer_utility_scores_composed.csv \
  --dataset simpleqa \
  --budgets 0.1,0.2,0.3,0.5 \
  --out_csv outputs/statistics/three_predictor_vs_direct_simpleqa.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--features_csv", required=True)
    p.add_argument("--direct_utility_csv", required=True)
    p.add_argument("--composed_utility_csv", required=True)
    p.add_argument("--dataset", required=True)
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


def bootstrap_three_way(base_correct, strong_correct, unc_score, direct_score, composed_score, budget, n_boot, seed):
    rng = np.random.default_rng(seed)
    n = len(base_correct)

    diffs_composed_minus_direct = []
    diffs_composed_minus_unc = []
    diffs_direct_minus_unc = []

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        b = base_correct[idx]
        s = strong_correct[idx]

        acc_unc = top_budget_accuracy(b, s, unc_score[idx], budget)
        acc_direct = top_budget_accuracy(b, s, direct_score[idx], budget)
        acc_composed = top_budget_accuracy(b, s, composed_score[idx], budget)

        diffs_composed_minus_direct.append(acc_composed - acc_direct)
        diffs_composed_minus_unc.append(acc_composed - acc_unc)
        diffs_direct_minus_unc.append(acc_direct - acc_unc)

    def summarize(vals):
        vals = np.asarray(vals)
        return float(vals.mean()), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))

    cd_mean, cd_lo, cd_hi = summarize(diffs_composed_minus_direct)
    cu_mean, cu_lo, cu_hi = summarize(diffs_composed_minus_unc)
    du_mean, du_lo, du_hi = summarize(diffs_direct_minus_unc)

    return {
        "composed_minus_direct_mean": cd_mean,
        "composed_minus_direct_ci_low": cd_lo,
        "composed_minus_direct_ci_high": cd_hi,
        "composed_minus_uncertainty_mean": cu_mean,
        "composed_minus_uncertainty_ci_low": cu_lo,
        "composed_minus_uncertainty_ci_high": cu_hi,
        "direct_minus_uncertainty_mean": du_mean,
        "direct_minus_uncertainty_ci_low": du_lo,
        "direct_minus_uncertainty_ci_high": du_hi,
    }


def main():
    args = parse_args()
    budgets = [float(x) for x in args.budgets.split(",")]

    feat = pd.read_csv(args.features_csv)
    direct = pd.read_csv(args.direct_utility_csv)
    composed = pd.read_csv(args.composed_utility_csv)

    for name, df in [("direct_utility_csv", direct), ("composed_utility_csv", composed)]:
        if "example_id" not in df.columns:
            raise ValueError(f"{name} ({args.__dict__[name]}) is missing 'example_id'.")
    if "id" not in feat.columns:
        raise ValueError(f"{args.features_csv} is missing 'id'.")

    if not (len(feat) == len(direct) == len(composed)):
        raise ValueError(
            f"Length mismatch: features={len(feat)}, direct={len(direct)}, composed={len(composed)}"
        )

    feat_ids = feat["id"].astype(str).to_numpy()
    direct_ids = direct["example_id"].astype(str).to_numpy()
    composed_ids = composed["example_id"].astype(str).to_numpy()

    if not (feat_ids == direct_ids).all():
        raise ValueError("features_csv and direct_utility_csv are not row-aligned by id.")
    if not (feat_ids == composed_ids).all():
        raise ValueError("features_csv and composed_utility_csv are not row-aligned by id.")

    base_correct = feat["baseline_correct"].astype(int).to_numpy()
    strong_correct = feat["strong_correct"].astype(int).to_numpy()
    unc_score = feat["p_err_raw"].astype(float).to_numpy()
    direct_score = direct["utility_score"].astype(float).to_numpy()
    composed_score = composed["utility_score_composed"].astype(float).to_numpy()

    rows = []
    for budget in budgets:
        acc_unc = top_budget_accuracy(base_correct, strong_correct, unc_score, budget)
        acc_direct = top_budget_accuracy(base_correct, strong_correct, direct_score, budget)
        acc_composed = top_budget_accuracy(base_correct, strong_correct, composed_score, budget)

        boot = bootstrap_three_way(
            base_correct, strong_correct, unc_score, direct_score, composed_score,
            budget, args.n_boot, args.seed,
        )

        rows.append(
            {
                "dataset": args.dataset,
                "budget": budget,
                "n": len(feat),
                "uncertainty_acc": acc_unc,
                "direct_2predictor_acc": acc_direct,
                "composed_3predictor_acc": acc_composed,
                **boot,
            }
        )

    out = pd.DataFrame(rows)
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out_csv, index=False)

    print(out.to_string(index=False))
    print(f"\nWrote: {args.out_csv}")


if __name__ == "__main__":
    main()
