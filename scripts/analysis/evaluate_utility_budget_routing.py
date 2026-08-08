#!/usr/bin/env python3
"""
Evaluate budgeted routing using predicted utility scores.

For each budget:
- Route top budget fraction by utility_score.
- Compute routed accuracy from baseline_correct and strong_correct.
- Compare to uncertainty-only routing using p_err_raw if available.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


DATASETS = ["fever", "simpleqa", "truthfulqa", "mmlu"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--utility_dir", default="outputs/utility_scores_strict")
    p.add_argument("--features_dir", default="outputs/rich_features")
    p.add_argument("--model", default="rf", choices=["logistic", "rf"])
    p.add_argument("--feature_group", default="rich_semantic_no_answer")
    p.add_argument("--out_csv", default="outputs/utility_scores_strict/utility_budget_routing.csv")
    p.add_argument("--budgets", default="0.1,0.2,0.3,0.5")
    return p.parse_args()


def routed_accuracy(base_correct, strong_correct, scores, budget):
    n = len(scores)
    k = int(round(budget * n))
    route = np.zeros(n, dtype=bool)

    if k > 0:
        order = np.argsort(-scores)
        route[order[:k]] = True

    final_correct = np.where(route, strong_correct, base_correct)
    return float(final_correct.mean()), int(route.sum())


def main():
    args = parse_args()

    utility_dir = Path(args.utility_dir)
    features_dir = Path(args.features_dir)
    budgets = [float(x) for x in args.budgets.split(",")]

    rows = []

    for ds in DATASETS:
        util_path = utility_dir / f"{ds}_{args.model}_{args.feature_group}_utility_scores.csv"
        feat_path = features_dir / f"{ds}_rich_features.csv"

        if not util_path.exists():
            print(f"Missing utility scores: {util_path}")
            continue
        if not feat_path.exists():
            print(f"Missing features: {feat_path}")
            continue

        util = pd.read_csv(util_path)
        feat = pd.read_csv(feat_path)

        required = {"baseline_correct", "strong_correct", "p_err_raw"}
        missing = required - set(feat.columns)
        if missing:
            raise ValueError(f"{feat_path} missing columns: {missing}")

        if len(util) != len(feat):
            raise ValueError(f"Length mismatch for {ds}: utility={len(util)}, features={len(feat)}")

        if "example_id" not in util.columns:
            raise ValueError(
                f"{util_path} is missing 'example_id'; regenerate utility scores "
                f"with the current build_predicted_utility_scores.py before "
                f"evaluating budgeted routing."
            )
        if "id" not in feat.columns:
            raise ValueError(f"{feat_path} is missing 'id'; cannot verify row alignment.")

        if not (util["example_id"].astype(str).to_numpy() == feat["id"].astype(str).to_numpy()).all():
            mismatch_idx = np.where(
                util["example_id"].astype(str).to_numpy() != feat["id"].astype(str).to_numpy()
            )[0][:5]
            raise ValueError(
                f"{ds}: utility scores and features are not row-aligned "
                f"(first mismatching positions: {mismatch_idx.tolist()}). "
                f"utility_csv={util_path}, features_csv={feat_path}. "
                f"These files must be regenerated from the same rich_features.csv "
                f"in the same row order, or joined explicitly on id upstream."
            )

        base_correct = feat["baseline_correct"].astype(int).to_numpy()
        strong_correct = feat["strong_correct"].astype(int).to_numpy()

        utility_score = util["utility_score"].to_numpy()
        uncertainty_score = feat["p_err_raw"].to_numpy()

        baseline_acc = float(base_correct.mean())
        strong_acc = float(strong_correct.mean())

        for b in budgets:
            utility_acc, utility_k = routed_accuracy(base_correct, strong_correct, utility_score, b)
            uncertainty_acc, uncertainty_k = routed_accuracy(base_correct, strong_correct, uncertainty_score, b)

            rows.append(
                {
                    "dataset": ds,
                    "model": args.model,
                    "budget": b,
                    "baseline_acc": baseline_acc,
                    "strong_acc": strong_acc,
                    "uncertainty_acc": uncertainty_acc,
                    "utility_acc": utility_acc,
                    "utility_minus_uncertainty": utility_acc - uncertainty_acc,
                    "uncertainty_routes": uncertainty_k,
                    "utility_routes": utility_k,
                }
            )

    out = pd.DataFrame(rows)
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out_csv, index=False)

    print(out.to_string(index=False))
    print(f"Wrote: {args.out_csv}")


if __name__ == "__main__":
    main()
