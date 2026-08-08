#!/usr/bin/env python3
"""
Bootstrap paired accuracy difference for budgeted routing.

Compares:
  route top-B by uncertainty score
  route top-B by utility score

Accuracy uses:
  final_correct = strong_correct if routed else baseline_correct

This script resamples examples with replacement and recomputes both policies
inside each bootstrap sample.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--features_csv", required=True)
    p.add_argument("--utility_csv", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--budget", type=float, required=True)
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


def bootstrap_diff(base_correct, strong_correct, uncertainty_score, utility_score, budget, n_boot, seed):
    rng = np.random.default_rng(seed)
    n = len(base_correct)
    vals = []

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)

        b = base_correct[idx]
        s = strong_correct[idx]
        u_unc = uncertainty_score[idx]
        u_util = utility_score[idx]

        acc_unc = top_budget_accuracy(b, s, u_unc, budget)
        acc_util = top_budget_accuracy(b, s, u_util, budget)

        vals.append(acc_util - acc_unc)

    vals = np.asarray(vals)
    return {
        "diff_mean": float(vals.mean()),
        "ci_low": float(np.percentile(vals, 2.5)),
        "ci_high": float(np.percentile(vals, 97.5)),
    }


def append_or_replace(out_csv, row):
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    row_df = pd.DataFrame([row])
    if out_csv.exists():
        old = pd.read_csv(out_csv)
        keep = ~(
            (old["dataset"] == row["dataset"])
            & (old["model"] == row["model"])
            & (old["budget"] == row["budget"])
            & (old["seed"] == row["seed"])
            & (old["n_boot"] == row["n_boot"])
        )
        new = pd.concat([old.loc[keep], row_df], ignore_index=True)
    else:
        new = row_df

    new.to_csv(out_csv, index=False)


def main():
    args = parse_args()

    feat = pd.read_csv(args.features_csv)
    util = pd.read_csv(args.utility_csv)

    if len(feat) != len(util):
        raise ValueError(f"Length mismatch: features={len(feat)}, utility={len(util)}")

    for col in ["baseline_correct", "strong_correct", "p_err_raw"]:
        if col not in feat.columns:
            raise ValueError(f"Missing feature column: {col}")

    if "utility_score" not in util.columns:
        raise ValueError("utility CSV must contain utility_score")

    base_correct = feat["baseline_correct"].astype(int).to_numpy()
    strong_correct = feat["strong_correct"].astype(int).to_numpy()
    uncertainty_score = feat["p_err_raw"].astype(float).to_numpy()
    utility_score = util["utility_score"].astype(float).to_numpy()

    baseline_acc = float(base_correct.mean())
    strong_acc = float(strong_correct.mean())

    uncertainty_acc = top_budget_accuracy(
        base_correct, strong_correct, uncertainty_score, args.budget
    )
    utility_acc = top_budget_accuracy(
        base_correct, strong_correct, utility_score, args.budget
    )

    boot = bootstrap_diff(
        base_correct,
        strong_correct,
        uncertainty_score,
        utility_score,
        args.budget,
        args.n_boot,
        args.seed,
    )

    row = {
        "dataset": args.dataset,
        "model": args.model,
        "budget": args.budget,
        "n": int(len(feat)),
        "baseline_acc": baseline_acc,
        "strong_acc": strong_acc,
        "uncertainty_acc": uncertainty_acc,
        "utility_acc": utility_acc,
        "utility_minus_uncertainty": utility_acc - uncertainty_acc,
        "diff_ci_low": boot["ci_low"],
        "diff_ci_high": boot["ci_high"],
        "n_boot": args.n_boot,
        "seed": args.seed,
        "features_csv": args.features_csv,
        "utility_csv": args.utility_csv,
    }

    append_or_replace(args.out_csv, row)

    print(pd.DataFrame([row]).to_string(index=False))
    print(f"Wrote/updated: {args.out_csv}")


if __name__ == "__main__":
    main()
