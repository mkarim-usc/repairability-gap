#!/usr/bin/env python3
"""
Build the literal three-predictor decomposition utility score
(professor comment 5, "best next experiment").

Proposition 1 says the Bayes-optimal budgeted router ranks by
    P(repair | x) - P(hurt | x).

The paper's existing implementation (build_predicted_utility_scores.py)
estimates this directly with two classifiers trained on the joint
repair/hurt labels. Professor comment 5 asks for a more literal three-part
decomposition instead:
    (1) P(baseline wrong | x)
    (2) P(fallback correct | x)          [not conditioned on baseline wrong]
    (3) P(harm | x) = P(baseline correct AND fallback wrong | x)

Composed utility under a conditional-independence approximation between
baseline correctness and fallback correctness given x:
    P(repair | x) ~= P(baseline wrong | x) * P(fallback correct | x)
    U_composed(x)  = P(baseline wrong | x) * P(fallback correct | x)
                     - P(harm | x)

P(harm | x) is estimated directly, not further decomposed, because it is
already exactly professor comment 5's target #3 (P(baseline correct AND
fallback wrong)) -- this is precisely what the existing "hurt" predictor
estimates, so it is reused rather than retrained.

This script does NOT replace build_predicted_utility_scores.py. It produces
a second, independently-composed utility score so the two approaches can be
compared head-to-head with the same paired-bootstrap routing evaluation
(see statistics/bootstrap_two_utility_scores_difference.py).

Outputs one CSV per dataset/model with:
  row_id, example_id, y_baseline_wrong, y_fallback_correct, y_hurt,
  baseline_wrong_score, fallback_correct_score, hurt_score,
  repair_score_composed, utility_score_composed
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


DATASETS = ["fever", "simpleqa", "truthfulqa", "mmlu"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--oof_dir", default="outputs/utility_oof_strict")
    p.add_argument("--out_dir", default="outputs/utility_scores_composed")
    p.add_argument("--model", default="rf", choices=["logistic", "rf"])
    p.add_argument("--feature_group", default="rich_semantic_no_answer")
    return p.parse_args()


def load_component(oof_dir: Path, ds: str, target: str, model: str, feature_group: str) -> pd.DataFrame:
    path = oof_dir / f"{ds}_{target}_{model}_{feature_group}_oof.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing OOF file for target={target}: {path}. "
            f"Run train_rich_repairability_oof.py with --target {target} first."
        )
    df = pd.read_csv(path)
    if "example_id" not in df.columns:
        raise ValueError(
            f"{path} is missing 'example_id'; regenerate OOF files with the "
            f"current train_rich_repairability_oof.py before composing "
            f"three-predictor utility scores."
        )
    return df


def assert_aligned(dfs: dict) -> None:
    """All component OOF frames must agree on example_id row-for-row."""
    names = list(dfs.keys())
    ref_name = names[0]
    ref_ids = dfs[ref_name]["example_id"].to_numpy()

    for name in names[1:]:
        ids = dfs[name]["example_id"].to_numpy()
        if len(ids) != len(ref_ids):
            raise ValueError(
                f"Row count mismatch: {ref_name}={len(ref_ids)} vs {name}={len(ids)}"
            )
        if not (ids == ref_ids).all():
            mismatch = (ids != ref_ids).sum()
            raise ValueError(
                f"{name} disagrees with {ref_name} on example id for "
                f"{mismatch} row(s). Component OOF files must be built from "
                f"the same underlying features_csv in the same row order."
            )


def main():
    args = parse_args()

    oof_dir = Path(args.oof_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []

    for ds in DATASETS:
        try:
            bw = load_component(oof_dir, ds, "baseline_wrong", args.model, args.feature_group)
            fc = load_component(oof_dir, ds, "fallback_correct", args.model, args.feature_group)
            hu = load_component(oof_dir, ds, "hurt", args.model, args.feature_group)
        except FileNotFoundError as e:
            print(f"[skip] {ds}: {e}")
            continue

        assert_aligned({"baseline_wrong": bw, "fallback_correct": fc, "hurt": hu})

        merged = pd.DataFrame(
            {
                "row_id": bw["row_id"].to_numpy(),
                "example_id": bw["example_id"].to_numpy(),
                "y_baseline_wrong": bw["y_true"].to_numpy(),
                "y_fallback_correct": fc["y_true"].to_numpy(),
                "y_hurt": hu["y_true"].to_numpy(),
                "baseline_wrong_score": bw["y_score"].to_numpy(),
                "fallback_correct_score": fc["y_score"].to_numpy(),
                "hurt_score": hu["y_score"].to_numpy(),
            }
        )

        # Sanity identity: y_baseline_wrong and y_fallback_correct should
        # jointly reproduce y_hurt's complement pattern where baseline_wrong=0.
        # (baseline correct & fallback wrong) == hurt, so wherever
        # y_baseline_wrong == 0 and y_fallback_correct == 0, y_hurt must be 1,
        # and wherever y_baseline_wrong == 0 and y_fallback_correct == 1,
        # y_hurt must be 0. This checks the three OOF label sets were derived
        # from the same underlying baseline_correct/strong_correct columns.
        implied_hurt = ((merged["y_baseline_wrong"] == 0) & (merged["y_fallback_correct"] == 0)).astype(int)
        baseline_correct_rows = merged["y_baseline_wrong"] == 0
        bad = (implied_hurt[baseline_correct_rows] != merged.loc[baseline_correct_rows, "y_hurt"]).sum()
        if bad > 0:
            raise AssertionError(
                f"{ds}: {bad} row(s) where baseline_wrong/fallback_correct/hurt "
                f"labels are mutually inconsistent -- component OOF files were "
                f"not derived from the same baseline_correct/strong_correct "
                f"columns."
            )

        merged["dataset"] = ds
        merged["model"] = args.model
        merged["feature_group"] = args.feature_group
        merged["repair_score_composed"] = (
            merged["baseline_wrong_score"] * merged["fallback_correct_score"]
        )
        merged["utility_score_composed"] = merged["repair_score_composed"] - merged["hurt_score"]
        # Alias so this file is a drop-in --utility_csv for
        # evaluate_utility_budget_routing.py / bootstrap_budget_routing_difference.py,
        # which expect a column literally named "utility_score".
        merged["utility_score"] = merged["utility_score_composed"]

        out_path = out_dir / f"{ds}_{args.model}_{args.feature_group}_utility_scores_composed.csv"
        merged.to_csv(out_path, index=False)

        rows.append(
            {
                "dataset": ds,
                "model": args.model,
                "n": len(merged),
                "baseline_wrong_rate": float(merged["y_baseline_wrong"].mean()),
                "fallback_correct_rate": float(merged["y_fallback_correct"].mean()),
                "hurt_rate": float(merged["y_hurt"].mean()),
                "mean_repair_score_composed": float(merged["repair_score_composed"].mean()),
                "mean_utility_score_composed": float(merged["utility_score_composed"].mean()),
                "out_csv": str(out_path),
            }
        )

    summary = pd.DataFrame(rows)
    summary_path = out_dir / f"utility_score_composed_summary_{args.model}.csv"
    summary.to_csv(summary_path, index=False)

    print(summary.to_string(index=False))
    print(f"Wrote: {summary_path}")


if __name__ == "__main__":
    main()
