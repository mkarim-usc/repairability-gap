#!/usr/bin/env python3
"""
Build predicted utility scores from repair and hurt OOF predictions.

utility_score = P(repair) - P(hurt)

Outputs one CSV per dataset/model with:
  row_id, y_repair, y_hurt, y_net_gain, repair_score, hurt_score, utility_score
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


DATASETS = ["fever", "simpleqa", "truthfulqa", "mmlu"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--oof_dir", default="outputs/utility_oof_strict")
    p.add_argument("--out_dir", default="outputs/utility_scores_strict")
    p.add_argument("--model", default="rf", choices=["logistic", "rf"])
    p.add_argument("--feature_group", default="rich_semantic_no_answer")
    return p.parse_args()


def main():
    args = parse_args()

    oof_dir = Path(args.oof_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []

    for ds in DATASETS:
        repair_path = oof_dir / f"{ds}_repair_{args.model}_{args.feature_group}_oof.csv"
        hurt_path = oof_dir / f"{ds}_hurt_{args.model}_{args.feature_group}_oof.csv"

        if not repair_path.exists():
            print(f"Missing repair OOF: {repair_path}")
            continue
        if not hurt_path.exists():
            print(f"Missing hurt OOF: {hurt_path}")
            continue

        repair = pd.read_csv(repair_path)
        hurt = pd.read_csv(hurt_path)

        for path, df in [(repair_path, repair), (hurt_path, hurt)]:
            if "example_id" not in df.columns:
                raise ValueError(
                    f"{path} is missing 'example_id'; regenerate OOF files with "
                    f"the current train_rich_repairability_oof.py before composing "
                    f"utility scores."
                )

        merged = repair[["row_id", "example_id", "y_true", "y_score"]].rename(
            columns={"y_true": "y_repair", "y_score": "repair_score"}
        ).merge(
            hurt[["row_id", "example_id", "y_true", "y_score"]].rename(
                columns={"example_id": "example_id_hurt", "y_true": "y_hurt", "y_score": "hurt_score"}
            ),
            on="row_id",
            how="inner",
        )

        if len(merged) != len(repair) or len(merged) != len(hurt):
            raise ValueError(f"Row mismatch for {ds}")

        if not (merged["example_id"] == merged["example_id_hurt"]).all():
            mismatches = merged.loc[merged["example_id"] != merged["example_id_hurt"], ["row_id", "example_id", "example_id_hurt"]]
            raise ValueError(
                f"{ds}: repair and hurt OOF files disagree on example id for "
                f"{len(mismatches)} row(s); they were not built from the same "
                f"underlying features_csv in the same row order:\n{mismatches.head()}"
            )
        merged = merged.drop(columns=["example_id_hurt"])

        merged["dataset"] = ds
        merged["model"] = args.model
        merged["feature_group"] = args.feature_group
        merged["y_net_gain"] = merged["y_repair"] - merged["y_hurt"]
        merged["y_positive_gain"] = (merged["y_net_gain"] > 0).astype(int)
        merged["utility_score"] = merged["repair_score"] - merged["hurt_score"]

        out_path = out_dir / f"{ds}_{args.model}_{args.feature_group}_utility_scores.csv"
        merged.to_csv(out_path, index=False)

        rows.append(
            {
                "dataset": ds,
                "model": args.model,
                "n": len(merged),
                "repairs": int(merged["y_repair"].sum()),
                "hurts": int(merged["y_hurt"].sum()),
                "mean_repair_score": float(merged["repair_score"].mean()),
                "mean_hurt_score": float(merged["hurt_score"].mean()),
                "mean_utility_score": float(merged["utility_score"].mean()),
                "out_csv": str(out_path),
            }
        )

    summary = pd.DataFrame(rows)
    summary_path = out_dir / f"utility_score_summary_{args.model}.csv"
    summary.to_csv(summary_path, index=False)

    print(summary.to_string(index=False))
    print(f"Wrote: {summary_path}")


if __name__ == "__main__":
    main()
