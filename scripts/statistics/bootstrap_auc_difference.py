#!/usr/bin/env python3
"""
Bootstrap paired AUROC difference between two OOF prediction files.

This compares:
  baseline score AUROC
  semantic/structural score AUROC

The two files must contain the same examples in the same row_id space.
This script supports the OOF format produced by train_rich_repairability_oof.py:

  row_id, y_true, y_score

Example:
python scripts/statistics/bootstrap_auc_difference.py \
  --baseline_oof outputs/rich_oof_semantic_strict/fever_repair_logistic_standard_oof.csv \
  --challenger_oof outputs/rich_oof_semantic_strict/fever_repair_rf_rich_semantic_no_answer_oof.csv \
  --dataset fever \
  --out_csv outputs/statistics/strict_structural_auc_diffs.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--baseline_oof", required=True)
    p.add_argument("--challenger_oof", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--baseline_name", default="standard")
    p.add_argument("--challenger_name", default="strict_structural")
    p.add_argument("--n_boot", type=int, default=5000)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out_csv", required=True)
    return p.parse_args()


def safe_auc(y, s):
    y = np.asarray(y).astype(int)
    s = np.asarray(s).astype(float)
    if len(np.unique(y)) < 2:
        return np.nan
    return float(roc_auc_score(y, s))


def safe_ap(y, s):
    y = np.asarray(y).astype(int)
    s = np.asarray(s).astype(float)
    if len(np.unique(y)) < 2:
        return np.nan
    return float(average_precision_score(y, s))


def bootstrap_diff(y, base_score, challenger_score, metric_fn, n_boot, seed):
    rng = np.random.default_rng(seed)
    n = len(y)
    vals = []

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if len(np.unique(yb)) < 2:
            continue

        base_metric = metric_fn(yb, base_score[idx])
        challenger_metric = metric_fn(yb, challenger_score[idx])
        vals.append(challenger_metric - base_metric)

    vals = np.asarray(vals, dtype=float)

    return {
        "diff_mean": float(np.mean(vals)),
        "diff_ci_low": float(np.percentile(vals, 2.5)),
        "diff_ci_high": float(np.percentile(vals, 97.5)),
        "n_boot_effective": int(len(vals)),
    }


def load_and_merge(baseline_oof, challenger_oof):
    base = pd.read_csv(baseline_oof)
    chal = pd.read_csv(challenger_oof)

    required = {"row_id", "y_true", "y_score"}
    missing_base = required - set(base.columns)
    missing_chal = required - set(chal.columns)

    if missing_base:
        raise ValueError(f"Baseline OOF missing columns: {missing_base}")
    if missing_chal:
        raise ValueError(f"Challenger OOF missing columns: {missing_chal}")

    merged = base[["row_id", "y_true", "y_score"]].rename(
        columns={"y_score": "baseline_score"}
    ).merge(
        chal[["row_id", "y_true", "y_score"]].rename(
            columns={"y_true": "y_true_challenger", "y_score": "challenger_score"}
        ),
        on="row_id",
        how="inner",
    )

    if len(merged) != len(base) or len(merged) != len(chal):
        raise ValueError(
            f"OOF row mismatch: base={len(base)}, challenger={len(chal)}, merged={len(merged)}"
        )

    if not (merged["y_true"] == merged["y_true_challenger"]).all():
        raise ValueError("y_true mismatch between OOF files")

    return merged


def append_or_replace(out_csv: Path, row: dict):
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    row_df = pd.DataFrame([row])

    if out_csv.exists():
        old = pd.read_csv(out_csv)
        keep = ~(
            (old["dataset"] == row["dataset"])
            & (old["baseline_name"] == row["baseline_name"])
            & (old["challenger_name"] == row["challenger_name"])
            & (old["seed"] == row["seed"])
            & (old["n_boot"] == row["n_boot"])
        )
        new = pd.concat([old.loc[keep], row_df], ignore_index=True)
    else:
        new = row_df

    new.to_csv(out_csv, index=False)


def main():
    args = parse_args()

    merged = load_and_merge(args.baseline_oof, args.challenger_oof)

    y = merged["y_true"].to_numpy().astype(int)
    base_score = merged["baseline_score"].to_numpy().astype(float)
    challenger_score = merged["challenger_score"].to_numpy().astype(float)

    base_auc = safe_auc(y, base_score)
    challenger_auc = safe_auc(y, challenger_score)
    base_ap = safe_ap(y, base_score)
    challenger_ap = safe_ap(y, challenger_score)

    auc_diff = bootstrap_diff(
        y,
        base_score,
        challenger_score,
        safe_auc,
        args.n_boot,
        args.seed,
    )

    ap_diff = bootstrap_diff(
        y,
        base_score,
        challenger_score,
        safe_ap,
        args.n_boot,
        args.seed + 1000,
    )

    row = {
        "dataset": args.dataset,
        "n": int(len(y)),
        "positives": int(y.sum()),
        "positive_rate": float(y.mean()),
        "baseline_name": args.baseline_name,
        "challenger_name": args.challenger_name,
        "baseline_auroc": base_auc,
        "challenger_auroc": challenger_auc,
        "delta_auroc": challenger_auc - base_auc,
        "delta_auroc_ci_low": auc_diff["diff_ci_low"],
        "delta_auroc_ci_high": auc_diff["diff_ci_high"],
        "baseline_pr_auc": base_ap,
        "challenger_pr_auc": challenger_ap,
        "delta_pr_auc": challenger_ap - base_ap,
        "delta_pr_auc_ci_low": ap_diff["diff_ci_low"],
        "delta_pr_auc_ci_high": ap_diff["diff_ci_high"],
        "n_boot": args.n_boot,
        "seed": args.seed,
        "baseline_oof": args.baseline_oof,
        "challenger_oof": args.challenger_oof,
    }

    append_or_replace(Path(args.out_csv), row)

    print(pd.DataFrame([row]).to_string(index=False))
    print(f"Wrote/updated: {args.out_csv}")


if __name__ == "__main__":
    main()
