#!/usr/bin/env python3
"""
One consolidated table comparing every routing strategy tested in this
project, at a single matched budget, across all datasets -- the "did you
compare against stronger routing baselines?" table a reviewer will look for.

Combines:
  uncertainty-only          (p_err_raw, built into every features_csv)
  learned baseline-error    (Phase 3, 4a)
  repair-only, structural   (repair OOF, rich_semantic_no_answer features)
  utility (repair - hurt)   (Phase 2/paper, direct 2-predictor)

All four are evaluated at the same budget with the same paired-bootstrap
design, so the accuracy numbers are directly comparable within a dataset.

Usage:
python scripts/analysis/build_consolidated_baselines_table.py \
  --features_dir outputs/rich_features \
  --baseline_wrong_oof_dir outputs/utility_oof_strict \
  --repair_oof_dir outputs/oof \
  --utility_dir outputs/utility_scores_strict \
  --budget 0.3 \
  --datasets fever simpleqa truthfulqa mmlu \
  --out_csv outputs/tables/consolidated_baselines_30pct.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def top_budget_accuracy(base_correct, strong_correct, score, budget):
    n = len(score)
    k = int(round(budget * n))
    route = np.zeros(n, dtype=bool)
    if k > 0:
        order = np.argsort(-score, kind="mergesort")
        route[order[:k]] = True
    final_correct = np.where(route, strong_correct, base_correct)
    return float(final_correct.mean())


def bootstrap_ci(base_correct, strong_correct, score, budget, n_boot, seed):
    rng = np.random.default_rng(seed)
    n = len(base_correct)
    accs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        accs.append(top_budget_accuracy(base_correct[idx], strong_correct[idx], score[idx], budget))
    accs = np.asarray(accs)
    return float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))


def load_and_align(path, id_col, score_col, feat, label):
    if not Path(path).exists():
        return None
    df = pd.read_csv(path)
    if id_col not in df.columns or score_col not in df.columns:
        raise ValueError(f"{path} ({label}) missing '{id_col}' or '{score_col}'")
    merged = feat[["id"]].merge(df[[id_col, score_col]].rename(columns={id_col: "id", score_col: "score"}), on="id", how="left")
    if merged["score"].isna().any():
        raise ValueError(f"{label}: {merged['score'].isna().sum()} ids in features_csv missing from {path}")
    return merged["score"].to_numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features_dir", required=True)
    parser.add_argument("--baseline_wrong_oof_dir", required=True)
    parser.add_argument("--repair_oof_dir", required=True)
    parser.add_argument("--utility_dir", required=True)
    parser.add_argument("--model", default="rf")
    parser.add_argument("--budget", type=float, default=0.3)
    parser.add_argument("--n_boot", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--datasets", nargs="+", default=["fever", "simpleqa", "truthfulqa", "mmlu"])
    parser.add_argument("--out_csv", required=True)
    args = parser.parse_args()

    rows = []
    for ds in args.datasets:
        feat_path = Path(args.features_dir) / f"{ds}_rich_features.csv"
        if not feat_path.exists():
            print(f"[skip] {ds}: {feat_path} not found")
            continue
        feat = pd.read_csv(feat_path)

        base_correct = feat["baseline_correct"].astype(int).to_numpy()
        strong_correct = feat["strong_correct"].astype(int).to_numpy()
        uncertainty_score = feat["p_err_raw"].astype(float).to_numpy()

        bw_path = Path(args.baseline_wrong_oof_dir) / f"{ds}_baseline_wrong_{args.model}_rich_semantic_no_answer_oof.csv"
        bw_score = load_and_align(bw_path, "example_id", "y_score", feat, "baseline_wrong")

        repair_path = Path(args.repair_oof_dir) / f"{ds}_repair_{args.model}_rich_semantic_no_answer_oof.csv"
        repair_score = load_and_align(repair_path, "example_id", "y_score", feat, "repair_only")

        utility_path = Path(args.utility_dir) / f"{ds}_{args.model}_rich_semantic_no_answer_utility_scores.csv"
        utility_score = load_and_align(utility_path, "example_id", "utility_score", feat, "utility")

        strategies = {
            "uncertainty": uncertainty_score,
            "baseline_error": bw_score,
            "repair_only": repair_score,
            "utility_repair_minus_hurt": utility_score,
        }

        row = {"dataset": ds}
        for name, score in strategies.items():
            if score is None:
                row[f"{name}_acc"] = None
                row[f"{name}_ci"] = None
                continue
            acc = top_budget_accuracy(base_correct, strong_correct, score, args.budget)
            lo, hi = bootstrap_ci(base_correct, strong_correct, score, args.budget, args.n_boot, args.seed)
            row[f"{name}_acc"] = round(acc, 4)
            row[f"{name}_ci"] = f"[{lo:.3f}, {hi:.3f}]"
        rows.append(row)

    out = pd.DataFrame(rows)
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out_csv, index=False)
    print(out.to_string(index=False))
    print(f"\nWrote: {args.out_csv}")


if __name__ == "__main__":
    main()
