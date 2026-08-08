#!/usr/bin/env python3
"""
Archived, reproducible version of the exploratory "hybrid routing" sweep
(paper Section 6.3 / E3), addressing professor comment 4c (route by
disagreement + confidence threshold) and comment 7 (archive per-example
predictions instead of leaving this exploratory).

The paper's original E3 combined vote share, entropy, disagreement, and
vote margin as simultaneous threshold conditions but did not archive
per-example routed predictions, so no bootstrap CI was possible. This
script instead builds ONE continuous composite ranking score from the same
four canonical signals, so it can be evaluated with the same matched-budget
+ paired-bootstrap machinery as every other routing policy in the paper:

    hybrid_score = z(p_err_raw) + z(1 - vote_margin) + z(entropy) + disagreement_flag

All four inputs are pre-fallback and already present in the canonical
features_csv -- no new features or API calls required.

Usage:
python scripts/analysis/build_hybrid_threshold_score.py \
  --features_dir outputs/rich_features \
  --out_dir outputs/hybrid_routing \
  --datasets fever simpleqa truthfulqa mmlu
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def zscore(x: pd.Series) -> pd.Series:
    std = x.std()
    if std == 0 or np.isnan(std):
        return pd.Series(np.zeros(len(x)), index=x.index)
    return (x - x.mean()) / std


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--datasets", nargs="+", default=["fever", "simpleqa", "truthfulqa", "mmlu"])
    args = parser.parse_args()

    features_dir = Path(args.features_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    required_cols = ["id", "p_err_raw", "vote_margin", "entropy", "disagreement_flag"]

    summary = []
    for ds in args.datasets:
        features_csv = features_dir / f"{ds}_rich_features.csv"
        if not features_csv.exists():
            print(f"[skip] {ds}: {features_csv} not found")
            continue

        df = pd.read_csv(features_csv)
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            raise ValueError(f"{features_csv} missing columns: {missing}")

        hybrid = (
            zscore(df["p_err_raw"])
            + zscore(1.0 - df["vote_margin"])
            + zscore(df["entropy"])
            + df["disagreement_flag"].astype(float)
        )

        out = pd.DataFrame({"id": df["id"], "hybrid_score": hybrid})
        out_csv = out_dir / f"{ds}_hybrid_score.csv"
        out.to_csv(out_csv, index=False)

        summary.append({"dataset": ds, "n": len(out), "hybrid_score_mean": hybrid.mean(), "hybrid_score_std": hybrid.std(), "out_csv": str(out_csv)})
        print(f"[{ds}] wrote {out_csv}")

    summary_df = pd.DataFrame(summary)
    summary_path = out_dir / "hybrid_score_build_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print("\n=== SUMMARY ===")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
