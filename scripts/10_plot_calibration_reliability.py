#!/usr/bin/env python3

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def compute_bins(df, confidence_col, correct_col, n_bins):
    data = df[[confidence_col, correct_col]].dropna().copy()
    data[confidence_col] = data[confidence_col].astype(float)
    data[correct_col] = data[correct_col].astype(int)

    bins = np.linspace(0.0, 1.0, n_bins + 1)

    rows = []
    for i in range(n_bins):
        lo = bins[i]
        hi = bins[i + 1]

        if i == n_bins - 1:
            mask = (data[confidence_col] >= lo) & (data[confidence_col] <= hi)
        else:
            mask = (data[confidence_col] >= lo) & (data[confidence_col] < hi)

        part = data.loc[mask]
        if len(part) == 0:
            continue

        rows.append(
            {
                "bin_low": lo,
                "bin_high": hi,
                "n": len(part),
                "avg_confidence": float(part[confidence_col].mean()),
                "accuracy": float(part[correct_col].mean()),
            }
        )

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features_csv", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--out_png", required=True)
    parser.add_argument("--out_csv", default=None)
    parser.add_argument("--confidence_col", default="vote_share")
    parser.add_argument("--correct_col", default="baseline_correct")
    parser.add_argument("--n_bins", type=int, default=10)

    args = parser.parse_args()

    df = pd.read_csv(args.features_csv)

    for col in [args.confidence_col, args.correct_col]:
        if col not in df.columns:
            raise ValueError(f"Missing column {col}. Available columns: {list(df.columns)}")

    bins_df = compute_bins(
        df=df,
        confidence_col=args.confidence_col,
        correct_col=args.correct_col,
        n_bins=args.n_bins,
    )

    out_png = Path(args.out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(5.2, 4.2))
    plt.plot([0, 1], [0, 1], linestyle="--", linewidth=1)
    plt.plot(
        bins_df["avg_confidence"],
        bins_df["accuracy"],
        marker="o",
        linewidth=1.5,
    )
    plt.xlabel("Predicted Confidence")
    plt.ylabel("Observed Accuracy")
    plt.title(args.dataset)
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()

    print(f"Wrote: {out_png}")

    if args.out_csv:
        out_csv = Path(args.out_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        bins_df.to_csv(out_csv, index=False)
        print(f"Wrote: {out_csv}")


if __name__ == "__main__":
    main()
