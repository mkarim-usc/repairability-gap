#!/usr/bin/env python3
import argparse
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nonbootstrap", required=True)
    ap.add_argument("--bootstrap", required=True)
    ap.add_argument("--out_csv", required=True)
    args = ap.parse_args()

    nb = pd.read_csv(args.nonbootstrap)
    bs = pd.read_csv(args.bootstrap)

    keys = ["dataset", "model", "budget"]
    cols = [
        "baseline_acc",
        "strong_acc",
        "uncertainty_acc",
        "utility_acc",
        "utility_minus_uncertainty",
    ]

    nb = nb[keys + cols].copy()
    bs = bs[keys + cols + ["diff_ci_low", "diff_ci_high"]].copy()

    merged = nb.merge(
        bs,
        on=keys,
        suffixes=("_nonbootstrap", "_bootstrap"),
        validate="one_to_one",
    )

    for c in cols:
        merged[f"{c}_delta"] = merged[f"{c}_nonbootstrap"] - merged[f"{c}_bootstrap"]

    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(args.out_csv, index=False)

    delta_cols = [f"{c}_delta" for c in cols]
    print(merged[keys + delta_cols].to_string(index=False))
    print()
    print("Max absolute deltas:")
    for c in delta_cols:
        print(c, merged[c].abs().max())
    print("Wrote:", args.out_csv)


if __name__ == "__main__":
    main()
