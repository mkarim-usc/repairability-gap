#!/usr/bin/env python3

import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score


def find_score_col(df):
    for c in ["repairability_score_oof", "repair_score", "score", "pred_score", "pred_prob", "repair_prob", "y_score"]:
        if c in df.columns:
            return c
    raise ValueError(f"No score column found. Columns: {list(df.columns)}")


def find_target_col(df):
    for c in ["repair", "target", "y_true", "label"]:
        if c in df.columns:
            return c
    raise ValueError(f"No target column found. Columns: {list(df.columns)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--oof_dir", required=True)
    parser.add_argument("--out_csv", required=True)
    args = parser.parse_args()

    oof_dir = Path(args.oof_dir)

    rows = []

    for path in sorted(oof_dir.rglob("*repair_oof.csv")):
        df = pd.read_csv(path)

        y_col = find_target_col(df)
        s_col = find_score_col(df)

        y = df[y_col].astype(int)
        s = df[s_col].astype(float)

        rows.append(
            {
                "file": str(path),
                "n": len(df),
                "repairs": int(y.sum()),
                "auroc": round(roc_auc_score(y, s), 6),
                "pr_auc": round(average_precision_score(y, s), 6),
            }
        )

    out = pd.DataFrame(rows)
    print(out.to_string(index=False))

    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    print(f"\nWrote: {out_path}")


if __name__ == "__main__":
    main()
