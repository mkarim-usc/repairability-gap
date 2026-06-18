#!/usr/bin/env python3

import argparse
import json
from pathlib import Path

import pandas as pd


DATASETS = {
    "FEVER": "fever_gpt_candidate_pool.jsonl",
    "SimpleQA": "simpleqa_gpt_candidate_pool.jsonl",
    "TruthfulQA": "truthfulqa_gpt_candidate_pool.jsonl",
    "MMLU": "mmlu_gpt_candidate_pool_3000.jsonl",
}


def read_jsonl(path: Path) -> pd.DataFrame:
    rows = []
    with path.open() as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir", required=True)
    parser.add_argument("--out_csv", required=True)
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    records = []

    for dataset, filename in DATASETS.items():
        path = raw_dir / filename
        if not path.exists():
            raise FileNotFoundError(path)

        df = read_jsonl(path)

        required = [
            "baseline_correct",
            "strong_correct",
            "repair",
            "hurt",
        ]

        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"{dataset} missing columns: {missing}")

        n = len(df)
        baseline_correct = int(df["baseline_correct"].sum())
        strong_correct = int(df["strong_correct"].sum())
        repairs = int(df["repair"].sum())
        hurts = int(df["hurt"].sum())

        baseline_acc = baseline_correct / n
        strong_acc = strong_correct / n
        oracle_acc = (baseline_correct + repairs) / n
        oracle_gain = oracle_acc - baseline_acc

        # Sanity identity:
        # strong_correct = baseline_correct - hurts + repairs
        strong_identity = baseline_correct - hurts + repairs

        if strong_identity != strong_correct:
            raise AssertionError(
                f"{dataset}: strong identity failed. "
                f"computed {strong_identity}, actual {strong_correct}"
            )

        records.append(
            {
                "dataset": dataset,
                "n": n,
                "baseline_correct": baseline_correct,
                "strong_correct": strong_correct,
                "repairs": repairs,
                "hurts": hurts,
                "baseline_acc": round(baseline_acc, 6),
                "strong_acc": round(strong_acc, 6),
                "oracle_acc": round(oracle_acc, 6),
                "oracle_gain": round(oracle_gain, 6),
                "repair_hurt_ratio": round(repairs / hurts, 6) if hurts else None,
                "path": str(path),
            }
        )

    out = pd.DataFrame(records)
    print(out.to_string(index=False))

    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    print(f"\nWrote: {out_path}")


if __name__ == "__main__":
    main()
