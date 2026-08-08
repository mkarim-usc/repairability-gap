#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


SUBJECT_KEYS = [
    "subject",
    "mmlu_subject",
    "category",
    "subcategory",
    "task_subject",
    "mmlu_category",
    "source_subject",
]

DOMAIN_KEYS = [
    "domain",
    "mmlu_domain",
    "supercategory",
    "mmlu_supercategory",
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--features_csv", default="outputs/rich_features/mmlu_rich_features.csv")
    p.add_argument("--raw_jsonl", required=True)
    p.add_argument("--out_csv", default="outputs/rich_features/mmlu_rich_features_with_subject.csv")
    return p.parse_args()


def first_existing(obj, keys):
    for k in keys:
        if k in obj and obj[k] not in [None, ""]:
            return obj[k]
    return None


def main():
    args = parse_args()

    features = pd.read_csv(args.features_csv)
    raw_path = Path(args.raw_jsonl)

    subjects = []
    domains = []

    with raw_path.open() as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            subjects.append(first_existing(obj, SUBJECT_KEYS))
            domains.append(first_existing(obj, DOMAIN_KEYS))

    if len(subjects) != len(features):
        raise ValueError(
            f"Row mismatch: features has {len(features)} rows but raw JSONL has {len(subjects)} rows. "
            "Need the exact raw candidate pool used to build this MMLU feature CSV."
        )

    features["subject"] = subjects
    features["domain"] = domains

    if features["subject"].isna().all():
        raise ValueError(
            "No subject metadata found in the raw JSONL. Inspect raw keys and add the correct key "
            "to SUBJECT_KEYS in this script."
        )

    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(args.out_csv, index=False)

    print(f"Wrote: {args.out_csv}")
    print("Subject counts:")
    print(features["subject"].value_counts(dropna=False).head(30).to_string())

    if not features["domain"].isna().all():
        print("\nDomain counts:")
        print(features["domain"].value_counts(dropna=False).head(30).to_string())


if __name__ == "__main__":
    main()
