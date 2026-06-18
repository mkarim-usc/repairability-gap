#!/usr/bin/env python3

import argparse
import os
import pandas as pd
from datasets import load_dataset


def save(df, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Wrote {path}: {len(df)} rows")


def prepare_simpleqa(out_dir, n, seed):
    ds = load_dataset("basicv8vc/SimpleQA", split="train")
    df = ds.to_pandas()

    qcol = "problem" if "problem" in df.columns else "question"
    acol = "answer" if "answer" in df.columns else "target"

    df = df.rename(columns={qcol: "question", acol: "answer"})
    df = df[["question", "answer"]].dropna()
    df.insert(0, "id", [f"simpleqa_{i}" for i in range(len(df))])
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)

    if n > 0:
        df = df.head(n)

    save(df, os.path.join(out_dir, "simpleqa.csv"))


def prepare_fever(out_dir, n, seed):
    ds = load_dataset("fever", "v1.0", split="train")
    df = ds.to_pandas()

    df = df[["claim", "label"]].dropna()
    df["label"] = df["label"].astype(str).str.upper()
    df.insert(0, "id", [f"fever_{i}" for i in range(len(df))])
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)

    if n > 0:
        df = df.head(n)

    save(df, os.path.join(out_dir, "fever.csv"))


def prepare_truthfulqa(out_dir, n, seed):
    ds = load_dataset("EleutherAI/truthful_qa_mc", split="validation")
    df = ds.to_pandas()
    df.insert(0, "id", [f"truthfulqa_{i}" for i in range(len(df))])
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)

    if n > 0:
        df = df.head(n)

    save(df, os.path.join(out_dir, "truthfulqa_mc.csv"))


def prepare_mmlu(out_dir, n, seed):
    # Use all subjects from cais/mmlu.
    subjects = [
        "abstract_algebra", "anatomy", "astronomy", "business_ethics",
        "clinical_knowledge", "college_biology", "college_chemistry",
        "college_computer_science", "college_mathematics", "college_medicine",
        "college_physics", "computer_security", "conceptual_physics",
        "econometrics", "electrical_engineering", "elementary_mathematics",
        "formal_logic", "global_facts", "high_school_biology",
        "high_school_chemistry", "high_school_computer_science",
        "high_school_european_history", "high_school_geography",
        "high_school_government_and_politics", "high_school_macroeconomics",
        "high_school_mathematics", "high_school_microeconomics",
        "high_school_physics", "high_school_psychology",
        "high_school_statistics", "high_school_us_history",
        "high_school_world_history", "human_aging", "human_sexuality",
        "international_law", "jurisprudence", "logical_fallacies",
        "machine_learning", "management", "marketing", "medical_genetics",
        "miscellaneous", "moral_disputes", "moral_scenarios", "nutrition",
        "philosophy", "prehistory", "professional_accounting",
        "professional_law", "professional_medicine",
        "professional_psychology", "public_relations", "security_studies",
        "sociology", "us_foreign_policy", "virology", "world_religions",
    ]

    rows = []
    for subject in subjects:
        try:
            ds = load_dataset("cais/mmlu", subject, split="test")
            df = ds.to_pandas()
            for i, row in df.iterrows():
                rows.append({
                    "id": f"mmlu_{subject}_{i}",
                    "subject": subject,
                    "question": row["question"],
                    "choices": row["choices"],
                    "answer": row["answer"],
                })
        except Exception as e:
            print(f"Skipping {subject}: {e}")

    df = pd.DataFrame(rows)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)

    if n > 0:
        df = df.head(n)

    save(df, os.path.join(out_dir, "mmlu.csv"))

    by_subject = df.groupby("subject").size().reset_index(name="n")
    save(by_subject, os.path.join(out_dir, "mmlu_subject_counts.csv"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--fever_n", type=int, default=3000)
    ap.add_argument("--simpleqa_n", type=int, default=3000)
    ap.add_argument("--truthfulqa_n", type=int, default=-1)
    ap.add_argument("--mmlu_n", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    prepare_simpleqa(args.out_dir, args.simpleqa_n, args.seed)
    prepare_fever(args.out_dir, args.fever_n, args.seed)
    prepare_truthfulqa(args.out_dir, args.truthfulqa_n, args.seed)
    prepare_mmlu(args.out_dir, args.mmlu_n, args.seed)


if __name__ == "__main__":
    main()
