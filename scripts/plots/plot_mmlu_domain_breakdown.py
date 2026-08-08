#!/usr/bin/env python3
"""
Plot MMLU domain-level repairability AUROC.

Uses RF strict structural domain breakdown by default.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="outputs/mmlu_breakdown_strict_rf/mmlu_domain_breakdown.csv")
    p.add_argument("--out_png", default="outputs/figures/mmlu_domain_breakdown_rf.png")
    p.add_argument("--out_pdf", default="outputs/figures/mmlu_domain_breakdown_rf.pdf")
    return p.parse_args()


def clean_domain_name(x):
    return str(x).replace("\n", " ").strip()


def main():
    args = parse_args()

    df = pd.read_csv(args.csv)
    if df.empty:
        raise ValueError(f"Domain CSV is empty: {args.csv}")

    df["domain_norm"] = df["domain_norm"].map(clean_domain_name)
    df = df.sort_values("delta_auroc", ascending=False).reset_index(drop=True)

    x = np.arange(len(df))
    width = 0.38

    fig, ax = plt.subplots(figsize=(8.5, 4.8))

    ax.bar(x - width / 2, df["standard_auroc"], width, label="Standard")
    ax.bar(x + width / 2, df["semantic_auroc"], width, label="Strict structural")

    ax.set_ylabel("Repairability AUROC")
    ax.set_xlabel("MMLU domain")
    ax.set_xticks(x)
    ax.set_xticklabels(df["domain_norm"], rotation=20, ha="right")
    ax.set_ylim(0.0, 1.0)
    ax.legend()
    ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.5)

    for i, row in df.iterrows():
        delta = row["delta_auroc"]
        label = f"{delta:+.3f}"
        y = max(row["standard_auroc"], row["semantic_auroc"]) + 0.025
        ax.text(i, y, label, ha="center", va="bottom", fontsize=8)

    fig.tight_layout()

    Path(args.out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_png, dpi=300, bbox_inches="tight")
    fig.savefig(args.out_pdf, bbox_inches="tight")

    print(df.to_string(index=False))
    print(f"Wrote: {args.out_png}")
    print(f"Wrote: {args.out_pdf}")


if __name__ == "__main__":
    main()
