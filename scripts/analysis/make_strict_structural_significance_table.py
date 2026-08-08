#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


DISPLAY = {
    "fever": "FEVER",
    "simpleqa": "SimpleQA",
    "truthfulqa": "TruthfulQA",
    "mmlu": "MMLU",
}

ORDER = ["fever", "simpleqa", "truthfulqa", "mmlu"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="outputs/statistics/strict_structural_auc_diffs.csv")
    p.add_argument("--out_tex", default="outputs/tables_semantic_strict/strict_structural_auc_diff_table.tex")
    p.add_argument("--out_csv", default="outputs/tables_semantic_strict/strict_structural_auc_diff_table.csv")
    return p.parse_args()


def fmt(x):
    if pd.isna(x):
        return "--"
    return f"{x:.3f}"


def fmt_delta(x):
    if pd.isna(x):
        return "--"
    return f"{'+' if x >= 0 else ''}{x:.3f}"


def main():
    args = parse_args()
    df = pd.read_csv(args.csv)

    df["order"] = df["dataset"].map({d: i for i, d in enumerate(ORDER)})
    df = df.sort_values("order")

    out = df[
        [
            "dataset",
            "n",
            "positives",
            "baseline_auroc",
            "challenger_auroc",
            "delta_auroc",
            "delta_auroc_ci_low",
            "delta_auroc_ci_high",
            "baseline_pr_auc",
            "challenger_pr_auc",
            "delta_pr_auc",
            "delta_pr_auc_ci_low",
            "delta_pr_auc_ci_high",
        ]
    ].copy()

    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out_csv, index=False)

    lines = []
    lines.append("\\begin{table}[t]")
    lines.append("\\centering")
    lines.append("\\small")
    lines.append("\\begin{tabular}{lrrrrr}")
    lines.append("\\toprule")
    lines.append("Dataset & $N$ & Repairs & Standard AUROC & Structural AUROC & $\\Delta$ AUROC \\\\")
    lines.append("\\midrule")

    for _, r in out.iterrows():
        ci = f"[{fmt_delta(r['delta_auroc_ci_low'])}, {fmt_delta(r['delta_auroc_ci_high'])}]"
        lines.append(
            f"{DISPLAY.get(r['dataset'], r['dataset'])} & "
            f"{int(r['n'])} & "
            f"{int(r['positives'])} & "
            f"{fmt(r['baseline_auroc'])} & "
            f"{fmt(r['challenger_auroc'])} & "
            f"{fmt_delta(r['delta_auroc'])} {ci} \\\\"
        )

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append(
        "\\caption{Paired bootstrap comparison of standard uncertainty features and strict "
        "pre-fallback structural features for repairability prediction. Intervals are 95\\% "
        "bootstrap confidence intervals for the AUROC difference.}"
    )
    lines.append("\\label{tab:strict-structural-auc-diff}")
    lines.append("\\end{table}")

    Path(args.out_tex).write_text("\n".join(lines) + "\n")

    print(out.to_string(index=False))
    print(f"Wrote: {args.out_csv}")
    print(f"Wrote: {args.out_tex}")


if __name__ == "__main__":
    main()
