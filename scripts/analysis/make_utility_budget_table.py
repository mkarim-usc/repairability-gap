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


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="outputs/utility_scores_strict/utility_budget_routing_bootstrap.csv")
    p.add_argument("--model", default="rf", choices=["logistic", "rf"])
    p.add_argument("--out_tex", default="outputs/tables_semantic_strict/utility_budget_routing_rf_table.tex")
    p.add_argument("--out_csv", default="outputs/tables_semantic_strict/utility_budget_routing_rf_table.csv")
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
    df = df[df["model"] == args.model].copy()

    order_ds = {"fever": 0, "simpleqa": 1, "truthfulqa": 2, "mmlu": 3}
    df["order"] = df["dataset"].map(order_ds)
    df = df.sort_values(["order", "budget"])

    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False)

    lines = []
    lines.append("\\begin{table}[t]")
    lines.append("\\centering")
    lines.append("\\small")
    lines.append("\\begin{tabular}{llrrrr}")
    lines.append("\\toprule")
    lines.append("Dataset & Budget & Uncertainty Acc. & Utility Acc. & $\\Delta$ & 95\\% CI \\\\")
    lines.append("\\midrule")

    for _, r in df.iterrows():
        ci = f"[{fmt_delta(r['diff_ci_low'])}, {fmt_delta(r['diff_ci_high'])}]"
        lines.append(
            f"{DISPLAY.get(r['dataset'], r['dataset'])} & "
            f"{fmt(r['budget'])} & "
            f"{fmt(r['uncertainty_acc'])} & "
            f"{fmt(r['utility_acc'])} & "
            f"{fmt_delta(r['utility_minus_uncertainty'])} & "
            f"{ci} \\\\"
        )

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append(
        "\\caption{Matched-budget routing comparison between uncertainty-only routing and "
        "predicted-utility routing using $\\hat{P}(repair)-\\hat{P}(hurt)$. Confidence "
        "intervals are paired bootstrap intervals over examples.}"
    )
    lines.append(f"\\label{{tab:utility-budget-routing-{args.model}}}")
    lines.append("\\end{table}")

    Path(args.out_tex).write_text("\n".join(lines) + "\n")

    print(df.to_string(index=False))
    print(f"Wrote: {args.out_csv}")
    print(f"Wrote: {args.out_tex}")


if __name__ == "__main__":
    main()
