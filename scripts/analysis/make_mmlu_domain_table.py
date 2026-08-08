#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="outputs/mmlu_breakdown_strict_rf/mmlu_domain_breakdown.csv")
    p.add_argument("--out_tex", default="outputs/tables_semantic_strict/mmlu_domain_breakdown_rf_table.tex")
    p.add_argument("--out_csv", default="outputs/tables_semantic_strict/mmlu_domain_breakdown_rf_table.csv")
    return p.parse_args()


def clean(x):
    return str(x).replace("\n", " ").strip()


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

    if df.empty:
        raise ValueError(f"Domain CSV is empty: {args.csv}")

    df["domain_norm"] = df["domain_norm"].map(clean)
    df = df.sort_values("delta_auroc", ascending=False)

    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False)

    lines = []
    lines.append("\\begin{table}[t]")
    lines.append("\\centering")
    lines.append("\\small")
    lines.append("\\begin{tabular}{lrrrrr}")
    lines.append("\\toprule")
    lines.append("Domain & $N$ & Repairs & Standard AUROC & Structural AUROC & $\\Delta$ \\\\")
    lines.append("\\midrule")

    for _, r in df.iterrows():
        lines.append(
            f"{clean(r['domain_norm'])} & "
            f"{int(r['n'])} & "
            f"{int(r['repairs'])} & "
            f"{fmt(r['standard_auroc'])} & "
            f"{fmt(r['semantic_auroc'])} & "
            f"{fmt_delta(r['delta_auroc'])} \\\\"
        )

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append(
        "\\caption{MMLU domain-level repairability prediction. Strict structural features "
        "improve repairability prediction in Humanities, Other, and STEM, but not in "
        "Social Sciences, suggesting that repairability signal is domain-dependent.}"
    )
    lines.append("\\label{tab:mmlu-domain-breakdown}")
    lines.append("\\end{table}")

    Path(args.out_tex).write_text("\n".join(lines) + "\n")

    print(df.to_string(index=False))
    print(f"Wrote: {args.out_csv}")
    print(f"Wrote: {args.out_tex}")


if __name__ == "__main__":
    main()
