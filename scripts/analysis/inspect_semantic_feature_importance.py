#!/usr/bin/env python3
"""
Collect top feature importances for rich_semantic_no_answer.

Outputs:
- outputs/tables/semantic_feature_importance_top20.csv
- outputs/tables/semantic_feature_importance_top20.tex
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


DATASET_ORDER = ["fever", "simpleqa", "truthfulqa", "mmlu"]
DISPLAY = {
    "fever": "FEVER",
    "simpleqa": "SimpleQA",
    "truthfulqa": "TruthfulQA",
    "mmlu": "MMLU",
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--in_dir", default="outputs/rich_oof_semantic")
    p.add_argument("--out_dir", default="outputs/tables")
    p.add_argument("--model", default="logistic", choices=["logistic", "rf"])
    p.add_argument("--top_k", type=int, default=20)
    return p.parse_args()


def latex_escape(s: str) -> str:
    return (
        str(s)
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
    )


def main():
    args = parse_args()
    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for ds in DATASET_ORDER:
        path = in_dir / f"{ds}_repair_{args.model}_rich_semantic_no_answer_feature_importance.csv"
        if not path.exists():
            print(f"Missing: {path}")
            continue

        imp = pd.read_csv(path).head(args.top_k).copy()
        imp.insert(0, "dataset", ds)
        imp.insert(1, "display_dataset", DISPLAY.get(ds, ds))
        rows.append(imp)

    if not rows:
        raise SystemExit("No feature importance files found.")

    all_imp = pd.concat(rows, ignore_index=True)
    csv_path = out_dir / f"semantic_feature_importance_top{args.top_k}_{args.model}.csv"
    all_imp.to_csv(csv_path, index=False)

    tex_lines = []
    tex_lines.append("\\begin{table}[t]")
    tex_lines.append("\\centering")
    tex_lines.append("\\scriptsize")
    tex_lines.append("\\begin{tabular}{llrr}")
    tex_lines.append("\\toprule")
    tex_lines.append("Dataset & Feature & Importance & Rank \\\\")
    tex_lines.append("\\midrule")

    for ds in DATASET_ORDER:
        sub = all_imp[all_imp["dataset"] == ds].head(args.top_k)
        if sub.empty:
            continue
        for _, row in sub.iterrows():
            tex_lines.append(
                f"{latex_escape(row['display_dataset'])} & "
                f"\\texttt{{{latex_escape(row['feature'])}}} & "
                f"{float(row['importance']):.4f} & "
                f"{int(row['rank'])} \\\\"
            )
        tex_lines.append("\\midrule")

    if tex_lines[-1] == "\\midrule":
        tex_lines.pop()

    tex_lines.append("\\bottomrule")
    tex_lines.append("\\end{tabular}")
    tex_lines.append(
        "\\caption{Top clean semantic/structural features for repairability prediction. "
        "Features are from \\texttt{rich\\_semantic\\_no\\_answer}, which excludes "
        "answer-text shortcuts, gold labels, fallback outputs, and dataset identity flags.}"
    )
    tex_lines.append(f"\\label{{tab:semantic-feature-importance-{args.model}}}")
    tex_lines.append("\\end{table}")

    tex_path = out_dir / f"semantic_feature_importance_top{args.top_k}_{args.model}.tex"
    tex_path.write_text("\n".join(tex_lines) + "\n")

    print(all_imp[["dataset", "rank", "feature", "importance", "importance_abs"]].to_string(index=False))
    print()
    print(f"Wrote: {csv_path}")
    print(f"Wrote: {tex_path}")


if __name__ == "__main__":
    main()
