#!/usr/bin/env python3
"""
Summarize semantic/no-answer repairability experiments.

Outputs:
- outputs/tables/semantic_no_answer_summary.csv
- outputs/tables/semantic_no_answer_table.tex
- outputs/tables/semantic_no_answer_diagnostics.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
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
    p.add_argument("--metrics_csv", default="outputs/rich_oof_semantic/all_metrics.csv")
    p.add_argument("--out_dir", default="outputs/tables")
    return p.parse_args()


def fmt3(x):
    if pd.isna(x):
        return "--"
    return f"{x:.3f}"


def fmt_delta(x):
    if pd.isna(x):
        return "--"
    sign = "+" if x >= 0 else ""
    return f"{sign}{x:.3f}"


def latex_escape(s: str) -> str:
    return (
        str(s)
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
    )


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.metrics_csv)
    df = df[df["target"] == "repair"].copy()

    # Main comparison: canonical-style standard logistic vs rich_semantic_no_answer logistic/RF.
    std = df[(df["feature_group"] == "standard") & (df["model"] == "logistic")]
    sem_log = df[(df["feature_group"] == "rich_semantic_no_answer") & (df["model"] == "logistic")]
    sem_rf = df[(df["feature_group"] == "rich_semantic_no_answer") & (df["model"] == "rf")]

    rows = []
    for ds in DATASET_ORDER:
        s = std[std["dataset"] == ds]
        l = sem_log[sem_log["dataset"] == ds]
        r = sem_rf[sem_rf["dataset"] == ds]

        if len(s) == 0:
            continue

        s = s.iloc[0]
        lrow = l.iloc[0] if len(l) else None
        rrow = r.iloc[0] if len(r) else None

        std_auc = float(s["auroc"])
        log_auc = float(lrow["auroc"]) if lrow is not None else np.nan
        rf_auc = float(rrow["auroc"]) if rrow is not None else np.nan

        best_sem_auc = np.nanmax([log_auc, rf_auc])
        best_sem_model = "logistic" if log_auc >= rf_auc or pd.isna(rf_auc) else "rf"

        rows.append(
            {
                "dataset": ds,
                "display_dataset": DISPLAY.get(ds, ds),
                "n": int(s["n"]),
                "repairs": int(s["positives"]),
                "standard_logistic_auroc": std_auc,
                "semantic_logistic_auroc": log_auc,
                "semantic_rf_auroc": rf_auc,
                "best_semantic_auroc": best_sem_auc,
                "best_semantic_model": best_sem_model,
                "semantic_minus_standard": best_sem_auc - std_auc,
                "standard_n_features": int(s["n_features"]),
                "semantic_logistic_n_features": int(lrow["n_features"]) if lrow is not None else np.nan,
                "semantic_rf_n_features": int(rrow["n_features"]) if rrow is not None else np.nan,
            }
        )

    summary = pd.DataFrame(rows)
    summary_path = out_dir / "semantic_no_answer_summary.csv"
    summary.to_csv(summary_path, index=False)

    # Diagnostics: answer leakage groups.
    diag_groups = ["baseline_answer_safe", "label_artifacts_only", "question_only", "candidate_only"]
    diagnostics = df[
        (df["model"] == "logistic")
        & (df["feature_group"].isin(diag_groups))
    ].copy()
    diag_path = out_dir / "semantic_no_answer_diagnostics.csv"
    diagnostics.to_csv(diag_path, index=False)

    # LaTeX table.
    tex_lines = []
    tex_lines.append("\\begin{table}[t]")
    tex_lines.append("\\centering")
    tex_lines.append("\\small")
    tex_lines.append("\\begin{tabular}{lrrrrr}")
    tex_lines.append("\\toprule")
    tex_lines.append(
        "Dataset & $N$ & Repairs & Standard AUROC & Semantic AUROC & $\\Delta$ \\\\"
    )
    tex_lines.append("\\midrule")

    for _, row in summary.iterrows():
        tex_lines.append(
            f"{latex_escape(row['display_dataset'])} & "
            f"{int(row['n'])} & "
            f"{int(row['repairs'])} & "
            f"{fmt3(row['standard_logistic_auroc'])} & "
            f"{fmt3(row['best_semantic_auroc'])} "
            f"({latex_escape(row['best_semantic_model'])}) & "
            f"{fmt_delta(row['semantic_minus_standard'])} \\\\"
        )

    tex_lines.append("\\bottomrule")
    tex_lines.append("\\end{tabular}")
    tex_lines.append(
        "\\caption{Repairability prediction using clean semantic/structural "
        "features that exclude gold labels, fallback outputs, dataset identity, "
        "and baseline answer-text shortcuts. Standard uses uncertainty and "
        "disagreement features only. Semantic reports the better of logistic "
        "regression and random forest for \\texttt{rich\\_semantic\\_no\\_answer}.}"
    )
    tex_lines.append("\\label{tab:semantic-no-answer-repairability}")
    tex_lines.append("\\end{table}")

    tex_path = out_dir / "semantic_no_answer_table.tex"
    tex_path.write_text("\n".join(tex_lines) + "\n")

    print("Main summary:")
    print(summary.to_string(index=False))
    print()
    print(f"Wrote: {summary_path}")
    print(f"Wrote: {diag_path}")
    print(f"Wrote: {tex_path}")

    print()
    print("Diagnostic leakage checks:")
    cols = ["dataset", "model", "feature_group", "auroc", "n_features"]
    print(diagnostics[cols].sort_values(["dataset", "feature_group"]).to_string(index=False))


if __name__ == "__main__":
    main()
