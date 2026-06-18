#!/usr/bin/env python3

import argparse
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--counts_csv", required=True)
    parser.add_argument("--metrics_csv", required=True)
    parser.add_argument("--out_csv", required=True)
    parser.add_argument("--out_tex", required=True)
    args = parser.parse_args()

    counts = pd.read_csv(args.counts_csv)
    metrics = pd.read_csv(args.metrics_csv)

    # Try to infer dataset names from file paths.
    metric_rows = []
    for _, r in metrics.iterrows():
        f = str(r["file"]).lower()
        if "fever" in f:
            ds = "FEVER"
        elif "simpleqa" in f:
            ds = "SimpleQA"
        elif "truthfulqa" in f:
            ds = "TruthfulQA"
        elif "mmlu" in f:
            ds = "MMLU"
        else:
            continue

        metric_rows.append(
            {
                "dataset": ds,
                "repair_auroc": r["auroc"],
                "pr_auc": r["pr_auc"],
            }
        )

    metric_df = pd.DataFrame(metric_rows).drop_duplicates("dataset")

    final = counts.merge(metric_df, on="dataset", how="left")

    final["repairs_hurts"] = final["repairs"].astype(str) + " / " + final["hurts"].astype(str)

    # Add manually from final budgeted-routing table if needed.
    routed_gain = {
        "FEVER": "+0.000",
        "SimpleQA": "+0.014",
        "TruthfulQA": "+0.004",
        "MMLU": "+0.001",
    }

    final["routed_gain"] = final["dataset"].map(routed_gain)

    order = ["FEVER", "SimpleQA", "TruthfulQA", "MMLU"]
    final["dataset"] = pd.Categorical(final["dataset"], categories=order, ordered=True)
    final = final.sort_values("dataset")

    final_out = final[
        [
            "dataset",
            "repairs_hurts",
            "oracle_gain",
            "repair_auroc",
            "routed_gain",
            "n",
            "baseline_acc",
            "strong_acc",
            "oracle_acc",
        ]
    ]

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    final_out.to_csv(out_csv, index=False)

    print(final_out.to_string(index=False))

    tex_lines = []
    tex_lines.append("\\begin{tabular}{lrrrr}")
    tex_lines.append("\\toprule")
    tex_lines.append("Dataset & Repairs/Hurts & Oracle gain & Repair AUROC & Routed gain \\\\")
    tex_lines.append("\\midrule")

    for _, r in final_out.iterrows():
        tex_lines.append(
            f"{r['dataset']} & {r['repairs_hurts']} & "
            f"{r['oracle_gain']:+.3f} & {r['repair_auroc']:.3f} & {r['routed_gain']} \\\\"
        )

    tex_lines.append("\\bottomrule")
    tex_lines.append("\\end{tabular}")

    out_tex = Path(args.out_tex)
    out_tex.write_text("\n".join(tex_lines))
    print(f"\nWrote: {out_csv}")
    print(f"Wrote: {out_tex}")


if __name__ == "__main__":
    main()

