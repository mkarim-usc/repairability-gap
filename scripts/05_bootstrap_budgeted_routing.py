#!/usr/bin/env python3

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_BUDGETS = {
    "fever": [0.10, 0.30, 0.50],
    "simpleqa": [0.10, 0.20, 0.30],
    "truthfulqa": [0.10, 0.30, 0.50],
    "mmlu": [0.10, 0.30, 0.50],
}


DISPLAY = {
    "fever": "FEVER",
    "simpleqa": "SimpleQA",
    "truthfulqa": "TruthfulQA",
    "mmlu": "MMLU",
}


def final_correct_at_budget(df, score_col, budget):
    n = len(df)
    k = int(round(n * budget))
    k = max(1, min(k, n))

    routed = np.zeros(n, dtype=bool)
    order = np.argsort(-df[score_col].to_numpy(dtype=float))
    routed[order[:k]] = True

    baseline = df["baseline_correct"].to_numpy(dtype=int)
    strong = df["strong_correct"].to_numpy(dtype=int)

    final = baseline.copy()
    final[routed] = strong[routed]
    return final


def bootstrap_ci(values, n_boot=5000, seed=7):
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    n = len(values)

    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        boots.append(values[idx].mean())

    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--oof_dir", required=True)
    parser.add_argument("--out_csv", required=True)
    parser.add_argument("--out_tex", required=True)
    parser.add_argument("--n_boot", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--uncertainty_col", default="p_err_raw")
    parser.add_argument("--repairability_col", default="repairability_score_oof")
    args = parser.parse_args()

    rows = []

    for ds, budgets in DEFAULT_BUDGETS.items():
        path = Path(args.oof_dir) / f"{ds}_all_no_answer_length_logistic_repair_oof.csv"
        if not path.exists():
            raise FileNotFoundError(path)

        df = pd.read_csv(path)

        required = [
            "baseline_correct",
            "strong_correct",
            args.uncertainty_col,
            args.repairability_col,
        ]

        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"{path} missing required columns: {missing}")

        for budget in budgets:
            uncertainty_final = final_correct_at_budget(
                df=df,
                score_col=args.uncertainty_col,
                budget=budget,
            )

            repairability_final = final_correct_at_budget(
                df=df,
                score_col=args.repairability_col,
                budget=budget,
            )

            paired_diff = repairability_final - uncertainty_final

            uncertainty_acc = float(uncertainty_final.mean())
            repairability_acc = float(repairability_final.mean())
            diff = float(paired_diff.mean())

            lo, hi = bootstrap_ci(
                paired_diff,
                n_boot=args.n_boot,
                seed=args.seed,
            )

            rows.append(
                {
                    "dataset": DISPLAY[ds],
                    "budget": budget,
                    "uncertainty_acc": uncertainty_acc,
                    "repairability_acc": repairability_acc,
                    "difference": diff,
                    "ci_low": lo,
                    "ci_high": hi,
                    "excludes_zero": bool(lo > 0 or hi < 0),
                }
            )

    out = pd.DataFrame(rows)

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv, index=False)

    print(out.to_string(index=False))

    lines = []
    lines.append("\\begin{table}[H]")
    lines.append("\\centering")
    lines.append("\\small")
    lines.append("\\begin{tabular}{lrrrrr}")
    lines.append("\\toprule")
    lines.append("Dataset & Budget & Uncertainty Acc. & Repairability Acc. & Difference & 95\\% CI \\\\")
    lines.append("\\midrule")

    for _, r in out.iterrows():
        lines.append(
            f"{r['dataset']} & {r['budget']:.2f} & "
            f"{r['uncertainty_acc']:.3f} & "
            f"{r['repairability_acc']:.3f} & "
            f"{r['difference']:+.3f} & "
            f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] \\\\"
        )

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append(
        "\\caption{Matched-budget routing comparison using out-of-fold repairability scores. Confidence intervals are paired bootstrap intervals over examples for the accuracy difference between repairability-aware and uncertainty-only routing.}"
    )
    lines.append("\\label{tab:budgeted_routing_bootstrap}")
    lines.append("\\end{table}")

    out_tex = Path(args.out_tex)
    out_tex.parent.mkdir(parents=True, exist_ok=True)
    out_tex.write_text("\n".join(lines))

    print(f"\nWrote: {out_csv}")
    print(f"Wrote: {out_tex}")


if __name__ == "__main__":
    main()
