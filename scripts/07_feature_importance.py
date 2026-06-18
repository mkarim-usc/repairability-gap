#!/usr/bin/env python3

import argparse
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


FEATURE_GROUPS = {
    "all_no_answer_length": [
        "vote_share",
        "vote_margin",
        "entropy",
        "disagreement_flag",
        "n_unique_answers",
        "n_total_candidates",
        "p_err_raw",
        "u_sc",
        "u_judge",
        "u_logprob",
        "u_content",
        "u_length",
        "cost_tokens",
        "latency_ms",
    ],
    "uncertainty_plus_diversity": [
        "vote_share",
        "vote_margin",
        "entropy",
        "p_err_raw",
        "disagreement_flag",
        "n_unique_answers",
        "n_total_candidates",
    ],
}


DISPLAY_NAMES = {
    "vote_share": "vote share",
    "vote_margin": "vote margin",
    "entropy": "entropy",
    "disagreement_flag": "disagreement flag",
    "n_unique_answers": "number of unique answers",
    "n_total_candidates": "number of candidates",
    "p_err_raw": "raw error proxy",
    "u_sc": "self-consistency uncertainty",
    "u_judge": "judge uncertainty",
    "u_logprob": "log-probability uncertainty",
    "u_content": "content uncertainty",
    "u_length": "length uncertainty",
    "cost_tokens": "cost tokens",
    "latency_ms": "latency",
}


def ensure_columns(df, feature_cols):
    df = df.copy()
    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0.0
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features_csv", required=True)
    parser.add_argument("--dataset", default="MMLU")
    parser.add_argument("--target", default="repair")
    parser.add_argument("--feature_group", default="all_no_answer_length")
    parser.add_argument("--top_k", type=int, default=7)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out_csv", required=True)
    parser.add_argument("--out_tex", required=True)

    args = parser.parse_args()

    if args.feature_group not in FEATURE_GROUPS:
        raise ValueError(f"Unknown feature group: {args.feature_group}")

    feature_cols = FEATURE_GROUPS[args.feature_group]

    df = pd.read_csv(args.features_csv)
    df = ensure_columns(df, feature_cols)

    X = df[feature_cols].astype(float)
    y = df[args.target].astype(int)

    model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value=0.0)),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=500,
                    random_state=args.seed,
                    min_samples_leaf=5,
                    class_weight="balanced_subsample",
                    n_jobs=-1,
                ),
            ),
        ]
    )

    model.fit(X, y)

    rf = model.named_steps["clf"]

    out = pd.DataFrame(
        {
            "feature": feature_cols,
            "display_feature": [DISPLAY_NAMES.get(c, c) for c in feature_cols],
            "importance": rf.feature_importances_,
        }
    ).sort_values("importance", ascending=False)

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv, index=False)

    top = out.head(args.top_k).copy()

    lines = []
    lines.append("\\begin{table}[H]")
    lines.append("\\centering")
    lines.append("\\small")
    lines.append("\\begin{tabular}{lr}")
    lines.append("\\toprule")
    lines.append("Feature & Importance \\\\")
    lines.append("\\midrule")

    for _, r in top.iterrows():
        lines.append(f"{r['display_feature']} & {r['importance']:.3f} \\\\")

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append(
        f"\\caption{{Top {args.dataset} repairability features from a random-forest predictor trained on canonical {args.feature_group.replace('_', ' ')} features.}}"
    )
    lines.append("\\label{tab:mmlu_feature_importance}")
    lines.append("\\end{table}")

    out_tex = Path(args.out_tex)
    out_tex.parent.mkdir(parents=True, exist_ok=True)
    out_tex.write_text("\n".join(lines))

    print(top[["display_feature", "importance"]].to_string(index=False))
    print(f"\nWrote: {out_csv}")
    print(f"Wrote: {out_tex}")


if __name__ == "__main__":
    main()
