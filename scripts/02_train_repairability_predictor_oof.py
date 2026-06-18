#!/usr/bin/env python3
import argparse
import json
import os
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


DEFAULT_FEATURES = [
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
    "baseline_answer_length",
]


FEATURE_GROUPS = {
    "uncertainty": [
        "vote_share",
        "vote_margin",
        "entropy",
        "p_err_raw",
    ],
    "diversity": [
        "disagreement_flag",
        "n_unique_answers",
        "n_total_candidates",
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
    "all_prefallback": DEFAULT_FEATURES,
    "all_no_answer_length": [
        c for c in DEFAULT_FEATURES if c != "baseline_answer_length"
    ],
}


def safe_auc(y, s):
    if len(set(y)) < 2:
        return np.nan
    return roc_auc_score(y, s)


def safe_ap(y, s):
    if len(set(y)) < 2:
        return np.nan
    return average_precision_score(y, s)


def bootstrap_ci(y, s, metric_fn, n_boot=5000, seed=7):
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    s = np.asarray(s)
    vals = []

    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(set(y[idx])) < 2:
            continue
        vals.append(metric_fn(y[idx], s[idx]))

    if not vals:
        return np.nan, np.nan

    return np.percentile(vals, 2.5), np.percentile(vals, 97.5)


def make_model(model_name, seed):
    if model_name == "logistic":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                max_iter=5000,
                class_weight="balanced",
                solver="liblinear",
                random_state=seed,
            )),
        ])

    if model_name == "rf":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(
                n_estimators=300,
                max_depth=5,
                min_samples_leaf=5,
                class_weight="balanced_subsample",
                random_state=seed,
            )),
        ])

    raise ValueError(f"Unknown model: {model_name}")


def run_oof(df, dataset, target, model_name, feature_group, folds, seed):
    requested = FEATURE_GROUPS[feature_group]
    features = [c for c in requested if c in df.columns]

    if not features:
        raise RuntimeError(f"No usable features for group {feature_group}")

    X = df[features].copy()
    y = df[target].astype(int).values

    oof = np.zeros(len(df), dtype=float)
    fold_ids = np.zeros(len(df), dtype=int)

    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)

    for fold, (tr, te) in enumerate(cv.split(X, y)):
        model = make_model(model_name, seed + fold)
        model.fit(X.iloc[tr], y[tr])
        oof[te] = model.predict_proba(X.iloc[te])[:, 1]
        fold_ids[te] = fold

    auroc = safe_auc(y, oof)
    pr_auc = safe_ap(y, oof)
    auroc_lo, auroc_hi = bootstrap_ci(y, oof, roc_auc_score, seed=seed)
    pr_lo, pr_hi = bootstrap_ci(y, oof, average_precision_score, seed=seed)

    metrics = {
        "dataset": dataset,
        "target": target,
        "model": model_name,
        "feature_group": feature_group,
        "n": len(df),
        "positives": int(y.sum()),
        "positive_rate": float(y.mean()),
        "auroc": auroc,
        "auroc_ci_low": auroc_lo,
        "auroc_ci_high": auroc_hi,
        "pr_auc": pr_auc,
        "pr_auc_ci_low": pr_lo,
        "pr_auc_ci_high": pr_hi,
        "features": "|".join(features),
    }

    out_df = df.copy()
    out_df["repairability_score_oof"] = oof
    out_df["fold"] = fold_ids
    out_df["target"] = y

    return metrics, out_df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features_csv", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--target", default="repair")
    ap.add_argument("--model", choices=["logistic", "rf"], default="logistic")
    ap.add_argument("--feature_group", choices=list(FEATURE_GROUPS), default="all_no_answer_length")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    df = pd.read_csv(args.features_csv)
    if args.target not in df.columns:
        raise ValueError(f"Missing target column: {args.target}")

    metrics, oof_df = run_oof(
        df=df,
        dataset=args.dataset,
        target=args.target,
        model_name=args.model,
        feature_group=args.feature_group,
        folds=args.folds,
        seed=args.seed,
    )

    prefix = f"{args.dataset.lower()}_{args.feature_group}_{args.model}_{args.target}"

    oof_path = os.path.join(args.out_dir, f"{prefix}_oof.csv")
    metrics_path = os.path.join(args.out_dir, f"{prefix}_metrics.csv")

    oof_df.to_csv(oof_path, index=False)
    pd.DataFrame([metrics]).to_csv(metrics_path, index=False)

    print(pd.DataFrame([metrics]).to_string(index=False))
    print("Wrote:", oof_path)
    print("Wrote:", metrics_path)


if __name__ == "__main__":
    main()
