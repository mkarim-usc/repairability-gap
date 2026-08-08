#!/usr/bin/env python3
"""
Train out-of-fold repairability predictors.

Main purpose:
- Compare canonical standard uncertainty features against richer pre-fallback
  semantic/structural features.
- Add strict clean feature group: rich_semantic_no_answer.
- Explicitly exclude answer-format shortcuts, gold labels, fallback/strong-model
  features, and dataset identity flags.

Example:
python scripts/modeling/train_rich_repairability_oof.py \
  --features_csv outputs/rich_features/fever_rich_features.csv \
  --dataset fever \
  --target repair \
  --model logistic \
  --feature_group rich_semantic_no_answer \
  --out_dir outputs/rich_oof_semantic \
  --folds 5 \
  --seed 7
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


STANDARD_FEATURES = [
    "vote_share",
    "vote_margin",
    "entropy",
    "disagreement_flag",
    "n_unique_answers",
    "n_total_candidates",
    "p_err_raw",
]

SAFE_EXTRA_FEATURES = [
    "entropy_normalized_by_total_candidates",
    "unique_answer_fraction",
]

QUESTION_PREFIXES = [
    "question_",
    "qtype_",
]

# Candidate-answer surface features are intentionally excluded from the
# strict semantic/no-answer group because normalized answers can encode
# FEVER labels or multiple-choice options through length/type/string shape.
CANDIDATE_PREFIXES = [
    "baseline_candidate_",
    "candidate_pairwise_",
    "candidate_type_",
    "candidate_word_",
    "majority_to_minority_",
]

STRICT_SEMANTIC_ALLOWED_PREFIXES = [
    "question_",
    "qtype_",
]

DATASET_IDENTITY_FLAGS = [
    "is_multiple_choice_dataset",
    "is_open_answer_dataset",
    "is_fever_dataset",
]

# Hard blacklist for all paper-quality groups.
# This intentionally removes anything that can encode gold labels, fallback output,
# strong-model output, oracle outcome, or baseline answer text/format.
HARD_EXCLUDE_EXACT = set(
    [
        "dataset",
        "dataset_name",
        "task",
        "target",
        "repair",
        "hurt",
        "baseline_correct",
        "strong_correct",
        "fallback_correct",
        "oracle_correct",
        "label",
        "gold",
        "gold_label",
        "answer",
        "answers",
        "subject",  # metadata only; used later for MMLU breakdown, not model feature
        "mmlu_subject",
        "domain",
        "mmlu_domain",
        *DATASET_IDENTITY_FLAGS,
    ]
)

HARD_EXCLUDE_PREFIXES = [
    "gold_",
    "strong_",
    "fallback_",
    "oracle_",
    "label_",
    "dataset_",
    "baseline_pred_",
    "baseline_answer",
    "baseline_is_",
    "baseline_choice_",
]

HARD_EXCLUDE_CONTAINS = [
    "gold",
    "oracle",
    "fallback",
    "strong",
    "repair_label",
    "hurt_label",
    "baseline_answer",
    "baseline_pred",
    "baseline_choice",
    "baseline_is",
]

ANSWER_SHORTCUT_EXACT = set(
    [
        "baseline_pred_is_choice_label",
        "baseline_pred_is_fever_label",
        "question_baseline_jaccard",
        "baseline_answer_length",
    ]
)

LABEL_ARTIFACT_HINTS = [
    "supports",
    "refutes",
    "nei",
    "not_enough_info",
    "choice_a",
    "choice_b",
    "choice_c",
    "choice_d",
    "choice_e",
    "is_choice",
    "choice_label",
    "fever_label",
]

BASELINE_ANSWER_HINTS = [
    "baseline_pred_",
    "baseline_answer",
    "baseline_is_",
    "baseline_choice_",
    "question_baseline_jaccard",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features_csv", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument(
        "--target",
        default="repair",
        choices=["repair", "hurt", "net_gain_positive", "baseline_wrong", "fallback_correct"],
    )
    parser.add_argument("--model", default="logistic", choices=["logistic", "rf"])
    parser.add_argument(
        "--feature_group",
        required=True,
        choices=[
            "standard",
            "question_only",
            "candidate_only",
            "standard_plus_question",
            "standard_plus_candidate",
            "rich_semantic_no_answer",
            "rich_semantic_plus_semantic",
            "rich_semantic_plus_judge",
            "rich_semantic_plus_both",
            "baseline_answer_safe",
            "label_artifacts_only",
            # kept for backward compatibility, but not recommended for the paper
            "rich_no_api_all",
            "rich_safe",
        ],
    )
    parser.add_argument("--out_dir", default="outputs/rich_oof_semantic")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--n_boot", type=int, default=1000)
    return parser.parse_args()


def as_bool01(s: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(s):
        return s.astype(int)
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float).round().astype(int)
    lowered = s.astype(str).str.strip().str.lower()
    return lowered.isin(["1", "true", "t", "yes", "y"]).astype(int)


def find_first_existing(df: pd.DataFrame, names: Sequence[str]) -> Optional[str]:
    for name in names:
        if name in df.columns:
            return name
    return None


def infer_target(df: pd.DataFrame, target: str) -> pd.Series:
    """
    Prefer an explicit target column.
    Otherwise reconstruct repair/hurt from baseline vs fallback/strong correctness.
    """
    explicit_candidates = [
        target,
        f"is_{target}",
        f"{target}_label",
        f"y_{target}",
        f"label_{target}",
    ]
    col = find_first_existing(df, explicit_candidates)
    if col is not None:
        return as_bool01(df[col])

    baseline_col = find_first_existing(
        df,
        [
            "baseline_correct",
            "base_correct",
            "initial_correct",
            "majority_correct",
        ],
    )
    strong_col = find_first_existing(
        df,
        [
            "strong_correct",
            "fallback_correct",
            "repair_model_correct",
            "final_correct",
        ],
    )

    if baseline_col is None or strong_col is None:
        raise ValueError(
            f"Could not infer target={target}. Need explicit column such as "
            f"'{target}' or correctness columns baseline_correct and strong/fallback_correct."
        )

    b = as_bool01(df[baseline_col])
    s = as_bool01(df[strong_col])

    if target == "repair":
        return ((b == 0) & (s == 1)).astype(int)
    if target == "hurt":
        return ((b == 1) & (s == 0)).astype(int)
    if target == "net_gain_positive":
        return ((b == 0) & (s == 1)).astype(int)
    if target == "baseline_wrong":
        # P(baseline wrong | x): component 1 of the three-predictor
        # decomposition (professor comment 5). Positive class is much less
        # imbalanced than repair/hurt, since it does not require the joint
        # baseline-wrong-AND-fallback-correct (or -incorrect) event.
        return (b == 0).astype(int)
    if target == "fallback_correct":
        # P(fallback correct | x): component 2 of the three-predictor
        # decomposition. Unlike "repair", this is NOT conditioned on the
        # baseline being wrong -- it is the fallback model's own predicted
        # accuracy given pre-fallback context.
        return (s == 1).astype(int)

    raise ValueError(f"Unsupported target: {target}")


def is_numeric_usable(df: pd.DataFrame, col: str) -> bool:
    if col not in df.columns:
        return False
    if pd.api.types.is_bool_dtype(df[col]) or pd.api.types.is_numeric_dtype(df[col]):
        return True
    # allow string booleans only
    vals = set(df[col].dropna().astype(str).str.lower().unique()[:10])
    bool_vals = {"true", "false", "0", "1", "yes", "no", "t", "f", "y", "n"}
    return len(vals) > 0 and vals.issubset(bool_vals)


def hard_excluded(col: str) -> bool:
    c = col.lower()

    if c in HARD_EXCLUDE_EXACT:
        return True

    if c in ANSWER_SHORTCUT_EXACT:
        return True

    for prefix in HARD_EXCLUDE_PREFIXES:
        if c.startswith(prefix):
            return True

    for token in HARD_EXCLUDE_CONTAINS:
        if token in c:
            return True

    return False


def existing_numeric(df: pd.DataFrame, cols: Iterable[str]) -> List[str]:
    out = []
    for col in cols:
        if col in df.columns and is_numeric_usable(df, col):
            out.append(col)
    return sorted(set(out))


def cols_by_prefix(df: pd.DataFrame, prefixes: Sequence[str]) -> List[str]:
    out = []
    for col in df.columns:
        c = col.lower()
        if any(c.startswith(p) for p in prefixes):
            if is_numeric_usable(df, col):
                out.append(col)
    return sorted(set(out))


def remove_hard_excluded(cols: Iterable[str]) -> List[str]:
    return sorted([c for c in set(cols) if not hard_excluded(c)])


def select_features(df: pd.DataFrame, feature_group: str) -> List[str]:
    standard = remove_hard_excluded(existing_numeric(df, STANDARD_FEATURES))
    question = remove_hard_excluded(cols_by_prefix(df, QUESTION_PREFIXES))
    candidate = remove_hard_excluded(cols_by_prefix(df, CANDIDATE_PREFIXES))
    safe_extra = remove_hard_excluded(existing_numeric(df, SAFE_EXTRA_FEATURES))

    if feature_group == "standard":
        return standard

    if feature_group == "question_only":
        return question

    if feature_group == "candidate_only":
        return candidate

    if feature_group == "standard_plus_question":
        return remove_hard_excluded(standard + question + safe_extra)

    if feature_group == "standard_plus_candidate":
        return remove_hard_excluded(standard + candidate + safe_extra)

    if feature_group == "rich_semantic_no_answer":
        # Strict paper-quality group:
        # - keep uncertainty/disagreement
        # - keep question/qtype features
        # - exclude all candidate-answer surface features because in FEVER/MMLU
        #   they can encode normalized label/choice structure.
        # - exclude question_strong_jaccard through HARD_EXCLUDE_CONTAINS.
        return remove_hard_excluded(standard + question + safe_extra)

    if feature_group in ("rich_semantic_plus_semantic", "rich_semantic_plus_judge", "rich_semantic_plus_both"):
        # Feature-ablation groups (paper Table 10 extension): does adding
        # semantic-diversity and/or judge-confidence as FEATURES improve
        # AUROC over the strict structural set, as distinct from using them
        # as standalone routing scores (Phase 3's 4d/4e)? Requires input
        # produced by analysis/build_extended_features.py.
        base = remove_hard_excluded(standard + question + safe_extra)

        sem_cols = [
            "sem_pairwise_sim_mean", "sem_pairwise_sim_min", "sem_diversity",
            "sem_top2_similarity", "sem_top2_entailment", "sem_top2_contradiction",
            "sem_top2_mutually_excl",
        ]
        sem_cols = remove_hard_excluded(existing_numeric(df, sem_cols))

        judge_cols = remove_hard_excluded(existing_numeric(df, ["judge_confidence"]))

        if feature_group == "rich_semantic_plus_semantic":
            extra = sem_cols
        elif feature_group == "rich_semantic_plus_judge":
            extra = judge_cols
        else:
            extra = sem_cols + judge_cols

        if not extra:
            raise ValueError(
                f"feature_group={feature_group} found none of its expected extra "
                f"columns in the input features_csv. Use "
                f"analysis/build_extended_features.py to build the merged "
                f"features file first, and pass that as --features_csv."
            )
        return sorted(set(base + extra))

    if feature_group == "baseline_answer_safe":
        # Diagnostic only. This intentionally measures whether baseline answer text-shape
        # alone can predict repairability. Do not use as a paper-quality semantic group.
        cols = []
        for col in df.columns:
            c = col.lower()
            if any(h in c for h in BASELINE_ANSWER_HINTS):
                if is_numeric_usable(df, col):
                    cols.append(col)

        # Remove direct gold/fallback/strong/oracle leakage, but keep baseline answer shape.
        cols = [
            c
            for c in cols
            if not any(x in c.lower() for x in ["gold", "fallback", "strong", "oracle"])
        ]
        return sorted(set(cols))

    if feature_group == "label_artifacts_only":
        cols = []
        for col in df.columns:
            c = col.lower()
            if any(h in c for h in LABEL_ARTIFACT_HINTS):
                if is_numeric_usable(df, col):
                    cols.append(col)
        cols = [
            c
            for c in cols
            if not any(x in c.lower() for x in ["gold", "fallback", "strong", "oracle", "repair", "hurt"])
        ]
        return sorted(set(cols))

    if feature_group == "rich_safe":
        # Backward-compatible approximate safe group. Kept only so older commands still run.
        cols = []
        for col in df.columns:
            if is_numeric_usable(df, col) and not hard_excluded(col):
                cols.append(col)
        return sorted(set(cols))

    if feature_group == "rich_no_api_all":
        # Unsafe legacy group: numeric columns excluding only obvious target/outcome fields.
        unsafe_exclude = [
            "repair",
            "hurt",
            "correct",
            "gold",
            "oracle",
            "fallback_correct",
            "strong_correct",
            "baseline_correct",
        ]
        cols = []
        for col in df.columns:
            c = col.lower()
            if is_numeric_usable(df, col) and not any(tok in c for tok in unsafe_exclude):
                cols.append(col)
        return sorted(set(cols))

    raise ValueError(f"Unknown feature_group: {feature_group}")


def coerce_feature_frame(df: pd.DataFrame, feature_cols: List[str]) -> pd.DataFrame:
    x = pd.DataFrame(index=df.index)
    for col in feature_cols:
        s = df[col]
        if pd.api.types.is_bool_dtype(s):
            x[col] = s.astype(int)
        elif pd.api.types.is_numeric_dtype(s):
            x[col] = pd.to_numeric(s, errors="coerce")
        else:
            lowered = s.astype(str).str.strip().str.lower()
            mapped = lowered.map(
                {
                    "true": 1,
                    "t": 1,
                    "yes": 1,
                    "y": 1,
                    "1": 1,
                    "false": 0,
                    "f": 0,
                    "no": 0,
                    "n": 0,
                    "0": 0,
                }
            )
            x[col] = pd.to_numeric(mapped, errors="coerce")
    return x


def make_model(model_name: str, seed: int, n_features: int) -> BaseEstimator:
    if n_features == 0:
        return DummyClassifier(strategy="prior")

    if model_name == "logistic":
        return Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=5000,
                        solver="liblinear",
                        class_weight="balanced",
                        random_state=seed,
                    ),
                ),
            ]
        )

    if model_name == "rf":
        return Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=500,
                        min_samples_leaf=5,
                        max_features="sqrt",
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=seed,
                    ),
                ),
            ]
        )

    raise ValueError(f"Unknown model: {model_name}")


def safe_roc_auc(y: np.ndarray, score: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, score))


def safe_pr_auc(y: np.ndarray, score: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(average_precision_score(y, score))


def bootstrap_ci(
    y: np.ndarray,
    score: np.ndarray,
    metric_fn,
    n_boot: int,
    seed: int,
) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    vals = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y[idx])) < 2:
            continue
        vals.append(metric_fn(y[idx], score[idx]))
    if not vals:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def fit_oof(
    x: pd.DataFrame,
    y: pd.Series,
    model_name: str,
    folds: int,
    seed: int,
) -> Tuple[np.ndarray, List[int]]:
    y_arr = y.to_numpy().astype(int)
    scores = np.zeros(len(y_arr), dtype=float)
    fold_ids = np.zeros(len(y_arr), dtype=int)

    if len(np.unique(y_arr)) < 2:
        scores[:] = float(np.mean(y_arr))
        return scores, fold_ids.tolist()

    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)

    for fold, (tr_idx, te_idx) in enumerate(cv.split(x, y_arr), start=1):
        model = make_model(model_name, seed + fold, x.shape[1])
        model.fit(x.iloc[tr_idx], y_arr[tr_idx])
        if hasattr(model, "predict_proba"):
            scores[te_idx] = model.predict_proba(x.iloc[te_idx])[:, 1]
        else:
            scores[te_idx] = model.decision_function(x.iloc[te_idx])
        fold_ids[te_idx] = fold

    return scores, fold_ids.tolist()


def fit_full_and_importance(
    x: pd.DataFrame,
    y: pd.Series,
    feature_cols: List[str],
    model_name: str,
    seed: int,
) -> pd.DataFrame:
    if len(feature_cols) == 0:
        return pd.DataFrame(columns=["feature", "importance", "importance_abs", "rank"])

    model = make_model(model_name, seed, len(feature_cols))
    model.fit(x, y.to_numpy().astype(int))

    if model_name == "logistic":
        clf = model.named_steps["clf"]
        vals = clf.coef_[0]
        imp = pd.DataFrame(
            {
                "feature": feature_cols,
                "importance": vals,
                "importance_abs": np.abs(vals),
            }
        )
    elif model_name == "rf":
        clf = model.named_steps["clf"]
        vals = clf.feature_importances_
        imp = pd.DataFrame(
            {
                "feature": feature_cols,
                "importance": vals,
                "importance_abs": vals,
            }
        )
    else:
        imp = pd.DataFrame(columns=["feature", "importance", "importance_abs"])

    imp = imp.sort_values("importance_abs", ascending=False).reset_index(drop=True)
    imp["rank"] = np.arange(1, len(imp) + 1)
    return imp


def write_feature_audit(
    out_dir: Path,
    dataset: str,
    target: str,
    model: str,
    feature_group: str,
    selected: List[str],
    df: pd.DataFrame,
) -> None:
    audit = {
        "dataset": dataset,
        "target": target,
        "model": model,
        "feature_group": feature_group,
        "n_selected": len(selected),
        "selected_features": selected,
        "available_standard": [c for c in STANDARD_FEATURES if c in df.columns],
        "available_safe_extra": [c for c in SAFE_EXTRA_FEATURES if c in df.columns],
        "available_question_count": len(cols_by_prefix(df, QUESTION_PREFIXES)),
        "available_candidate_count": len(cols_by_prefix(df, CANDIDATE_PREFIXES)),
        "hard_excluded_selected": [c for c in selected if hard_excluded(c)],
    }
    path = out_dir / f"{dataset}_{target}_{model}_{feature_group}_feature_audit.json"
    path.write_text(json.dumps(audit, indent=2, sort_keys=True))


def append_all_metrics(out_dir: Path, row: Dict[str, object]) -> None:
    all_path = out_dir / "all_metrics.csv"
    row_df = pd.DataFrame([row])
    if all_path.exists():
        old = pd.read_csv(all_path)
        keep = ~(
            (old["dataset"] == row["dataset"])
            & (old["target"] == row["target"])
            & (old["model"] == row["model"])
            & (old["feature_group"] == row["feature_group"])
            & (old["seed"] == row["seed"])
            & (old["folds"] == row["folds"])
        )
        new = pd.concat([old.loc[keep], row_df], ignore_index=True)
    else:
        new = row_df
    new.to_csv(all_path, index=False)


def main() -> None:
    args = parse_args()

    features_csv = Path(args.features_csv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(features_csv)
    y = infer_target(df, args.target)

    feature_cols = select_features(df, args.feature_group)
    x = coerce_feature_frame(df, feature_cols)

    scores, fold_ids = fit_oof(x, y, args.model, args.folds, args.seed)

    y_arr = y.to_numpy().astype(int)
    auroc = safe_roc_auc(y_arr, scores)
    pr_auc = safe_pr_auc(y_arr, scores)
    brier = float(brier_score_loss(y_arr, scores)) if len(np.unique(y_arr)) == 2 else float("nan")
    auroc_lo, auroc_hi = bootstrap_ci(y_arr, scores, safe_roc_auc, args.n_boot, args.seed)
    pr_lo, pr_hi = bootstrap_ci(y_arr, scores, safe_pr_auc, args.n_boot, args.seed + 1000)

    n = int(len(y_arr))
    positives = int(y_arr.sum())
    positive_rate = float(y_arr.mean())

    metrics = {
        "dataset": args.dataset,
        "target": args.target,
        "model": args.model,
        "feature_group": args.feature_group,
        "n": n,
        "positives": positives,
        "positive_rate": positive_rate,
        "auroc": auroc,
        "auroc_ci_low": auroc_lo,
        "auroc_ci_high": auroc_hi,
        "pr_auc": pr_auc,
        "pr_auc_ci_low": pr_lo,
        "pr_auc_ci_high": pr_hi,
        "brier": brier,
        "n_features": len(feature_cols),
        "features": "|".join(feature_cols),
        "seed": args.seed,
        "folds": args.folds,
        "features_csv": str(features_csv),
    }

    metrics_path = out_dir / f"{args.dataset}_{args.target}_{args.model}_{args.feature_group}_metrics.csv"
    pd.DataFrame([metrics]).to_csv(metrics_path, index=False)
    append_all_metrics(out_dir, metrics)

    oof = pd.DataFrame(
        {
            "row_id": np.arange(n),
            "dataset": args.dataset,
            "target": args.target,
            "model": args.model,
            "feature_group": args.feature_group,
            "fold": fold_ids,
            "y_true": y_arr,
            "y_score": scores,
        }
    )

    # Propagate the original example id so downstream scripts can verify
    # row alignment explicitly instead of trusting row order across files
    # that may be regenerated independently (e.g. utility-score composition,
    # MMLU subject/domain breakdown).
    if "id" not in df.columns:
        raise ValueError(
            f"Input features_csv is missing an 'id' column; cannot guarantee "
            f"row alignment for downstream joins (dataset={args.dataset}, "
            f"target={args.target}, feature_group={args.feature_group})."
        )
    oof["example_id"] = df["id"].values

    # Preserve subject/domain metadata for MMLU breakdown if present.
    for meta_col in ["subject", "mmlu_subject", "domain", "mmlu_domain", "category", "subcategory"]:
        if meta_col in df.columns:
            oof[meta_col] = df[meta_col].values

    oof_path = out_dir / f"{args.dataset}_{args.target}_{args.model}_{args.feature_group}_oof.csv"
    oof.to_csv(oof_path, index=False)

    imp = fit_full_and_importance(x, y, feature_cols, args.model, args.seed)
    imp_path = out_dir / f"{args.dataset}_{args.target}_{args.model}_{args.feature_group}_feature_importance.csv"
    imp.to_csv(imp_path, index=False)

    write_feature_audit(
        out_dir=out_dir,
        dataset=args.dataset,
        target=args.target,
        model=args.model,
        feature_group=args.feature_group,
        selected=feature_cols,
        df=df,
    )

    print(pd.DataFrame([metrics]).to_string(index=False))
    print(f"Wrote metrics: {metrics_path}")
    print(f"Wrote OOF: {oof_path}")
    print(f"Wrote feature importance: {imp_path}")


if __name__ == "__main__":
    main()
