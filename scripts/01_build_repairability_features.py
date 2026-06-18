#!/usr/bin/env python3
"""
Build repairability feature CSVs from predictions.jsonl.

This script reads saved prediction logs and creates one row per example with:
- baseline correctness
- strong/fallback correctness
- repair / hurt / net_gain labels
- uncertainty features
- routing metadata

Example:
python experiments/analysis/build_repairability_features.py \
  --predictions_jsonl experiments/outputs/uncertainty_study_fever/fever_S2_baseline_no_uncertainty/predictions.jsonl \
  --dataset FEVER \
  --out_csv experiments/outputs/repairability_training/fever_repairability_features.csv
"""

import argparse
import csv
import json
import math
import os
import re
import string
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

FEVER_LABELS = {
    "SUPPORTS",
    "REFUTES",
    "NOT ENOUGH INFO",
}

CHOICE_LABELS = set(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"))

def get_aggregation(row):
    """
    Supports both old and new prediction schemas.
    New schema stores aggregation under:
        row["meta"]["baseline_aggregation"]
    """
    meta = row.get("meta", {}) or {}

    if isinstance(meta, str):
        try:
            import json
            meta = json.loads(meta)
        except Exception:
            meta = {}

    agg = meta.get("baseline_aggregation", {}) or {}

    # Fallback for older schemas.
    if not agg:
        agg = row.get("baseline_aggregation", {}) or row.get("aggregation", {}) or {}

    return agg


def agg_value(agg, key, default=0.0):
    val = agg.get(key, default)
    if val is None:
        return default
    try:
        return float(val)
    except Exception:
        return default

def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def safe_float(x: Any, default: float = 0.0) -> float:
    try:
        if x is None:
            return default
        if isinstance(x, str) and x.strip() == "":
            return default
        value = float(x)
        if math.isnan(value) or math.isinf(value):
            return default
        return value
    except Exception:
        return default


def safe_int(x: Any, default: int = 0) -> int:
    try:
        if x is None:
            return default
        if isinstance(x, bool):
            return int(x)
        return int(float(x))
    except Exception:
        return default


def normalize_text(s: Any) -> str:
    if s is None:
        return ""
    s = str(s).strip()
    s = s.lower()
    s = s.replace("\n", " ")
    s = re.sub(r"\s+", " ", s)
    s = s.strip()

    # Remove surrounding quotes.
    s = s.strip("\"'` ")

    # Remove trailing period for short answers.
    s = re.sub(r"\.$", "", s)

    # Remove articles for exact-match style QA.
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"\s+", " ", s).strip()

    # Remove most punctuation.
    table = str.maketrans("", "", string.punctuation.replace("-", ""))
    s = s.translate(table)
    s = re.sub(r"\s+", " ", s).strip()

    return s


def normalize_fever_label(s: Any) -> str:
    if s is None:
        return ""
    s = str(s).strip().upper()
    s = s.replace("_", " ")
    s = re.sub(r"\s+", " ", s)

    if "NOT ENOUGH" in s:
        return "NOT ENOUGH INFO"
    if "SUPPORT" in s:
        return "SUPPORTS"
    if "REFUTE" in s:
        return "REFUTES"

    return s


def normalize_choice_label(s: Any) -> str:
    if s is None:
        return ""
    s = str(s).strip().upper()

    # Accept forms like "A", "A.", "(A)", "Answer: A"
    m = re.search(r"\b([A-Z])\b", s)
    if m:
        return m.group(1)

    # Sometimes output starts with "A."
    m = re.match(r"^\s*([A-Z])[\.\)]", s)
    if m:
        return m.group(1)

    return s[:1] if s else ""


def normalize_answer(task: str, answer: Any) -> str:
    task_l = (task or "").lower()

    if "fever" in task_l:
        return normalize_fever_label(answer)

    if "truthfulqa" in task_l or "mc" in task_l:
        return normalize_choice_label(answer)

    return normalize_text(answer)


def is_correct(task: str, pred: Any, gold: Any) -> int:
    return int(normalize_answer(task, pred) == normalize_answer(task, gold))


def get_nested(d: Dict[str, Any], path: List[str], default: Any = None) -> Any:
    cur = d
    for p in path:
        if not isinstance(cur, dict) or p not in cur:
            return default
        cur = cur[p]
    return cur


def extract_baseline_prediction(row: Dict[str, Any]) -> str:
    return (
        row.get("baseline_prediction")
        or get_nested(row, ["meta", "aggregation", "baseline_prediction"])
        or row.get("prediction")
        or row.get("final_prediction")
        or ""
    )


def extract_baseline_correct(row: Dict[str, Any], task: str, gold: Any) -> int:
    if "baseline_correct" in row:
        return safe_int(row.get("baseline_correct"))

    pred = extract_baseline_prediction(row)
    return is_correct(task, pred, gold)


def extract_gold(row: Dict[str, Any]) -> Any:
    return (
        row.get("answer_gold")
        or row.get("gold")
        or row.get("label")
        or row.get("target")
        or row.get("answer")
        or ""
    )


def extract_query(row: Dict[str, Any]) -> str:
    return (
        row.get("query")
        or row.get("question")
        or row.get("claim")
        or row.get("prompt")
        or ""
    )


def majority_vote(values: List[str]) -> str:
    values = [v for v in values if v is not None and str(v).strip() != ""]
    if not values:
        return ""

    counts = Counter(values)
    # Deterministic tie-break: most common, then lexical.
    max_count = max(counts.values())
    tied = sorted([k for k, v in counts.items() if v == max_count])
    return tied[0]


def extract_strong_prediction_from_fork_runs(
    row: Dict[str, Any],
    task: str,
    strong_model_name: str,
) -> Tuple[str, int]:
    """
    Extract majority prediction from candidates generated by the strong model.
    Returns (prediction, number_of_candidates_used).
    """
    fork_runs = get_nested(row, ["meta", "fork_runs"], default=[])
    if not isinstance(fork_runs, list):
        return "", 0

    strong_texts = []

    for item in fork_runs:
        if not isinstance(item, dict):
            continue
        
        model = str(item.get("model", "")).strip().lower()
        target_model = strong_model_name.strip().lower()

        # Do exact model matching.
        # Otherwise "gpt-4o" incorrectly matches "gpt-4o-mini".
        if model != target_model:
            continue

        samples = item.get("samples", [])
        if not isinstance(samples, list):
            continue

        for sample in samples:
            if isinstance(sample, dict):
                text = sample.get("text", "")
            else:
                text = str(sample)
            if str(text).strip():
                strong_texts.append(normalize_answer(task, text))

    pred_norm = majority_vote(strong_texts)
    return pred_norm, len(strong_texts)


def extract_strong_prediction(
    row: Dict[str, Any],
    task: str,
    strong_model_name: str,
) -> Tuple[str, int]:
    """
    Try multiple sources:
    1. explicit strong_prediction if present
    2. majority vote among strong model fork_runs
    3. final_prediction if used_fallback=true
    """
    explicit = row.get("strong_prediction")
    if explicit:
        return normalize_answer(task, explicit), 1

    pred, n = extract_strong_prediction_from_fork_runs(row, task, strong_model_name)
    if pred:
        return pred, n

    if safe_int(row.get("used_fallback"), 0) == 1:
        final_pred = row.get("final_prediction") or row.get("prediction")
        if final_pred:
            return normalize_answer(task, final_pred), 1

    return "", 0


def extract_uncertainty_features(row: Dict[str, Any]) -> Dict[str, float]:
    """
    Extract uncertainty features from both:
      OLD schema:
          meta["aggregation"]
      NEW schema:
          meta["baseline_aggregation"]
    """

    meta = row.get("meta", {})
    if not isinstance(meta, dict):
        meta = {}

    agg = get_aggregation(row)

    vote_share = agg_value(agg, "vote_share")
    vote_margin = agg_value(agg, "vote_margin")
    entropy = agg_value(agg, "entropy")
    disagreement_flag = agg_value(agg, "disagreement_flag")
    n_unique_answers = agg_value(agg, "n_unique_answers")
    n_total_candidates = agg_value(agg, "n_total_candidates")

    # Derived uncertainty estimate
    p_err_raw = 1.0 - vote_share

    features = {
        "vote_share": vote_share,
        "vote_margin": vote_margin,
        "entropy": entropy,
        "disagreement_flag": disagreement_flag,
        "n_unique_answers": n_unique_answers,
        "n_total_candidates": n_total_candidates,
        "p_err_raw": p_err_raw,

        # legacy uncertainty fields
        "u_sc": safe_float(meta.get("u_sc"), 0.0),
        "u_judge": safe_float(meta.get("u_judge"), 0.0),
        "u_logprob": safe_float(meta.get("u_logprob"), 0.0),
        "u_content": safe_float(meta.get("u_content"), 0.0),
        "u_length": safe_float(meta.get("u_length"), 0.0),

        # runtime metadata
        "cost_tokens": safe_float(row.get("cost_tokens"), 0.0),
        "latency_ms": safe_float(row.get("latency_ms"), 0.0),
    }

    return features

def build_features(
    rows: List[Dict[str, Any]],
    dataset: str,
    strong_model_name: str,
) -> List[Dict[str, Any]]:
    """
    Build one feature row per raw prediction row.

    Important:
    - Prefer canonical correctness/repair/hurt labels already stored in the raw JSONL.
    - Do not recompute SimpleQA strong_correct from normalized strings when stored labels exist,
      because that created the 595-vs-636 inconsistency.
    - Still keep normalized predictions for inspection/debugging.
    """
    out_rows = []

    for row in rows:
        task = row.get("task") or row.get("dataset") or dataset
        gold = extract_gold(row)
        query = extract_query(row)

        baseline_pred_raw = extract_baseline_prediction(row)
        baseline_pred_norm = normalize_answer(task, baseline_pred_raw)
        gold_norm = normalize_answer(task, gold)

        # ------------------------------------------------------------------
        # Baseline correctness: prefer canonical stored value.
        # ------------------------------------------------------------------
        if "baseline_correct" in row:
            baseline_correct = safe_int(row.get("baseline_correct"))
        else:
            baseline_correct = is_correct(task, baseline_pred_raw, gold)

        # ------------------------------------------------------------------
        # Strong/fallback prediction text: prefer explicit stored prediction.
        # This is used for output/debugging only. Correctness is taken from
        # canonical stored labels when available.
        # ------------------------------------------------------------------
        strong_pred_raw = row.get("strong_prediction", "")
        strong_pred_norm = normalize_answer(task, strong_pred_raw) if strong_pred_raw else ""
        strong_candidate_count = safe_int(row.get("k"), 0)

        if not strong_pred_norm:
            extracted_pred_norm, extracted_count = extract_strong_prediction(
                row,
                task,
                strong_model_name,
            )
            strong_pred_norm = extracted_pred_norm
            strong_candidate_count = extracted_count

        # ------------------------------------------------------------------
        # Strong correctness: prefer canonical stored value.
        # ------------------------------------------------------------------
        if "strong_correct" in row:
            strong_correct = safe_int(row.get("strong_correct"))
        elif strong_pred_norm:
            strong_correct = int(strong_pred_norm == gold_norm)
        else:
            strong_correct = -1

        if strong_correct == -1:
            # Skip unusable rows.
            continue

        # ------------------------------------------------------------------
        # Labels: prefer canonical stored labels if available.
        # This guarantees consistency with raw candidate-pool summaries.
        # ------------------------------------------------------------------
        if "repair" in row:
            repair = safe_int(row.get("repair"))
        else:
            repair = int(baseline_correct == 0 and strong_correct == 1)

        if "hurt" in row:
            hurt = safe_int(row.get("hurt"))
        else:
            hurt = int(baseline_correct == 1 and strong_correct == 0)

        if "net_gain" in row:
            net_gain = safe_int(row.get("net_gain"))
        else:
            net_gain = int(strong_correct) - int(baseline_correct)

        net_gain_positive = int(net_gain > 0)

        features = extract_uncertainty_features(row)

        out = {
            "id": row.get("id") or row.get("ex_id") or "",
            "dataset": dataset,
            "task": task,
            "query": query,
            "answer_gold": gold,
            "answer_gold_norm": gold_norm,
            "baseline_prediction": baseline_pred_raw,
            "baseline_prediction_norm": baseline_pred_norm,
            "strong_prediction_norm": strong_pred_norm,
            "baseline_correct": baseline_correct,
            "strong_correct": strong_correct,
            "repair": repair,
            "hurt": hurt,
            "net_gain": net_gain,
            "net_gain_positive": net_gain_positive,
            "strong_candidate_count": strong_candidate_count,
            "baseline_answer_length": len(str(baseline_pred_raw).split()),
        }

        out.update(features)
        out_rows.append(out)

    return out_rows

def write_csv(rows: List[Dict[str, Any]], out_csv: str) -> None:
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)

    if not rows:
        raise RuntimeError("No rows to write. Check prediction file and strong model name.")

    fieldnames = list(rows[0].keys())

    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: List[Dict[str, Any]]) -> None:
    n = len(rows)
    baseline_acc = sum(r["baseline_correct"] for r in rows) / n
    strong_acc = sum(r["strong_correct"] for r in rows) / n
    repairs = sum(r["repair"] for r in rows)
    hurts = sum(r["hurt"] for r in rows)

    print("\n===== REPAIRABILITY FEATURE SUMMARY =====")
    print(f"N                 : {n}")
    print(f"Baseline accuracy : {baseline_acc:.4f}")
    print(f"Strong accuracy   : {strong_acc:.4f}")
    print(f"Repairs           : {repairs}")
    print(f"Hurts             : {hurts}")
    print(f"Repair rate       : {repairs / n:.4f}")
    print(f"Hurt rate         : {hurts / n:.4f}")

def print_model_counts(rows):
    from collections import Counter

    counts = Counter()

    for row in rows:
        fork_runs = get_nested(row, ["meta", "fork_runs"], default=[])
        if not isinstance(fork_runs, list):
            continue

        for item in fork_runs:
            if isinstance(item, dict):
                counts[str(item.get("model", "")).strip()] += 1

    print("\n===== MODEL COUNTS IN fork_runs =====")
    for model, count in counts.most_common():
        print(f"{model}: {count}")

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions_jsonl", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--strong_model_name", default="gpt-4o")
    args = ap.parse_args()

    rows = load_jsonl(args.predictions_jsonl)
    print_model_counts(rows)

    feature_rows = build_features(
        rows=rows,
        dataset=args.dataset,
        strong_model_name=args.strong_model_name,
    )

    write_csv(feature_rows, args.out_csv)
    summarize(feature_rows)

    print("\nWrote:", args.out_csv)


if __name__ == "__main__":
    main()
