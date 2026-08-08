#!/usr/bin/env python3

import argparse
import json
import math
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


DATASET_FILES = {
    "fever": {
        "features": "fever_features.csv",
        "raw_patterns": [
            "fever_gpt_candidate_pool.jsonl",
            "fever_gpt_candidate_pool_3000.jsonl",
            "fever*.jsonl",
        ],
    },
    "simpleqa": {
        "features": "simpleqa_features.csv",
        "raw_patterns": [
            "simpleqa_gpt_candidate_pool.jsonl",
            "simpleqa_gpt_candidate_pool_3000.jsonl",
            "simpleqa*.jsonl",
        ],
    },
    "truthfulqa": {
        "features": "truthfulqa_features.csv",
        "raw_patterns": [
            "truthfulqa_gpt_candidate_pool.jsonl",
            "truthfulqa_gpt_candidate_pool_3000.jsonl",
            "truthfulqa*.jsonl",
        ],
    },
    "mmlu": {
        "features": "mmlu_features.csv",
        "raw_patterns": [
            "mmlu_gpt_candidate_pool_3000.jsonl",
            "mmlu_gpt_candidate_pool.jsonl",
            "mmlu*.jsonl",
        ],
    },
}


STOPWORDS = {
    "a", "an", "the", "of", "in", "on", "for", "to", "from", "by", "with", "and",
    "or", "but", "is", "are", "was", "were", "be", "been", "being", "as", "at",
    "that", "this", "these", "those", "it", "its", "into", "about", "than",
    "then", "there", "their", "his", "her", "they", "them", "we", "you", "your",
}


QUESTION_TYPE_PATTERNS = {
    "qtype_who": r"^\s*who\b",
    "qtype_what": r"^\s*what\b",
    "qtype_when": r"^\s*when\b",
    "qtype_where": r"^\s*where\b",
    "qtype_why": r"^\s*why\b",
    "qtype_how": r"^\s*how\b",
    "qtype_which": r"^\s*which\b",
    "qtype_is_are": r"^\s*(is|are|was|were|do|does|did|can|could|should|would|will)\b",
}


DATE_PATTERNS = [
    r"\b\d{4}\b",
    r"\b\d{1,2}/\d{1,2}/\d{2,4}\b",
    r"\b\d{1,2}-\d{1,2}-\d{2,4}\b",
    r"\b(january|february|march|april|may|june|july|august|september|october|november|december)\b",
    r"\b(jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\b",
]


NUMBER_PATTERN = r"[-+]?\d+(\.\d+)?"
ENTITY_LIKE_PATTERN = r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b"


def safe_str(x: Any) -> str:
    if x is None:
        return ""
    if isinstance(x, float) and np.isnan(x):
        return ""
    return str(x)


def tokenize(text: Any) -> List[str]:
    text = safe_str(text).lower()
    return re.findall(r"[a-z0-9]+", text)


def content_tokens(text: Any) -> List[str]:
    return [t for t in tokenize(text) if t not in STOPWORDS]


def lexical_jaccard(a: Any, b: Any) -> float:
    sa = set(content_tokens(a))
    sb = set(content_tokens(b))
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / max(1, len(sa | sb))


def entropy_from_counts(values: List[str]) -> float:
    values = [safe_str(v) for v in values if safe_str(v) != ""]
    if not values:
        return 0.0
    counts = Counter(values)
    n = sum(counts.values())
    probs = [c / n for c in counts.values()]
    return float(-sum(p * math.log(p + 1e-12) for p in probs))


def normalized_entropy(values: List[str]) -> float:
    values = [safe_str(v) for v in values if safe_str(v) != ""]
    if not values:
        return 0.0
    k = len(set(values))
    if k <= 1:
        return 0.0
    return entropy_from_counts(values) / math.log(k)


def pairwise_jaccard_stats(values: List[str]) -> Dict[str, float]:
    values = [safe_str(v) for v in values if safe_str(v) != ""]
    if len(values) < 2:
        return {
            "candidate_pairwise_jaccard_mean": 1.0,
            "candidate_pairwise_jaccard_min": 1.0,
            "candidate_pairwise_jaccard_max": 1.0,
            "candidate_pairwise_jaccard_std": 0.0,
            "candidate_pairwise_distance_mean": 0.0,
            "candidate_pairwise_distance_max": 0.0,
        }

    sims = []
    for i in range(len(values)):
        for j in range(i + 1, len(values)):
            sims.append(lexical_jaccard(values[i], values[j]))

    sims_arr = np.array(sims, dtype=float)
    dists = 1.0 - sims_arr

    return {
        "candidate_pairwise_jaccard_mean": float(np.mean(sims_arr)),
        "candidate_pairwise_jaccard_min": float(np.min(sims_arr)),
        "candidate_pairwise_jaccard_max": float(np.max(sims_arr)),
        "candidate_pairwise_jaccard_std": float(np.std(sims_arr)),
        "candidate_pairwise_distance_mean": float(np.mean(dists)),
        "candidate_pairwise_distance_max": float(np.max(dists)),
    }


def text_length_features(prefix: str, text: Any) -> Dict[str, float]:
    s = safe_str(text)
    toks = tokenize(s)
    chars = len(s)
    words = len(toks)
    content = len(content_tokens(s))

    return {
        f"{prefix}_char_len": float(chars),
        f"{prefix}_word_len": float(words),
        f"{prefix}_content_word_len": float(content),
        f"{prefix}_avg_token_len": float(np.mean([len(t) for t in toks])) if toks else 0.0,
        f"{prefix}_has_number": float(bool(re.search(NUMBER_PATTERN, s))),
        f"{prefix}_has_date": float(any(re.search(p, s, re.IGNORECASE) for p in DATE_PATTERNS)),
        f"{prefix}_has_entity_like": float(bool(re.search(ENTITY_LIKE_PATTERN, s))),
    }


def answer_type_features(prefix: str, text: Any) -> Dict[str, float]:
    s = safe_str(text).strip()
    lower = s.lower()

    is_empty = len(s) == 0
    is_number = bool(re.fullmatch(r"\s*" + NUMBER_PATTERN + r"\s*", s))
    has_number = bool(re.search(NUMBER_PATTERN, s))
    has_date = any(re.search(p, lower, re.IGNORECASE) for p in DATE_PATTERNS)
    is_short = len(tokenize(s)) <= 3
    is_yes_no = lower in {"yes", "no", "true", "false"}
    is_choice = bool(re.fullmatch(r"\s*[A-D]\s*", s.upper()))
    is_fever_label = s.upper() in {"SUPPORTS", "REFUTES", "NOT ENOUGH INFO"}

    return {
        f"{prefix}_is_empty": float(is_empty),
        f"{prefix}_is_number": float(is_number),
        f"{prefix}_has_number": float(has_number),
        f"{prefix}_has_date": float(has_date),
        f"{prefix}_is_short_answer": float(is_short),
        f"{prefix}_is_yes_no": float(is_yes_no),
        f"{prefix}_is_choice_label": float(is_choice),
        f"{prefix}_is_fever_label": float(is_fever_label),
    }


def question_type_features(question: Any) -> Dict[str, float]:
    q = safe_str(question).strip().lower()
    out = {}

    for name, pat in QUESTION_TYPE_PATTERNS.items():
        out[name] = float(bool(re.search(pat, q, flags=re.IGNORECASE)))

    out["qtype_contains_compare"] = float(
        any(w in q for w in ["compare", "difference", "larger", "smaller", "more than", "less than"])
    )
    out["qtype_contains_negation"] = float(
        any(w in q.split() for w in ["not", "never", "except", "false"])
    )
    out["qtype_contains_reasoning_word"] = float(
        any(w in q for w in ["because", "therefore", "infer", "imply", "cause", "effect", "reason"])
    )
    out["qtype_contains_temporal_word"] = float(
        any(w in q for w in ["when", "year", "date", "before", "after", "during"])
    )
    out["qtype_contains_quantity_word"] = float(
        any(w in q for w in ["how many", "how much", "number", "amount", "percent"])
    )

    return out


def candidate_type_diversity(values: List[str]) -> Dict[str, float]:
    values = [safe_str(v) for v in values if safe_str(v) != ""]
    if not values:
        return {
            "candidate_type_unique_count": 0.0,
            "candidate_type_entropy": 0.0,
            "candidate_type_numeric_frac": 0.0,
            "candidate_type_date_frac": 0.0,
            "candidate_type_choice_frac": 0.0,
            "candidate_type_short_frac": 0.0,
        }

    types = []
    numeric = 0
    date = 0
    choice = 0
    short = 0

    for v in values:
        f = answer_type_features("tmp", v)
        if f["tmp_is_number"]:
            types.append("number")
            numeric += 1
        elif f["tmp_has_date"]:
            types.append("date")
            date += 1
        elif f["tmp_is_choice_label"]:
            types.append("choice")
            choice += 1
        elif f["tmp_is_fever_label"]:
            types.append("fever_label")
        elif f["tmp_is_short_answer"]:
            types.append("short")
            short += 1
        else:
            types.append("other")

    n = len(values)
    return {
        "candidate_type_unique_count": float(len(set(types))),
        "candidate_type_entropy": entropy_from_counts(types),
        "candidate_type_numeric_frac": numeric / n,
        "candidate_type_date_frac": date / n,
        "candidate_type_choice_frac": choice / n,
        "candidate_type_short_frac": short / n,
    }


def parse_jsonish(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (dict, list)):
        return value
    s = safe_str(value).strip()
    if not s:
        return None

    try:
        return json.loads(s)
    except Exception:
        pass

    try:
        import ast
        return ast.literal_eval(s)
    except Exception:
        return None


def get_nested(d: Dict[str, Any], keys: List[str], default: Any = None) -> Any:
    cur = d
    for k in keys:
        if not isinstance(cur, dict):
            return default
        cur = cur.get(k)
    return cur if cur is not None else default


def extract_candidate_samples(row: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    meta = row.get("meta", {})
    if isinstance(meta, str):
        meta = parse_jsonish(meta) or {}

    baseline_candidates = []

    for path in [
        ["base_samples_norm"],
        ["baseline_samples_norm"],
        ["baseline_candidates_norm"],
        ["base_candidate_norms"],
    ]:
        v = get_nested(meta, path)
        if isinstance(v, list):
            baseline_candidates = [safe_str(x) for x in v]
            break

    if not baseline_candidates:
        agg = get_nested(meta, ["baseline_aggregation"], {})
        if isinstance(agg, dict):
            counts = agg.get("counts", {})
            if isinstance(counts, dict):
                for ans, c in counts.items():
                    baseline_candidates.extend([safe_str(ans)] * int(c))

    strong_candidates = []
    for path in [
        ["strong_samples_norm"],
        ["fallback_samples_norm"],
        ["strong_candidates_norm"],
    ]:
        v = get_nested(meta, path)
        if isinstance(v, list):
            strong_candidates = [safe_str(x) for x in v]
            break

    return baseline_candidates, strong_candidates


def raw_record_id(row: Dict[str, Any], fallback_index: int) -> str:
    if "id" in row:
        return safe_str(row["id"])
    return str(fallback_index)


def load_raw_records(raw_jsonl: Path) -> Dict[str, Dict[str, Any]]:
    records = {}
    with raw_jsonl.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            row = json.loads(line)
            records[raw_record_id(row, i)] = row
    return records


def find_raw_file(raw_dir: Path, dataset: str) -> Path:
    info = DATASET_FILES[dataset]
    matches = []

    for pattern in info["raw_patterns"]:
        matches.extend(raw_dir.glob(pattern))

    matches = sorted(set(matches))
    if not matches:
        raise FileNotFoundError(
            f"No raw candidate-pool JSONL found for dataset={dataset} in {raw_dir}. "
            f"Tried patterns: {info['raw_patterns']}"
        )

    # Prefer exact canonical-looking names.
    for m in matches:
        if "candidate_pool" in m.name:
            return m

    return matches[0]


def build_rich_features_for_dataset(
    dataset: str,
    features_csv: Path,
    raw_jsonl: Path,
    out_csv: Path,
) -> pd.DataFrame:
    print(f"\n=== {dataset.upper()} ===")
    print(f"features_csv: {features_csv}")
    print(f"raw_jsonl    : {raw_jsonl}")

    df = pd.read_csv(features_csv)
    raw_records = load_raw_records(raw_jsonl)

    rows = []

    missing_raw = 0

    for i, r in df.iterrows():
        row = r.to_dict()
        ex_id = safe_str(row.get("id", i))
        raw = raw_records.get(ex_id)

        if raw is None:
            missing_raw += 1
            raw = {}

        baseline_candidates, strong_candidates = extract_candidate_samples(raw)

        question = row.get("query", "")
        if not question:
            question = raw.get("question", "")

        baseline_pred = row.get("baseline_prediction_norm", row.get("baseline_prediction", raw.get("baseline_prediction", "")))
        strong_pred = row.get("strong_prediction_norm", row.get("strong_prediction", raw.get("strong_prediction", "")))
        gold = row.get("answer_gold_norm", row.get("answer_gold", raw.get("answer_gold", "")))

        rich = {}

        # Question features.
        rich.update(text_length_features("question", question))
        rich.update(question_type_features(question))

        # Baseline/strong/gold text type features.
        rich.update(text_length_features("baseline_pred", baseline_pred))
        rich.update(answer_type_features("baseline_pred", baseline_pred))
        rich.update(text_length_features("strong_pred", strong_pred))
        rich.update(answer_type_features("strong_pred", strong_pred))
        rich.update(text_length_features("gold", gold))
        rich.update(answer_type_features("gold", gold))

        # Candidate lexical/semantic-ish diversity from baseline candidates.
        rich["baseline_candidate_count_extracted"] = float(len(baseline_candidates))
        rich["baseline_candidate_unique_extracted"] = float(len(set(baseline_candidates)))
        rich["baseline_candidate_entropy_extracted"] = entropy_from_counts(baseline_candidates)
        rich["baseline_candidate_normalized_entropy_extracted"] = normalized_entropy(baseline_candidates)

        rich.update(pairwise_jaccard_stats(baseline_candidates))
        rich.update(candidate_type_diversity(baseline_candidates))

        candidate_lengths = [len(tokenize(x)) for x in baseline_candidates]
        rich["candidate_word_len_mean"] = float(np.mean(candidate_lengths)) if candidate_lengths else 0.0
        rich["candidate_word_len_std"] = float(np.std(candidate_lengths)) if candidate_lengths else 0.0
        rich["candidate_word_len_min"] = float(np.min(candidate_lengths)) if candidate_lengths else 0.0
        rich["candidate_word_len_max"] = float(np.max(candidate_lengths)) if candidate_lengths else 0.0

        # Question-answer lexical overlap.
        rich["question_baseline_jaccard"] = lexical_jaccard(question, baseline_pred)
        rich["question_strong_jaccard"] = lexical_jaccard(question, strong_pred)
        rich["baseline_strong_jaccard"] = lexical_jaccard(baseline_pred, strong_pred)

        # Multiple-choice specific features.
        is_mc_dataset = dataset in {"mmlu", "truthfulqa"}
        rich["is_multiple_choice_dataset"] = float(is_mc_dataset)
        rich["is_open_answer_dataset"] = float(dataset == "simpleqa")
        rich["is_fever_dataset"] = float(dataset == "fever")

        vote_entropy = float(row.get("entropy", 0.0))
        n_total = float(row.get("n_total_candidates", len(baseline_candidates) or 0))
        n_unique = float(row.get("n_unique_answers", len(set(baseline_candidates)) if baseline_candidates else 0))
        rich["entropy_normalized_by_total_candidates"] = vote_entropy / math.log(max(n_total, 2.0))
        rich["unique_answer_fraction"] = n_unique / max(n_total, 1.0)

        # FEVER label indicator features.
        bp_upper = safe_str(baseline_pred).upper()
        rich["baseline_is_supports"] = float(bp_upper == "SUPPORTS")
        rich["baseline_is_refutes"] = float(bp_upper == "REFUTES")
        rich["baseline_is_nei"] = float(bp_upper == "NOT ENOUGH INFO")

        # MMLU/TruthfulQA choice indicator features.
        bp_choice = safe_str(baseline_pred).strip().upper()
        for c in ["A", "B", "C", "D"]:
            rich[f"baseline_choice_{c}"] = float(bp_choice == c)

        # Candidate majority lexical distance to minority answers.
        if baseline_candidates:
            counts = Counter(baseline_candidates)
            majority = counts.most_common(1)[0][0]
            minority = [x for x in baseline_candidates if x != majority]
            if minority:
                sims = [lexical_jaccard(majority, x) for x in minority]
                rich["majority_to_minority_jaccard_mean"] = float(np.mean(sims))
                rich["majority_to_minority_distance_mean"] = float(np.mean([1.0 - s for s in sims]))
            else:
                rich["majority_to_minority_jaccard_mean"] = 1.0
                rich["majority_to_minority_distance_mean"] = 0.0
        else:
            rich["majority_to_minority_jaccard_mean"] = 1.0
            rich["majority_to_minority_distance_mean"] = 0.0

        rows.append(rich)

    rich_df = pd.DataFrame(rows)

    out = pd.concat([df.reset_index(drop=True), rich_df.reset_index(drop=True)], axis=1)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv, index=False)

    print(f"rows               : {len(out)}")
    print(f"raw records        : {len(raw_records)}")
    print(f"missing raw records: {missing_raw}")
    print(f"new rich features  : {len(rich_df.columns)}")
    print(f"Wrote: {out_csv}")

    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features_dir", required=True)
    parser.add_argument("--raw_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["fever", "simpleqa", "truthfulqa", "mmlu"],
        choices=["fever", "simpleqa", "truthfulqa", "mmlu"],
    )

    args = parser.parse_args()

    features_dir = Path(args.features_dir)
    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)

    summary = []

    for dataset in args.datasets:
        features_csv = features_dir / DATASET_FILES[dataset]["features"]
        raw_jsonl = find_raw_file(raw_dir, dataset)
        out_csv = out_dir / f"{dataset}_rich_features.csv"

        if not features_csv.exists():
            raise FileNotFoundError(features_csv)

        out = build_rich_features_for_dataset(
            dataset=dataset,
            features_csv=features_csv,
            raw_jsonl=raw_jsonl,
            out_csv=out_csv,
        )

        summary.append(
            {
                "dataset": dataset,
                "rows": len(out),
                "out_csv": str(out_csv),
                "n_columns": len(out.columns),
            }
        )

    summary_df = pd.DataFrame(summary)
    summary_path = out_dir / "rich_feature_build_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    print("\n=== SUMMARY ===")
    print(summary_df.to_string(index=False))
    print(f"Wrote: {summary_path}")


if __name__ == "__main__":
    main()
