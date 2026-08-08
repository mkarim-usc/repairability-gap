#!/usr/bin/env python3
"""
Judge/verifier confidence feature (professor comments 4e and 6-f).

For each example, asks a small judge model (default: gpt-4o-mini -- the
SAME model as the baseline, deliberately, so this stays a cheap pre-fallback
signal rather than itself becoming an expensive escalation) whether the
baseline's majority-vote answer looks correct, given only the question and
that answer -- NOT the gold label, and NOT the fallback's answer. This is
scored as a probability from the judge's stated confidence, not a hard
correct/incorrect label, so it can be used as a continuous routing feature.

SCOPE NOTE: the judge sees the question and the baseline's own answer only.
It does NOT see strong_prediction or answer_gold -- seeing either would
leak exactly the information this feature is supposed to help predict
before it exists. If you extend this script, preserve that boundary.

This produces:
  1. A new content feature (judge_confidence) usable in
     rich_semantic_no_answer-style feature sets, addressing comment 6-f.
  2. Directly enables comment 4e's "route by small verifier/judge model"
     baseline: rank by (1 - judge_confidence) and reuse
     bootstrap_routing_score_vs_uncertainty.py, exactly like 4a/4c/4d.

Cost note: one extra API call per example (3000 for FEVER/SimpleQA/MMLU,
684 for TruthfulQA -- ~6,700 calls total) using gpt-4o-mini. This is
resumable: rerunning skips ids already present in --out_jsonl.

Usage:
    python scripts/semantic_features/build_judge_confidence_features.py \
        --raw_dir data/raw_candidate_pools \
        --dataset simpleqa \
        --judge_model gpt-4o-mini \
        --out_jsonl outputs/judge_confidence/simpleqa_judge_raw.jsonl \
        --out_csv outputs/judge_confidence/simpleqa_judge_confidence.csv
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

import pandas as pd
from openai import OpenAI

DATASET_RAW_PATTERNS = {
    "fever": ["fever_gpt_candidate_pool.jsonl"],
    "simpleqa": ["simpleqa_gpt_candidate_pool.jsonl"],
    "truthfulqa": ["truthfulqa_gpt_candidate_pool.jsonl"],
    "mmlu": ["mmlu_gpt_candidate_pool_3000.jsonl", "mmlu_gpt_candidate_pool.jsonl"],
}

JUDGE_SYSTEM_PROMPT = (
    "You are a careful fact-checking assistant. You will be shown a question "
    "and a proposed answer. You do not know the true answer. Rate how "
    "confident you are that the proposed answer is CORRECT, using your own "
    "knowledge and reasoning. Respond with ONLY a number from 0 to 100 "
    "(0 = certainly wrong, 100 = certainly correct). No explanation."
)

JUDGE_USER_TEMPLATE = "Question: {question}\nProposed answer: {answer}\nConfidence (0-100):"


def find_raw_file(raw_dir: Path, dataset: str) -> Path:
    for pattern in DATASET_RAW_PATTERNS[dataset]:
        candidate = raw_dir / pattern
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"No raw file for dataset={dataset} in {raw_dir}")


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_done_ids(path: Path) -> set:
    done = set()
    if not path.exists():
        return done
    with open(path, "r") as f:
        for line in f:
            if line.strip():
                try:
                    done.add(json.loads(line)["id"])
                except Exception:
                    pass
    return done


def call_judge(client: OpenAI, model: str, question: str, answer: str) -> float:
    """Returns a confidence in [0, 1]. Same retry pattern as
    00_run_gpt_candidate_pool.py's call_openai for consistency."""
    prompt = JUDGE_USER_TEMPLATE.format(question=question, answer=answer)
    for attempt in range(6):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
                max_tokens=8,
            )
            text = resp.choices[0].message.content.strip()
            match = re.search(r"\d+(\.\d+)?", text)
            if not match:
                raise ValueError(f"Could not parse a number from judge response: {text!r}")
            value = float(match.group(0))
            return max(0.0, min(100.0, value)) / 100.0
        except Exception as e:
            wait = min(2 ** attempt, 30)
            print(f"[WARN] judge call failed attempt={attempt+1}: {e}. Sleeping {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"Judge call failed after retries for model={model}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir", required=True)
    parser.add_argument("--dataset", required=True, choices=list(DATASET_RAW_PATTERNS.keys()))
    parser.add_argument("--judge_model", default="gpt-4o-mini")
    parser.add_argument("--out_jsonl", required=True, help="Raw per-call log, resumable")
    parser.add_argument("--out_csv", required=True, help="Final id + judge_confidence CSV")
    args = parser.parse_args()

    if "OPENAI_API_KEY" not in os.environ:
        raise RuntimeError("Set OPENAI_API_KEY before running this script.")

    client = OpenAI()

    raw_dir = Path(args.raw_dir)
    out_jsonl = Path(args.out_jsonl)
    out_csv = Path(args.out_csv)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    raw_path = find_raw_file(raw_dir, args.dataset)
    rows = load_jsonl(raw_path)
    done_ids = load_done_ids(out_jsonl)

    print(f"[{args.dataset}] {len(rows)} examples, {len(done_ids)} already done")

    with open(out_jsonl, "a", encoding="utf-8") as out:
        for i, r in enumerate(rows):
            ex_id = r["id"]
            if ex_id in done_ids:
                continue

            question = r["question"]
            # IMPORTANT: baseline_prediction only -- never strong_prediction
            # or answer_gold. See module docstring SCOPE NOTE.
            answer = r["baseline_prediction"]

            confidence = call_judge(client, args.judge_model, question, answer)

            out.write(json.dumps({"id": ex_id, "judge_confidence": confidence}) + "\n")
            out.flush()

            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(rows)}")

    judge_rows = load_jsonl(out_jsonl)
    df = pd.DataFrame(judge_rows).drop_duplicates(subset="id", keep="last")
    df.to_csv(out_csv, index=False)
    print(f"Wrote: {out_csv} ({len(df)} rows)")


if __name__ == "__main__":
    main()
