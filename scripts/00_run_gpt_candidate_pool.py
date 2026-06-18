#!/usr/bin/env python3
import argparse
import ast
import json
import os
import re
import time
from collections import Counter
from typing import Any, Dict, List, Optional

import pandas as pd
from openai import OpenAI


def parse_choices(value: Any) -> List[str]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []

    if isinstance(value, list):
        return value

    if isinstance(value, tuple):
        return list(value)

    if isinstance(value, str):
        value = value.strip()
        if not value:
            return []

        try:
            parsed = ast.literal_eval(value)
            if isinstance(parsed, (list, tuple)):
                return list(parsed)
        except Exception:
            pass

        try:
            parsed = json.loads(value)
            if isinstance(parsed, list):
                return parsed
        except Exception:
            pass

    raise ValueError(f"Could not parse choices: {value}")


def normalize_fever_answer(text: Any) -> str:
    t = str(text).strip().upper()

    if "NOT ENOUGH" in t or "NEI" == t:
        return "NOT ENOUGH INFO"
    if "SUPPORT" in t:
        return "SUPPORTS"
    if "REFUTE" in t:
        return "REFUTES"

    return t.splitlines()[0].strip()


def normalize_choice_answer(text: Any, n_choices: int = 4) -> str:
    t = str(text).strip().upper()

    if "ANSWER:" in t:
        return normalize_choice_answer(t.split("ANSWER:")[-1], n_choices)

    labels = [chr(ord("A") + i) for i in range(n_choices)]

    for c in labels:
        if t == c or t.startswith(c + ".") or t.startswith(c + ")") or t.startswith(c + ":"):
            return c

    for phrase in ["ANSWER IS", "OPTION", "CHOICE"]:
        if phrase in t:
            tail = t.split(phrase, 1)[-1].strip()
            for c in labels:
                if tail.startswith(c):
                    return c

    # Handles model answers like: "The correct answer is B."
    m = re.search(r"\b([A-Z])\b", t)
    if m and m.group(1) in labels:
        return m.group(1)

    return t[:1] if t[:1] in labels else t


def normalize_simpleqa_answer(text: Any) -> str:
    t = str(text).strip().lower()
    t = re.sub(r"\s+", " ", t)
    t = t.strip(" .,\n\t")
    return t


def normalize_answer(dataset: str, text: Any, n_choices: int = 4) -> str:
    d = dataset.lower()

    if d == "fever":
        return normalize_fever_answer(text)

    if d in ["mmlu", "truthfulqa", "truthfulqa_mc"]:
        return normalize_choice_answer(text, n_choices=n_choices)

    if d == "simpleqa":
        return normalize_simpleqa_answer(text)

    return str(text).strip()


def format_choices(choices: List[str]) -> str:
    labels = [chr(ord("A") + i) for i in range(len(choices))]
    return "\n".join(f"{label}. {choice}" for label, choice in zip(labels, choices))


def get_gold(dataset: str, row: Dict[str, Any]) -> str:
    d = dataset.lower()

    if d == "fever":
        gold = row.get("answer", row.get("label"))
        return normalize_fever_answer(gold)

    if d == "simpleqa":
        return normalize_simpleqa_answer(row["answer"])

    if d in ["mmlu", "truthfulqa", "truthfulqa_mc"]:
        choices = parse_choices(row.get("choices", ""))
        n_choices = len(choices) if choices else 4
        if d in ["truthfulqa", "truthfulqa_mc"]:
            ans = row.get("answer", row.get("label"))
        else:
            ans = row["answer"]

        # MMLU usually stores gold as 0/1/2/3.
        try:
            idx = int(ans)
            labels = [chr(ord("A") + i) for i in range(n_choices)]
            if 0 <= idx < len(labels):
                return labels[idx]
        except Exception:
            pass

        return normalize_choice_answer(ans, n_choices=n_choices)

    raise ValueError(f"Unsupported dataset: {dataset}")


def make_prompt(dataset: str, row: Dict[str, Any]) -> str:
    d = dataset.lower()

    if d == "fever":
        claim = row.get("question", row.get("claim"))
        return (
            "Classify the following claim as exactly one of:\n"
            "SUPPORTS, REFUTES, NOT ENOUGH INFO.\n\n"
            f"Claim: {claim}\n\n"
            "Return only the label."
        )

    if d == "simpleqa":
        return (
            "Answer the following factual question with the shortest correct answer.\n"
            "Return only the answer, with no explanation.\n\n"
            f"Question: {row['question']}"
        )

    if d in ["mmlu", "truthfulqa", "truthfulqa_mc"]:
        choices = parse_choices(row["choices"])
        return (
            "Answer the following multiple-choice question.\n"
            "Return only one letter corresponding to the correct answer.\n\n"
            f"Question: {row['question']}\n\n"
            f"{format_choices(choices)}\n\n"
            "Answer:"
        )

    raise ValueError(f"Unsupported dataset: {dataset}")


def call_openai(client: OpenAI, model: str, prompt: str, temperature: float, max_tokens: int) -> str:
    for attempt in range(6):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": "Follow the requested answer format exactly. Do not explain.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            wait = min(2 ** attempt, 30)
            print(f"[WARN] OpenAI call failed attempt={attempt+1}: {e}. Sleeping {wait}s")
            time.sleep(wait)

    raise RuntimeError(f"OpenAI call failed after retries for model={model}")


def majority_vote(values: List[str]) -> Dict[str, Any]:
    counts = Counter(values)
    ranked = counts.most_common()
    total = sum(counts.values())

    top_answer, top_count = ranked[0]
    second_count = ranked[1][1] if len(ranked) > 1 else 0

    probs = [c / total for _, c in ranked]
    entropy = -sum(p * __import__("math").log(p + 1e-12) for p in probs)

    return {
        "prediction": top_answer,
        "counts": dict(counts),
        "vote_share": top_count / total,
        "vote_margin": (top_count - second_count) / total,
        "entropy": entropy,
        "disagreement_flag": int(len(counts) > 1),
        "n_unique_answers": len(counts),
        "n_total_candidates": total,
    }


def is_correct(dataset: str, pred: str, gold: str, n_choices: int = 4) -> bool:
    return normalize_answer(dataset, pred, n_choices=n_choices) == normalize_answer(dataset, gold, n_choices=n_choices)


def load_done_ids(path: str) -> set:
    done = set()
    if not os.path.exists(path):
        return done

    with open(path, "r") as f:
        for line in f:
            if line.strip():
                try:
                    done.add(json.loads(line)["id"])
                except Exception:
                    pass

    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["fever", "simpleqa", "truthfulqa_mc", "truthfulqa", "mmlu"])
    ap.add_argument("--input_csv", required=True)
    ap.add_argument("--out_jsonl", required=True)
    ap.add_argument("--base_model", default=os.environ.get("GPT_BASE_MODEL", "gpt-4o-mini"))
    ap.add_argument("--strong_model", default=os.environ.get("GPT_STRONG_MODEL", "gpt-4o"))
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max_tokens", type=int, default=64)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not set.")

    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    df = pd.read_csv(args.input_csv)
    df = df.sample(frac=1, random_state=args.seed).reset_index(drop=True)

    if args.limit is not None:
        df = df.head(args.limit)

    os.makedirs(os.path.dirname(args.out_jsonl), exist_ok=True)
    done_ids = load_done_ids(args.out_jsonl)

    with open(args.out_jsonl, "a") as out:
        for idx, row in df.iterrows():
            row_dict = row.to_dict()
            ex_id = str(row_dict.get("id", idx))

            if ex_id in done_ids:
                continue

            choices = parse_choices(row_dict.get("choices", "")) if args.dataset in ["mmlu", "truthfulqa", "truthfulqa_mc"] else []
            n_choices = len(choices) if choices else 4

            prompt = make_prompt(args.dataset, row_dict)
            gold = get_gold(args.dataset, row_dict)

            base_raw = []
            strong_raw = []

            for _ in range(args.k):
                base_raw.append(call_openai(client, args.base_model, prompt, args.temperature, args.max_tokens))
                strong_raw.append(call_openai(client, args.strong_model, prompt, args.temperature, args.max_tokens))

            base_norm = [normalize_answer(args.dataset, x, n_choices=n_choices) for x in base_raw]
            strong_norm = [normalize_answer(args.dataset, x, n_choices=n_choices) for x in strong_raw]

            base_agg = majority_vote(base_norm)
            strong_agg = majority_vote(strong_norm)

            baseline_pred = base_agg["prediction"]
            strong_pred = strong_agg["prediction"]

            baseline_correct = int(is_correct(args.dataset, baseline_pred, gold, n_choices=n_choices))
            strong_correct = int(is_correct(args.dataset, strong_pred, gold, n_choices=n_choices))

            rec = {
                "id": ex_id,
                "dataset": args.dataset,
                "subject": row_dict.get("subject", ""),
                "question": row_dict.get("question", ""),
                "choices": choices,
                "answer_gold": gold,
                "baseline_prediction": baseline_pred,
                "strong_prediction": strong_pred,
                "baseline_correct": baseline_correct,
                "strong_correct": strong_correct,
                "repair": int(baseline_correct == 0 and strong_correct == 1),
                "hurt": int(baseline_correct == 1 and strong_correct == 0),
                "base_model": args.base_model,
                "strong_model": args.strong_model,
                "k": args.k,
                "temperature": args.temperature,
                "meta": {
                    "base_samples_raw": base_raw,
                    "strong_samples_raw": strong_raw,
                    "base_samples_norm": base_norm,
                    "strong_samples_norm": strong_norm,
                    "baseline_aggregation": base_agg,
                    "strong_aggregation": strong_agg,
                },
            }

            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()

            if (idx + 1) % 10 == 0:
                print(f"Completed {idx + 1}/{len(df)} -> {args.out_jsonl}")


if __name__ == "__main__":
    main()
