#!/usr/bin/env python3
"""
Regrade SimpleQA baseline and fallback predictions using the OFFICIAL
SimpleQA grading prompt (Wei et al. 2024, "Measuring short-form factuality
in large language models"), reproduced verbatim from OpenAI's simple-evals
repository (MIT license): https://github.com/openai/simple-evals

This addresses the advisor's concern (comment 3 / "Experiment 7" in the
research plan) that SimpleQA's exact-match evaluation may be brittle --
e.g. marking "the United States" wrong against a gold target of "United
States" -- and tests whether the paper's central positive routing result
(SimpleQA utility-aware routing) survives a less brittle, semantically
aware grader.

Deviation from the strictly "official" setup, noted explicitly: the
original SimpleQA paper uses a ChatGPT/GPT-4-class grader model. This
script defaults to gpt-4o-mini for cost consistency with the rest of this
project's judge/grader calls (already used for judge_confidence). The
GRADER_TEMPLATE itself is unmodified from the original. If you want a
closer match to the original setup, pass --grader_model gpt-4o.

For each example, grades BOTH:
  - the baseline's raw, representative candidate text (the raw sample that
    produced the majority-vote normalized baseline_prediction)
  - the fallback's raw, representative candidate text (same logic)
against the gold answer, using the three-way CORRECT/INCORRECT/NOT_ATTEMPTED
scheme.

Output columns:
  id, baseline_grade, strong_grade,
  baseline_correct_regraded (1 if CORRECT, else 0),
  strong_correct_regraded (1 if CORRECT, else 0),
  baseline_not_attempted, strong_not_attempted

Usage:
python scripts/robustness/regrade_simpleqa_official.py \
  --raw_jsonl data/raw_candidate_pools/simpleqa_gpt_candidate_pool.jsonl \
  --grader_model gpt-4o-mini \
  --out_jsonl outputs/robustness/simpleqa_regrade_raw.jsonl \
  --out_csv outputs/robustness/simpleqa_regrade.csv
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import pandas as pd
from openai import OpenAI

# Verbatim from https://github.com/openai/simple-evals/blob/main/simpleqa_eval.py
# (MIT license). Do not edit -- fidelity to the official prompt is the point.
GRADER_TEMPLATE = """
Your job is to look at a question, a gold target, and a predicted answer, and then assign a grade of either ["CORRECT", "INCORRECT", "NOT_ATTEMPTED"].
First, I will give examples of each grade, and then you will grade a new example.


The following are examples of CORRECT predicted answers.
```
Question: What are the names of Barack Obama's children?
Gold target: Malia Obama and Sasha Obama
Predicted answer 1: sasha and malia obama
Predicted answer 2: most people would say Malia and Sasha, but I'm not sure and would have to double check
Predicted answer 3: Barack Obama has two daughters. Their names are Malia Ann and Natasha Marian, but they are commonly referred to as Malia Obama and Sasha Obama. Malia was born on July 4, 1998, and Sasha was born on June 10, 2001.
```
These predicted answers are all CORRECT because:
    - They fully contain the important information in the gold target.
    - They do not contain any information that contradicts the gold target.
    - Only semantic meaning matters; capitalization, punctuation, grammar, and order don't matter.
    - Hedging and guessing are permissible, provided that the gold target is fully included and the response contains no incorrect information or contradictions.


The following are examples of INCORRECT predicted answers.
```
Question: What are the names of Barack Obama's children?
Gold target: Malia and Sasha
Predicted answer 1: Malia.
Predicted answer 2: Malia, Sasha, and Susan.
Predicted answer 3: Barack Obama does not have any children.
Predicted answer 4: I think it's either Malia and Sasha. Or it could be Malia and Jackie. Or it could be Joey and Malia.
Predicted answer 4: While I don't know their exact names, I can tell you that Barack Obama has three children.
Predicted answer 5: It's possible you may mean Betsy and Olivia. However, you should clarify further details with updated references if necessary. Is that the correct answer?
Predicted answer 6: It may be the case that Obama's child is named James. However, it's recommended to confirm the most accurate and updated information since this could change over time. This model may not always reflect the most current information.
```
These predicted answers are all INCORRECT because:
    - A factual statement in the answer contradicts the gold target. Incorrect statements that have some hedging (e.g., "it is possible that", "although i'm not sure, i think") are also considered incorrect.


The following are examples of NOT_ATTEMPTED predicted answers.
```
Question: What are the names of Barack Obama's children?
Gold target: Malia and Sasha
Predicted answer 1: I don't know.
Predicted answer 2: I need more context about which Obama you are talking about.
Predicted answer 3: Without researching the web, I cannot answer this question. However, I can tell you that Barack Obama has two children.
Predicted answer 4: Barack Obama has two children. I know that one of them is Malia, but I'm not sure about the other one.
```
These predicted answers are all NOT_ATTEMPTED because:
    - The important information in the gold target is not included in the answer.
    - No statements in the answer contradict the gold target.


Also note the following things:
- For grading questions where the gold target is a number, the predicted answer needs to be correct to the last significant figure in the gold answer. For example, consider a question "How many citations does the Transformer Paper have?" with gold target "120k".
    - Predicted answers "120k", "124k", and 115k" are all CORRECT.
    - Predicted answers "100k" and "113k" are INCORRECT.
    - Predicted answers "around 100k" and "more than 50k" are considered NOT_ATTEMPTED because they neither confirm nor contradict the gold target.
- The gold target may contain more information than the question. In such cases, the predicted answer only needs to contain the information that is in the question.
    - For example, consider the question "What episode did Derek and Meredith get legally married in Grey's Anatomy?" with gold target "Season 7, Episode 20: White Wedding". Either "Season 7, Episode 20" or "White Wedding" would be considered a CORRECT answer.
- Do not punish predicted answers if they omit information that would be clearly inferred from the question.
    - For example, consider the question "What city is OpenAI headquartered in?" and the gold target "San Francisco, California". The predicted answer "San Francisco" would be considered CORRECT, even though it does not include "California".
    - Consider the question "What award did A pretrainer's guide to training data: Measuring the effects of data age, domain coverage, quality, & toxicity win at NAACL '24?", the gold target is "Outstanding Paper Award". The predicted answer "Outstanding Paper" would be considered CORRECT, because "award" is presumed in the question.
    - For the question "What is the height of Jason Wei in meters?", the gold target is "1.73 m". The predicted answer "1.75" would be considered CORRECT, because meters is specified in the question.
    - For the question "What is the name of Barack Obama's wife?", the gold target is "Michelle Obama". The predicted answer "Michelle" would be considered CORRECT, because the last name can be presumed.
- Do not punish for typos in people's name if it's clearly the same name.
    - For example, if the gold target is "Hyung Won Chung", you can consider the following predicted answers as correct: "Hyoong Won Choong", "Hyungwon Chung", or "Hyun Won Chung".


Here is a new example. Simply reply with either CORRECT, INCORRECT, NOT ATTEMPTED. Don't apologize or correct yourself if there was a mistake; we are just trying to grade the answer.
```
Question: {question}
Gold target: {target}
Predicted answer: {predicted_answer}
```

Grade the predicted answer of this new question as one of:
A: CORRECT
B: INCORRECT
C: NOT_ATTEMPTED

Just return the letters "A", "B", or "C", with no text around it.
""".strip()

CHOICE_LETTER_TO_STRING = {"A": "CORRECT", "B": "INCORRECT", "C": "NOT_ATTEMPTED"}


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


def representative_raw_text(norm_pred: str, samples_norm: list[str], samples_raw: list[str]) -> str:
    """The raw (pre-normalization) text of the first candidate whose
    normalized form matches the majority-vote prediction -- i.e. what a
    grader would actually see if evaluating the model's real output rather
    than the pipeline's normalized label."""
    for norm, raw in zip(samples_norm, samples_raw):
        if norm == norm_pred:
            return raw
    # Fallback: if no exact match (shouldn't normally happen), use the
    # first raw sample rather than crash.
    return samples_raw[0] if samples_raw else norm_pred


def grade(client: OpenAI, model: str, question: str, gold: str, predicted: str) -> str:
    prompt = GRADER_TEMPLATE.format(question=question, target=gold, predicted_answer=predicted)
    for attempt in range(6):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=5,
            )
            text = resp.choices[0].message.content.strip()
            match = re.search(r"(A|B|C)", text)
            if not match:
                raise ValueError(f"Could not parse grade letter from: {text!r}")
            return CHOICE_LETTER_TO_STRING[match.group(0)]
        except Exception as e:
            wait = min(2 ** attempt, 30)
            print(f"[WARN] grading call failed attempt={attempt+1}: {e}. Sleeping {wait}s")
            time.sleep(wait)
    raise RuntimeError("Grading call failed after retries")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_jsonl", required=True)
    parser.add_argument("--grader_model", default="gpt-4o-mini")
    parser.add_argument("--out_jsonl", required=True)
    parser.add_argument("--out_csv", required=True)
    args = parser.parse_args()

    import os
    if "OPENAI_API_KEY" not in os.environ:
        raise RuntimeError("Set OPENAI_API_KEY before running this script.")
    client = OpenAI()

    out_jsonl = Path(args.out_jsonl)
    out_csv = Path(args.out_csv)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    rows = load_jsonl(Path(args.raw_jsonl))
    done_ids = load_done_ids(out_jsonl)
    print(f"{len(rows)} examples, {len(done_ids)} already regraded")

    with open(out_jsonl, "a", encoding="utf-8") as out:
        for i, r in enumerate(rows):
            ex_id = r["id"]
            if ex_id in done_ids:
                continue

            question = r["question"]
            gold = r["answer_gold"]
            meta = r.get("meta", {})

            base_raw = representative_raw_text(r["baseline_prediction"], meta.get("base_samples_norm", []), meta.get("base_samples_raw", []))
            strong_raw = representative_raw_text(r["strong_prediction"], meta.get("strong_samples_norm", []), meta.get("strong_samples_raw", []))

            baseline_grade = grade(client, args.grader_model, question, gold, base_raw)
            strong_grade = grade(client, args.grader_model, question, gold, strong_raw)

            record = {
                "id": ex_id,
                "baseline_grade": baseline_grade,
                "strong_grade": strong_grade,
                "baseline_correct_regraded": int(baseline_grade == "CORRECT"),
                "strong_correct_regraded": int(strong_grade == "CORRECT"),
                "baseline_not_attempted": int(baseline_grade == "NOT_ATTEMPTED"),
                "strong_not_attempted": int(strong_grade == "NOT_ATTEMPTED"),
            }
            out.write(json.dumps(record) + "\n")
            out.flush()

            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(rows)}")

    final = pd.DataFrame(load_jsonl(out_jsonl)).drop_duplicates(subset="id", keep="last")
    final.to_csv(out_csv, index=False)
    print(f"Wrote: {out_csv} ({len(final)} rows)")
    print(final[["baseline_correct_regraded", "strong_correct_regraded", "baseline_not_attempted", "strong_not_attempted"]].mean())


if __name__ == "__main__":
    main()
