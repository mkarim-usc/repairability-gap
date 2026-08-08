#!/usr/bin/env python3
"""
Retrieval availability / evidence support feature (professor comment 6-e).

Rather than a fake heuristic, this checks REAL evidence availability: for
each question, extract candidate entity spans (proper-noun-like phrases),
then query Wikipedia's free, no-auth REST API to see whether a matching
article exists. This is a genuine pre-fallback signal -- "does retrievable
evidence exist for the entities this question is about" -- computable
before any model call.

Entity extraction here is a lightweight regex heuristic (consecutive
Title-Case word spans, excluding sentence-initial single words), NOT a real
NER model. This will both over- and under-extract compared to spaCy or
similar. If precision matters more than "free and dependency-light" for
your use case, swap extract_entity_candidates() for a spaCy NER pass
instead -- the rest of the script (API calls, caching, aggregation) is
unaffected by that choice.

NOTE: I could not test the live API calls in my own environment (no
network access to Wikipedia from there) -- only the entity-extraction logic
and script structure. Please sanity-check the first ~20 rows of output by
eye before trusting it at scale.

Produces, per example:
  n_entities_extracted     : count of candidate entity spans found in the question
  n_entities_with_evidence : how many of those have a matching Wikipedia page
  retrieval_evidence_frac  : n_entities_with_evidence / n_entities_extracted (NaN if 0 extracted)
  retrieval_evidence_found : 1 if at least one entity has a matching page, else 0

Usage:
python scripts/semantic_features/build_retrieval_evidence_features.py \
  --raw_dir data/raw_candidate_pools \
  --dataset simpleqa \
  --out_jsonl outputs/retrieval_evidence/simpleqa_retrieval_raw.jsonl \
  --out_csv outputs/retrieval_evidence/simpleqa_retrieval_evidence.csv
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import pandas as pd
import requests

DATASET_RAW_PATTERNS = {
    "fever": ["fever_gpt_candidate_pool.jsonl"],
    "simpleqa": ["simpleqa_gpt_candidate_pool.jsonl"],
    "truthfulqa": ["truthfulqa_gpt_candidate_pool.jsonl"],
    "mmlu": ["mmlu_gpt_candidate_pool_3000.jsonl", "mmlu_gpt_candidate_pool.jsonl"],
}

WIKI_API_URL = "https://en.wikipedia.org/api/rest_v1/page/summary/{title}"
# Wikipedia's API etiquette asks for a descriptive User-Agent identifying
# the project and a contact point.
USER_AGENT = "repairability-gap-research/1.0 (research use; contact: set-your-email-here)"

STOPWORDS_INITIAL = {
    "The", "A", "An", "What", "Who", "Which", "When", "Where", "Why", "How",
    "In", "On", "At", "Is", "Are", "Was", "Were", "Does", "Did", "Do",
}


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


def extract_entity_candidates(question: str) -> list[str]:
    """Lightweight proper-noun-span heuristic: consecutive Title-Case words.
    Drops a leading single-word span if it's a common question-initial word
    (e.g. "What", "The") to reduce false positives from sentence casing."""
    spans = re.findall(r"\b(?:[A-Z][a-zA-Z0-9\.'-]*(?:\s+[A-Z][a-zA-Z0-9\.'-]*)*)\b", question)
    spans = [s.strip() for s in spans if s.strip()]

    entities = []
    for s in spans:
        words = s.split()
        if len(words) == 1 and words[0] in STOPWORDS_INITIAL:
            continue
        if len(s) < 3:
            continue
        entities.append(s)

    # Dedup while preserving order.
    seen = set()
    out = []
    for e in entities:
        if e not in seen:
            seen.add(e)
            out.append(e)
    return out


def check_wikipedia_page(session: requests.Session, title: str) -> bool:
    url = WIKI_API_URL.format(title=requests.utils.quote(title.replace(" ", "_")))
    for attempt in range(4):
        try:
            resp = session.get(url, headers={"User-Agent": USER_AGENT}, timeout=10)
            if resp.status_code == 200:
                data = resp.json()
                # "disambiguation" pages exist but don't count as concrete evidence.
                return data.get("type") != "disambiguation"
            if resp.status_code == 404:
                return False
            wait = min(2 ** attempt, 10)
            time.sleep(wait)
        except requests.RequestException:
            wait = min(2 ** attempt, 10)
            time.sleep(wait)
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir", required=True)
    parser.add_argument("--dataset", required=True, choices=list(DATASET_RAW_PATTERNS.keys()))
    parser.add_argument("--out_jsonl", required=True)
    parser.add_argument("--out_csv", required=True)
    parser.add_argument("--sleep_between_calls", type=float, default=0.1, help="Politeness delay between Wikipedia API calls")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    out_jsonl = Path(args.out_jsonl)
    out_csv = Path(args.out_csv)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    raw_path = find_raw_file(raw_dir, args.dataset)
    rows = load_jsonl(raw_path)
    done_ids = load_done_ids(out_jsonl)

    print(f"[{args.dataset}] {len(rows)} examples, {len(done_ids)} already done")

    session = requests.Session()
    entity_cache: dict[str, bool] = {}

    with open(out_jsonl, "a", encoding="utf-8") as out:
        for i, r in enumerate(rows):
            ex_id = r["id"]
            if ex_id in done_ids:
                continue

            entities = extract_entity_candidates(r["question"])
            found = 0
            for e in entities:
                if e not in entity_cache:
                    entity_cache[e] = check_wikipedia_page(session, e)
                    time.sleep(args.sleep_between_calls)
                if entity_cache[e]:
                    found += 1

            record = {
                "id": ex_id,
                "n_entities_extracted": len(entities),
                "n_entities_with_evidence": found,
                "retrieval_evidence_frac": (found / len(entities)) if entities else None,
                "retrieval_evidence_found": int(found > 0),
            }
            out.write(json.dumps(record) + "\n")
            out.flush()

            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(rows)} (unique entities cached so far: {len(entity_cache)})")

    final_rows = load_jsonl(out_jsonl)
    df = pd.DataFrame(final_rows).drop_duplicates(subset="id", keep="last")
    df.to_csv(out_csv, index=False)
    print(f"Wrote: {out_csv} ({len(df)} rows)")
    print(df[["n_entities_extracted", "n_entities_with_evidence", "retrieval_evidence_found"]].describe().to_string())


if __name__ == "__main__":
    main()
