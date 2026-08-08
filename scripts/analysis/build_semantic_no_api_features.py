#!/usr/bin/env python3
"""
Build semantic (not just lexical) content features from each example's
baseline candidate pool (professor comment 6-a, 6-b, 6-h).

CRITICAL SCOPE NOTE: every feature here is computed ONLY from
meta.base_samples_norm -- the baseline model's own k candidate generations
(normalized), saved BEFORE any fallback decision. Nothing here touches
strong_prediction, strong_samples_raw/norm, or gold. This preserves the
pre-fallback routing contract already enforced by
modeling/train_rich_repairability_oof.py's leakage blacklist.

FIX (post-hoc, see repo history): this script originally embedded
base_samples_raw (pre-normalization text) rather than base_samples_norm.
On closed-label datasets (FEVER: 3 labels, MMLU/TruthfulQA: 4), embedding
raw text reproduces the same leakage class as the already-documented
baseline_answer_length artifact: raw text preserves surface-form variation
(phrasing, capitalization, verbosity) that correlates with correctness in a
leaky way, and this measurably inflated FEVER's repair-AUROC when the
resulting features were used as classifier inputs (0.633 -> 0.877 in an
early ablation). Embedding normalized text collapses each answer to its
true (small) label set, which is redundant with the existing
vote_share/n_unique_answers features by construction and therefore cannot
introduce that leak. Confirmed via an independent reimplementation that
used normalized text from the start and did not show the inflation.

Features produced (all pre-fallback, safe for routing):
  sem_pairwise_sim_mean   : mean cosine similarity across all candidate pairs
  sem_pairwise_sim_min    : min cosine similarity across all candidate pairs
  sem_diversity           : 1 - sem_pairwise_sim_mean (higher = more semantically
                             scattered candidates; e.g. normalized "usa" vs
                             "united states" are lexically different but
                             semantically close, unlike raw vote disagreement
                             which only sees exact-string mismatch)
  sem_top2_similarity     : cosine similarity between the two most frequent
                             DISTINCT normalized answers' representative raw
                             text (NaN if only one distinct answer)
  sem_top2_entailment     : NLI entailment probability between the same pair
  sem_top2_contradiction  : NLI contradiction probability between the same pair
  sem_top2_mutually_excl  : 1 if contradiction > entailment for the top-2 pair,
                             else 0 (NaN if only one distinct answer)

Usage (after installing dependencies -- see requirements note below):
    python scripts/semantic_features/build_semantic_no_api_features.py \
        --raw_dir data/raw_candidate_pools \
        --features_dir outputs/rich_features \
        --out_dir outputs/semantic_features \
        --datasets fever simpleqa truthfulqa mmlu

Dependencies (NOT pre-installed; run once):
    pip install sentence-transformers
First run downloads two small models from Hugging Face (~90MB embedding
model, ~280MB NLI model) -- needs internet access once, then both are
cached locally. Runs on CPU; no GPU required for this data size.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

DATASET_RAW_PATTERNS = {
    "fever": ["fever_gpt_candidate_pool.jsonl"],
    "simpleqa": ["simpleqa_gpt_candidate_pool.jsonl"],
    "truthfulqa": ["truthfulqa_gpt_candidate_pool.jsonl"],
    "mmlu": ["mmlu_gpt_candidate_pool_3000.jsonl", "mmlu_gpt_candidate_pool.jsonl"],
}

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
NLI_MODEL_NAME = "cross-encoder/nli-deberta-v3-small"


def find_raw_file(raw_dir: Path, dataset: str) -> Path:
    for pattern in DATASET_RAW_PATTERNS[dataset]:
        candidate = raw_dir / pattern
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"No raw candidate-pool file found for dataset={dataset} in {raw_dir}. "
        f"Tried: {DATASET_RAW_PATTERNS[dataset]}"
    )


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def most_frequent_distinct_pair(norm_answers: list[str]):
    """
    Return the two most frequent DISTINCT normalized answers. Returns
    (None, None) if fewer than 2 distinct normalized answers exist.
    """
    counts = Counter(norm_answers)
    if len(counts) < 2:
        return None, None
    top_two = [ans for ans, _ in counts.most_common(2)]
    return top_two[0], top_two[1]


class SemanticScorer:
    """Wraps the embedding model and NLI cross-encoder. Loaded lazily so
    this module can be imported (e.g. for the pipeline-logic tests) without
    requiring the heavy dependencies to be installed."""

    def __init__(self, device: str = "cpu"):
        from sentence_transformers import SentenceTransformer, CrossEncoder

        self.embedder = SentenceTransformer(EMBEDDING_MODEL_NAME, device=device)
        self.nli = CrossEncoder(NLI_MODEL_NAME, device=device)
        # cross-encoder/nli-deberta-v3-small label order: contradiction=0, entailment=1, neutral=2
        self._nli_label_order = ["contradiction", "entailment", "neutral"]

    def embed(self, texts: list[str]) -> np.ndarray:
        return self.embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False)

    def pairwise_cosine_stats(self, texts: list[str]):
        if len(texts) < 2:
            return np.nan, np.nan
        emb = self.embed(texts)
        sims = emb @ emb.T
        n = len(texts)
        iu = np.triu_indices(n, k=1)
        pair_sims = sims[iu]
        return float(pair_sims.mean()), float(pair_sims.min())

    def pair_similarity(self, text_a: str, text_b: str) -> float:
        emb = self.embed([text_a, text_b])
        return float(emb[0] @ emb[1])

    def entailment_contradiction(self, text_a: str, text_b: str):
        scores = self.nli.predict([(text_a, text_b)], apply_softmax=True)[0]
        probs = dict(zip(self._nli_label_order, scores))
        return float(probs["entailment"]), float(probs["contradiction"])


def build_features_for_dataset(dataset: str, raw_jsonl: Path, scorer: SemanticScorer) -> pd.DataFrame:
    rows = load_jsonl(raw_jsonl)
    out_rows = []

    for r in rows:
        meta = r.get("meta", {})
        # FIX: use normalized candidate text (base_samples_norm), not raw
        # pre-normalization text (base_samples_raw). On closed-label
        # datasets (FEVER: 3 labels, MMLU/TruthfulQA: 4), embedding raw
        # text reproduces the same leakage class as the already-documented
        # baseline_answer_length artifact -- raw text carries surface-form
        # variation (phrasing, capitalization) that correlates with
        # correctness in a leaky way. Normalized text collapses to the
        # true small label set, which is maximally redundant with the
        # existing vote_share/n_unique_answers features and therefore
        # cannot introduce that leak. Confirmed by code review against an
        # independent reimplementation that used normalized text from the
        # start and did not show the leak.
        norm_candidates = meta.get("base_samples_norm", [])

        sim_mean, sim_min = scorer.pairwise_cosine_stats(norm_candidates)

        top2_sim = np.nan
        top2_ent = np.nan
        top2_contra = np.nan
        top2_mutex = np.nan

        a, b = most_frequent_distinct_pair(norm_candidates)
        if a is not None:
            top2_sim = scorer.pair_similarity(a, b)
            top2_ent, top2_contra = scorer.entailment_contradiction(a, b)
            top2_mutex = float(top2_contra > top2_ent)

        out_rows.append(
            {
                "id": r["id"],
                "sem_pairwise_sim_mean": sim_mean,
                "sem_pairwise_sim_min": sim_min,
                "sem_diversity": (1.0 - sim_mean) if not np.isnan(sim_mean) else np.nan,
                "sem_top2_similarity": top2_sim,
                "sem_top2_entailment": top2_ent,
                "sem_top2_contradiction": top2_contra,
                "sem_top2_mutually_excl": top2_mutex,
            }
        )

    return pd.DataFrame(out_rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir", required=True)
    parser.add_argument("--features_dir", required=True, help="outputs/rich_features -- used only to validate id coverage")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--datasets", nargs="+", default=["fever", "simpleqa", "truthfulqa", "mmlu"])
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    features_dir = Path(args.features_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    scorer = SemanticScorer(device=args.device)

    summary = []
    for dataset in args.datasets:
        raw_jsonl = find_raw_file(raw_dir, dataset)
        features_csv = features_dir / f"{dataset}_rich_features.csv"
        if not features_csv.exists():
            raise FileNotFoundError(features_csv)

        ref = pd.read_csv(features_csv)
        sem = build_features_for_dataset(dataset, raw_jsonl, scorer)

        # Verify full id coverage before writing anything.
        ref_ids = set(ref["id"].astype(str))
        sem_ids = set(sem["id"].astype(str))
        missing = ref_ids - sem_ids
        if missing:
            raise ValueError(f"{dataset}: {len(missing)} ids missing from semantic features, e.g. {list(missing)[:5]}")

        out_csv = out_dir / f"{dataset}_semantic_features.csv"
        sem.to_csv(out_csv, index=False)

        summary.append(
            {
                "dataset": dataset,
                "n": len(sem),
                "sem_diversity_mean": sem["sem_diversity"].mean(),
                "sem_top2_mutex_rate": sem["sem_top2_mutually_excl"].mean(),
                "out_csv": str(out_csv),
            }
        )
        print(f"[{dataset}] wrote {out_csv} ({len(sem)} rows)")

    summary_df = pd.DataFrame(summary)
    summary_path = out_dir / "semantic_feature_build_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print("\n=== SUMMARY ===")
    print(summary_df.to_string(index=False))
    print(f"Wrote: {summary_path}")


if __name__ == "__main__":
    main()
