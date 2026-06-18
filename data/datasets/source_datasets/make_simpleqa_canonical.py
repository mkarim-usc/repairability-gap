#!/usr/bin/env python3
import argparse
import json
import re
import hashlib
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

WS_RE = re.compile(r"\s+")
RANGE_RE = re.compile(
    r"^(?P<val>.+?)\s*\(acceptable range:\s*(?P<rng>.+?)\)\s*$",
    flags=re.IGNORECASE,
)

def norm_text(s: str) -> str:
    """Aggressive normalization for deduping questions."""
    s = (s or "").strip().lower()
    s = s.replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    s = WS_RE.sub(" ", s)
    return s

def stable_id(prefix: str, question: str, salt: str = "") -> str:
    """Stable ID derived from normalized question (so reruns keep same IDs)."""
    h = hashlib.sha1((salt + "||" + norm_text(question)).encode("utf-8")).hexdigest()[:10]
    return f"{prefix}{h}"

def split_urls(urls_field: Any) -> List[str]:
    """
    Input examples show urls as a single comma-separated string.
    Support list or string; remove empties; strip spaces.
    """
    if urls_field is None:
        return []
    if isinstance(urls_field, list):
        urls = [str(u).strip() for u in urls_field]
    else:
        urls = [u.strip() for u in str(urls_field).split(",")]
    return [u for u in urls if u and u.lower() != "nan"]

def clean_answer(ans: str) -> Tuple[str, Optional[str]]:
    """
    Extracts '(acceptable range: ...)' if present.
    Returns (clean_gold, acceptable_range_text_or_None).
    """
    ans = (ans or "").strip()
    m = RANGE_RE.match(ans)
    if m:
        base = m.group("val").strip()
        rng = m.group("rng").strip()
        return base, rng
    return ans, None

def is_malformed(q: str, a: str) -> bool:
    if not q or not q.strip():
        return True
    if not a or not a.strip():
        return True
    # optional: guard against weird non-questions
    if len(q.strip()) < 5:
        return True
    return False

def choose_best_record(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    If duplicates exist, pick the one with:
      1) more urls
      2) longer answer (often more specific)
      3) lowest original_index (stability)
    """
    def score(r: Dict[str, Any]) -> Tuple[int, int, int]:
        urls = split_urls(r.get("urls"))
        ans = str(r.get("answer") or "")
        idx = int(r.get("original_index", 10**12))
        return (len(urls), len(ans), -idx)

    return sorted(records, key=score, reverse=True)[0]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_jsonl", required=True, help="Input JSONL (1000 samples)")
    ap.add_argument("--out_jsonl", required=True, help="Output canonical JSONL")
    ap.add_argument("--report_json", required=True, help="Cleaning report JSON")
    ap.add_argument("--id_prefix", default="ex", help="ID prefix, e.g., ex")
    ap.add_argument("--salt", default="", help="Optional salt for stable IDs")
    ap.add_argument("--dedup", action="store_true", help="Deduplicate by normalized question")
    args = ap.parse_args()

    raw_rows: List[Dict[str, Any]] = []
    malformed_rows = 0
    total_rows = 0

    # Read input
    with open(args.in_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            total_rows += 1
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                malformed_rows += 1
                continue

            q = str(r.get("problem", "")).strip()
            a = str(r.get("answer", "")).strip()
            if is_malformed(q, a):
                malformed_rows += 1
                continue
            raw_rows.append(r)

    # Group by normalized question for dedup + consistency check
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in raw_rows:
        qn = norm_text(str(r.get("problem", "")))
        groups[qn].append(r)

    duplicates_detected = sum(1 for _, rs in groups.items() if len(rs) > 1)

    inconsistent_groups = 0
    inconsistent_examples: List[Dict[str, Any]] = []

    canonical: List[Dict[str, Any]] = []

    for qn, rs in groups.items():
        # detect inconsistent answers across duplicates of same question
        cleaned_answers = set()
        for r in rs:
            base, _rng = clean_answer(str(r.get("answer", "")))
            cleaned_answers.add(norm_text(base))

        if len(cleaned_answers) > 1:
            inconsistent_groups += 1
            # keep best record but log the conflict
            best = choose_best_record(rs)
            inconsistent_examples.append({
                "question_norm": qn,
                "n_variants": len(rs),
                "answers_norm": sorted(cleaned_answers),
                "kept_original_index": best.get("original_index"),
            })
            kept = best
        else:
            kept = choose_best_record(rs)

        q = str(kept.get("problem", "")).strip()
        a_raw = str(kept.get("answer", "")).strip()
        gold, acceptable_range = clean_answer(a_raw)

        urls = split_urls(kept.get("urls"))
        meta = {
            "topic": kept.get("topic"),
            "answer_type": kept.get("answer_type"),
            "multi_step": kept.get("multi_step"),
            "requires_reasoning": kept.get("requires_reasoning"),
            "urls": urls,
            "original_index": kept.get("original_index"),
        }
        if acceptable_range is not None:
            meta["acceptable_range"] = acceptable_range

        ex = {
            "id": stable_id(args.id_prefix, q, salt=args.salt),
            "question": q,
            "gold": gold,
            "meta": meta,
        }
        canonical.append(ex)

    if not args.dedup:
        # If the user wants no dedup, revert to per-row canonicalization
        canonical = []
        for r in raw_rows:
            q = str(r.get("problem", "")).strip()
            a_raw = str(r.get("answer", "")).strip()
            gold, acceptable_range = clean_answer(a_raw)
            urls = split_urls(r.get("urls"))
            meta = {
                "topic": r.get("topic"),
                "answer_type": r.get("answer_type"),
                "multi_step": r.get("multi_step"),
                "requires_reasoning": r.get("requires_reasoning"),
                "urls": urls,
                "original_index": r.get("original_index"),
            }
            if acceptable_range is not None:
                meta["acceptable_range"] = acceptable_range

            canonical.append({
                "id": stable_id(args.id_prefix, q, salt=args.salt) + f"_{r.get('original_index', '')}",
                "question": q,
                "gold": gold,
                "meta": meta,
            })

    # Write canonical JSONL
    with open(args.out_jsonl, "w", encoding="utf-8") as f:
        for ex in canonical:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    # Write report
    report = {
        "input_lines_total": total_rows,
        "parsed_non_malformed": len(raw_rows),
        "dropped_malformed": malformed_rows,
        "dedup_enabled": bool(args.dedup),
        "unique_questions_after_dedup": len(canonical) if args.dedup else None,
        "duplicate_question_groups_detected": duplicates_detected,
        "inconsistent_duplicate_groups_detected": inconsistent_groups,
        "notes": [
            "Dedup is based on normalized question text.",
            "If a question appears multiple times with different answers, one record is kept (best heuristic) and the conflict is logged.",
            "Answers with '(acceptable range: ...)' are split into gold + meta.acceptable_range."
        ],
        "inconsistent_examples_sample": inconsistent_examples[:50],  # cap for size
    }

    with open(args.report_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("Wrote canonical:", args.out_jsonl)
    print("Wrote report   :", args.report_json)
    if args.dedup:
        print("Unique examples:", len(canonical))

if __name__ == "__main__":
    main()
