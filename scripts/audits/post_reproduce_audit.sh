#!/usr/bin/env bash
set -euo pipefail

echo "=== A. Check key output files ==="
for f in \
  outputs/tables_semantic_strict/semantic_no_answer_summary.csv \
  outputs/tables_semantic_strict/strict_structural_auc_diff_table.csv \
  outputs/utility_scores_strict/utility_budget_routing_bootstrap.csv \
  outputs/tables_semantic_strict/utility_budget_routing_rf_table.csv \
  outputs/tables_semantic_strict/utility_budget_routing_logistic_table.csv \
  outputs/tables_semantic_strict/mmlu_domain_breakdown_rf_table.csv
do
  test -f "$f" || { echo "MISSING: $f"; exit 1; }
  echo "OK: $f"
done

echo
echo "=== B. SimpleQA RF utility-routing CI check ==="
python - <<'PY'
import pandas as pd
from pathlib import Path

path = Path("outputs/tables_semantic_strict/utility_budget_routing_rf_table.csv")
df = pd.read_csv(path)
simple = df[df["dataset"].astype(str).str.lower().eq("simpleqa")]

cols = [
    "dataset",
    "model",
    "budget",
    "uncertainty_acc",
    "utility_acc",
    "utility_minus_uncertainty",
    "diff_ci_low",
    "diff_ci_high",
]
print(simple[cols].to_string(index=False))
print()
ok = bool((simple["diff_ci_low"] > 0).all())
print("All SimpleQA RF CIs positive:", ok)
if not ok:
    raise SystemExit("SimpleQA RF utility CIs are not all positive")
PY

echo
echo "=== C. Repair/hurt OOF merge audit ==="
python - <<'PY'
import pandas as pd
from pathlib import Path

datasets = ["fever", "simpleqa", "truthfulqa", "mmlu"]
models = ["logistic", "rf"]
root = Path("outputs/utility_oof_strict")
util_root = Path("outputs/utility_scores_strict")

overall_ok = True

for ds in datasets:
    for model in models:
        repair_path = root / f"{ds}_repair_{model}_rich_semantic_no_answer_oof.csv"
        hurt_path = root / f"{ds}_hurt_{model}_rich_semantic_no_answer_oof.csv"
        util_path = util_root / f"{ds}_{model}_rich_semantic_no_answer_utility_scores.csv"

        print(f"\n{ds} {model}")

        for p in [repair_path, hurt_path, util_path]:
            if not p.exists():
                print("  MISSING:", p)
                overall_ok = False

        if not (repair_path.exists() and hurt_path.exists() and util_path.exists()):
            continue

        repair = pd.read_csv(repair_path)
        hurt = pd.read_csv(hurt_path)
        util = pd.read_csv(util_path)

        for df in [repair, hurt, util]:
            df["row_id"] = df["row_id"].astype(str)

        ok = True
        ok &= repair["row_id"].is_unique
        ok &= hurt["row_id"].is_unique
        ok &= util["row_id"].is_unique
        ok &= set(repair["row_id"]) == set(hurt["row_id"]) == set(util["row_id"])

        merged = repair[["row_id", "y_true", "y_score"]].merge(
            hurt[["row_id", "y_true", "y_score"]],
            on="row_id",
            suffixes=("_repair", "_hurt"),
            validate="one_to_one",
        ).merge(
            util,
            on="row_id",
            validate="one_to_one",
        )

        # Accept either exact column names if present.
        if "repair_score" in merged.columns:
            ok &= (merged["y_score_repair"].round(12) == merged["repair_score"].round(12)).all()
        if "hurt_score" in merged.columns:
            ok &= (merged["y_score_hurt"].round(12) == merged["hurt_score"].round(12)).all()

        print("  rows:", len(merged), "OK:", ok)
        overall_ok &= ok

print("\nOVERALL OK:", overall_ok)
if not overall_ok:
    raise SystemExit("Repair/hurt merge audit failed")
PY

echo
echo "=== D. Strict feature leakage audit ==="
python - <<'PY'
import ast
import json
import re
import pandas as pd
from pathlib import Path

metric_files = [
    Path("outputs/utility_oof_strict/all_metrics.csv"),
    Path("outputs/rich_oof_semantic_strict/all_metrics.csv"),
]

forbidden_patterns = [
    r"answer_gold",
    r"\bgold\b",
    r"baseline_prediction",
    r"strong_prediction",
    r"fallback",
    r"oracle",
    r"baseline_correct",
    r"strong_correct",
    r"\brepair\b",
    r"\bhurt\b",
    r"net_gain",
    r"\btarget\b",
    r"baseline_pred_",
    r"strong_pred_",
    r"gold_",
    r"candidate_word_len",
    r"candidate_pairwise",
    r"candidate_type",
    r"question_strong",
    r"baseline_strong",
]

def parse_features_cell(x):
    if not isinstance(x, str) or not x.strip():
        return []
    s = x.strip()
    for loader in (json.loads, ast.literal_eval):
        try:
            val = loader(s)
            if isinstance(val, list):
                return [str(v) for v in val]
        except Exception:
            pass
    if "|" in s:
        return [v.strip() for v in s.split("|") if v.strip()]
    if "," in s and "\n" not in s:
        return [v.strip() for v in s.split(",") if v.strip()]
    return [s]

overall_ok = True

for mf in metric_files:
    if not mf.exists():
        print("MISSING:", mf)
        overall_ok = False
        continue

    df = pd.read_csv(mf)
    df = df[df["feature_group"].astype(str).eq("rich_semantic_no_answer")]
    df = df[df["target"].astype(str).isin(["repair", "hurt", "net_gain_positive"])]

    print("\nMETRICS:", mf)

    for _, row in df.iterrows():
        ds = str(row.get("dataset", "?"))
        target = str(row.get("target", "?"))
        model = str(row.get("model", "?"))
        feats = parse_features_cell(row.get("features", ""))

        bad = []
        for f in feats:
            for pat in forbidden_patterns:
                if re.search(pat, f, flags=re.I):
                    bad.append(f)
                    break

        bad = sorted(set(bad))
        print(f"{ds:10s} {target:18s} {model:8s} n_features={len(feats):3d} forbidden={len(bad)}")

        if bad:
            print("   BAD:", bad[:50])
            overall_ok = False

print("\nFEATURE AUDIT OVERALL OK:", overall_ok)
if not overall_ok:
    raise SystemExit("Feature leakage audit failed")
PY

echo
echo "=== POST-REPRODUCE AUDIT PASSED ==="
