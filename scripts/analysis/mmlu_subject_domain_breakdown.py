#!/usr/bin/env python3
"""
MMLU subject/domain breakdown for repairability prediction.

Inputs:
- standard OOF predictions
- rich_semantic_no_answer OOF predictions
- MMLU features CSV for subject/domain metadata if OOF lacks it

Outputs:
- outputs/mmlu_breakdown/mmlu_subject_breakdown.csv
- outputs/mmlu_breakdown/mmlu_domain_breakdown.csv
- outputs/mmlu_breakdown/mmlu_subject_breakdown.tex
- outputs/mmlu_breakdown/mmlu_domain_breakdown.tex
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


DOMAIN_MAP = {
    # MMLU commonly used grouping.
    "abstract_algebra": "STEM",
    "anatomy": "STEM",
    "astronomy": "STEM",
    "college_biology": "STEM",
    "college_chemistry": "STEM",
    "college_computer_science": "STEM",
    "college_mathematics": "STEM",
    "college_physics": "STEM",
    "computer_security": "STEM",
    "conceptual_physics": "STEM",
    "electrical_engineering": "STEM",
    "elementary_mathematics": "STEM",
    "high_school_biology": "STEM",
    "high_school_chemistry": "STEM",
    "high_school_computer_science": "STEM",
    "high_school_mathematics": "STEM",
    "high_school_physics": "STEM",
    "high_school_statistics": "STEM",
    "machine_learning": "STEM",

    "clinical_knowledge": "Other",
    "college_medicine": "Other",
    "global_facts": "Other",
    "human_aging": "Other",
    "medical_genetics": "Other",
    "miscellaneous": "Other",
    "nutrition": "Other",
    "professional_accounting": "Other",
    "professional_medicine": "Other",
    "virology": "Other",

    "econometrics": "Social Sciences",
    "high_school_geography": "Social Sciences",
    "high_school_government_and_politics": "Social Sciences",
    "high_school_macroeconomics": "Social Sciences",
    "high_school_microeconomics": "Social Sciences",
    "high_school_psychology": "Social Sciences",
    "human_sexuality": "Social Sciences",
    "professional_psychology": "Social Sciences",
    "public_relations": "Social Sciences",
    "security_studies": "Social Sciences",
    "sociology": "Social Sciences",
    "us_foreign_policy": "Social Sciences",

    "formal_logic": "Humanities",
    "high_school_european_history": "Humanities",
    "high_school_us_history": "Humanities",
    "high_school_world_history": "Humanities",
    "international_law": "Humanities",
    "jurisprudence": "Humanities",
    "logical_fallacies": "Humanities",
    "moral_disputes": "Humanities",
    "moral_scenarios": "Humanities",
    "philosophy": "Humanities",
    "prehistory": "Humanities",
    "professional_law": "Humanities",
    "world_religions": "Humanities",

    "business_ethics": "Other",
    "management": "Other",
    "marketing": "Other",
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--oof_dir", default="outputs/rich_oof_semantic")
    p.add_argument("--features_csv", default="outputs/rich_features/mmlu_rich_features.csv")
    p.add_argument("--standard_model", default="logistic")
    p.add_argument("--semantic_model", default="logistic", choices=["logistic", "rf"])
    p.add_argument("--out_dir", default="outputs/mmlu_breakdown")
    p.add_argument("--min_n", type=int, default=20)
    return p.parse_args()


def normalize_subject(x) -> str:
    if pd.isna(x):
        return "unknown"
    return str(x).strip().lower().replace(" ", "_").replace("-", "_")


def safe_auc(y, s):
    y = np.asarray(y).astype(int)
    s = np.asarray(s).astype(float)
    if len(y) == 0 or len(np.unique(y)) < 2:
        return np.nan
    return float(roc_auc_score(y, s))


def safe_ap(y, s):
    y = np.asarray(y).astype(int)
    s = np.asarray(s).astype(float)
    if len(y) == 0 or len(np.unique(y)) < 2:
        return np.nan
    return float(average_precision_score(y, s))


def find_subject_column(df: pd.DataFrame) -> Optional[str]:
    candidates = [
        "subject",
        "mmlu_subject",
        "category",
        "subcategory",
        "task_subject",
        "mmlu_category",
    ]
    for c in candidates:
        if c in df.columns:
            return c
    return None


def find_domain_column(df: pd.DataFrame) -> Optional[str]:
    candidates = [
        "domain",
        "mmlu_domain",
        "supercategory",
        "mmlu_supercategory",
    ]
    for c in candidates:
        if c in df.columns:
            return c
    return None


def attach_metadata(oof: pd.DataFrame, features_csv: Path) -> pd.DataFrame:
    out = oof.copy()

    subj_col = find_subject_column(out)
    dom_col = find_domain_column(out)

    if subj_col is not None:
        out["subject_norm"] = out[subj_col].map(normalize_subject)
    else:
        if not features_csv.exists():
            raise FileNotFoundError(
                f"OOF lacks subject column and features CSV not found: {features_csv}"
            )
        feat = pd.read_csv(features_csv)
        feat_subj_col = find_subject_column(feat)
        if feat_subj_col is None:
            raise ValueError(
                "Could not find MMLU subject column in OOF or features CSV. "
                "Please inspect columns with: python - <<'PY'\\n"
                "import pandas as pd; print(pd.read_csv('outputs/rich_features/mmlu_rich_features.csv').columns.tolist())\\nPY"
            )
        out["subject_norm"] = feat[feat_subj_col].map(normalize_subject).values

    if dom_col is not None:
        out["domain_norm"] = out[dom_col].astype(str)
    else:
        out["domain_norm"] = out["subject_norm"].map(lambda s: DOMAIN_MAP.get(s, "Unknown"))

    return out


def summarize_group(df: pd.DataFrame, group_col: str, min_n: int) -> pd.DataFrame:
    rows = []
    for name, sub in df.groupby(group_col):
        n = len(sub)
        repairs = int(sub["y_true"].sum())
        if n < min_n:
            continue

        rows.append(
            {
                group_col: name,
                "n": n,
                "repairs": repairs,
                "repair_rate": repairs / n if n else np.nan,
                "standard_auroc": safe_auc(sub["y_true"], sub["standard_score"]),
                "semantic_auroc": safe_auc(sub["y_true"], sub["semantic_score"]),
                "delta_auroc": safe_auc(sub["y_true"], sub["semantic_score"])
                - safe_auc(sub["y_true"], sub["standard_score"]),
                "standard_pr_auc": safe_ap(sub["y_true"], sub["standard_score"]),
                "semantic_pr_auc": safe_ap(sub["y_true"], sub["semantic_score"]),
            }
        )

    out = pd.DataFrame(rows)
    if len(out):
        out = out.sort_values(["delta_auroc", "n"], ascending=[False, False])
    return out


def latex_escape(s: str) -> str:
    return (
        str(s)
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
    )


def fmt(x):
    if pd.isna(x):
        return "--"
    return f"{x:.3f}"


def fmt_delta(x):
    if pd.isna(x):
        return "--"
    return f"{'+' if x >= 0 else ''}{x:.3f}"


def write_latex(df: pd.DataFrame, group_col: str, title: str, label: str, path: Path):
    lines = []
    lines.append("\\begin{table}[t]")
    lines.append("\\centering")
    lines.append("\\small")
    lines.append("\\begin{tabular}{lrrrrr}")
    lines.append("\\toprule")
    lines.append(f"{title} & $N$ & Repairs & Standard & Semantic & $\\Delta$ \\\\")
    lines.append("\\midrule")

    for _, row in df.iterrows():
        lines.append(
            f"{latex_escape(row[group_col])} & "
            f"{int(row['n'])} & "
            f"{int(row['repairs'])} & "
            f"{fmt(row['standard_auroc'])} & "
            f"{fmt(row['semantic_auroc'])} & "
            f"{fmt_delta(row['delta_auroc'])} \\\\"
        )

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append(
        "\\caption{MMLU repairability prediction breakdown by "
        f"{title.lower()}. Semantic uses clean no-answer features; standard uses "
        "uncertainty/disagreement features only. Rows with insufficient positives "
        "or negatives have undefined AUROC.}"
    )
    lines.append(f"\\label{{{label}}}")
    lines.append("\\end{table}")
    path.write_text("\n".join(lines) + "\n")


def main():
    args = parse_args()
    oof_dir = Path(args.oof_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    standard_path = oof_dir / f"mmlu_repair_{args.standard_model}_standard_oof.csv"
    semantic_path = oof_dir / f"mmlu_repair_{args.semantic_model}_rich_semantic_no_answer_oof.csv"

    if not standard_path.exists():
        raise FileNotFoundError(f"Missing standard OOF file: {standard_path}")
    if not semantic_path.exists():
        raise FileNotFoundError(f"Missing semantic OOF file: {semantic_path}")

    std = pd.read_csv(standard_path)
    sem = pd.read_csv(semantic_path)

    std = attach_metadata(std, Path(args.features_csv))
    sem = attach_metadata(sem, Path(args.features_csv))

    for path, df in [(standard_path, std), (semantic_path, sem)]:
        if "example_id" not in df.columns:
            raise ValueError(
                f"{path} is missing 'example_id'; regenerate OOF files with "
                f"the current train_rich_repairability_oof.py before computing "
                f"the MMLU domain breakdown."
            )

    merged = std[["row_id", "example_id", "y_true", "y_score", "subject_norm", "domain_norm"]].rename(
        columns={"y_score": "standard_score"}
    ).merge(
        sem[["row_id", "example_id", "y_score"]].rename(
            columns={"example_id": "example_id_sem", "y_score": "semantic_score"}
        ),
        on="row_id",
        how="inner",
    )

    if not (merged["example_id"] == merged["example_id_sem"]).all():
        mismatches = merged.loc[merged["example_id"] != merged["example_id_sem"], ["row_id", "example_id", "example_id_sem"]]
        raise ValueError(
            f"standard and semantic OOF files disagree on example id for "
            f"{len(mismatches)} row(s); they were not built from the same "
            f"underlying features_csv in the same row order:\n{mismatches.head()}"
        )
    merged = merged.drop(columns=["example_id_sem"])

    subject = summarize_group(merged, "subject_norm", args.min_n)
    domain = summarize_group(merged, "domain_norm", args.min_n)

    subject_path = out_dir / "mmlu_subject_breakdown.csv"
    domain_path = out_dir / "mmlu_domain_breakdown.csv"
    subject.to_csv(subject_path, index=False)
    domain.to_csv(domain_path, index=False)

    write_latex(
        subject,
        "subject_norm",
        "Subject",
        "tab:mmlu-subject-breakdown",
        out_dir / "mmlu_subject_breakdown.tex",
    )

    write_latex(
        domain,
        "domain_norm",
        "Domain",
        "tab:mmlu-domain-breakdown",
        out_dir / "mmlu_domain_breakdown.tex",
    )

    print("Subject breakdown:")
    print(subject.to_string(index=False))
    print()
    print("Domain breakdown:")
    print(domain.to_string(index=False))
    print()
    print(f"Wrote: {subject_path}")
    print(f"Wrote: {domain_path}")


if __name__ == "__main__":
    main()
