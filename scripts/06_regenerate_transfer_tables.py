#!/usr/bin/env python3

import argparse
import hashlib
from pathlib import Path

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


FEATURES = [
    "vote_share",
    "vote_margin",
    "entropy",
    "disagreement_flag",
    "n_unique_answers",
    "n_total_candidates",
    "p_err_raw",
]


GPT_DATASETS = {
    "FEVER": "fever_features.csv",
    "SimpleQA": "simpleqa_features.csv",
    "TruthfulQA": "truthfulqa_features.csv",
    "MMLU": "mmlu_features.csv",
}


LLAMA_DATASETS = {
    "FEVER_Llama": "fever_llama_features.csv",
    "SimpleQA_Llama": "simpleqa_llama_features.csv",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_df(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    for col in FEATURES:
        if col not in df.columns:
            raise ValueError(f"{path} missing required feature column: {col}")

    if "repair" not in df.columns:
        raise ValueError(f"{path} missing target column: repair")

    return df


def fit_and_eval(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    x_train = train_df[FEATURES].astype(float)
    y_train = train_df["repair"].astype(int)

    x_test = test_df[FEATURES].astype(float)
    y_test = test_df["repair"].astype(int)

    if y_train.nunique() < 2:
        raise ValueError("Training data has only one target class.")

    if y_test.nunique() < 2:
        raise ValueError("Test data has only one target class.")

    model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value=0.0)),
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    max_iter=2000,
                    solver="lbfgs",
                    random_state=7,
                ),
            ),
        ]
    )

    model.fit(x_train, y_train)
    score = model.predict_proba(x_test)[:, 1]

    return {
        "train_n": int(len(train_df)),
        "test_n": int(len(test_df)),
        "train_positives": int(y_train.sum()),
        "test_positives": int(y_test.sum()),
        "auroc": float(roc_auc_score(y_test, score)),
        "pr_auc": float(average_precision_score(y_test, score)),
        "features": "|".join(FEATURES),
    }


def latex_table_11(df: pd.DataFrame) -> str:
    lines = []
    lines.append("\\begin{table}[H]")
    lines.append("\\centering")
    lines.append("\\small")
    lines.append("\\begin{tabular}{llrr}")
    lines.append("\\toprule")
    lines.append("Train & Test & AUROC & PR-AUC \\\\")
    lines.append("\\midrule")

    for _, r in df.iterrows():
        lines.append(
            f"{r['train']} & {r['test']} & {r['auroc']:.3f} & {r['pr_auc']:.3f} \\\\"
        )

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append(
        "\\caption{Cross-dataset transfer of repairability predictors using canonical GPT feature files. Transfer is asymmetric and generally weak, indicating that repairability is not a universal dataset-independent property.}"
    )
    lines.append("\\label{tab:cross_dataset_transfer}")
    lines.append("\\end{table}")
    return "\n".join(lines)


def latex_table_12(df: pd.DataFrame) -> str:
    display = {
        "FEVER_GPT": "GPT FEVER",
        "FEVER_Llama": "Llama FEVER",
        "SimpleQA_GPT": "GPT SimpleQA",
        "SimpleQA_Llama": "Llama SimpleQA",
    }

    lines = []
    lines.append("\\begin{table}[H]")
    lines.append("\\centering")
    lines.append("\\small")
    lines.append("\\begin{tabular}{lrr}")
    lines.append("\\toprule")
    lines.append("Transfer & AUROC & PR-AUC \\\\")
    lines.append("\\midrule")

    for _, r in df.iterrows():
        train = display.get(r["train"], r["train"])
        test = display.get(r["test"], r["test"])
        lines.append(
            f"{train} $\\rightarrow$ {test} & {r['auroc']:.3f} & {r['pr_auc']:.3f} \\\\"
        )

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append(
        "\\caption{Cross-model transfer of repairability predictors using canonical GPT features and available Llama feature files. The experiment is limited to FEVER and SimpleQA because these are the datasets with generated Llama repairability features. Transfer remains weak, suggesting that repairability patterns are model-family specific.}"
    )
    lines.append("\\label{tab:cross_model_transfer}")
    lines.append("\\end{table}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpt_features_dir", required=True)
    parser.add_argument("--llama_features_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    args = parser.parse_args()

    gpt_dir = Path(args.gpt_features_dir)
    llama_dir = Path(args.llama_features_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows = []

    gpt = {}
    for name, filename in GPT_DATASETS.items():
        path = gpt_dir / filename
        gpt[name] = load_df(path)
        manifest_rows.append(
            {
                "kind": "gpt",
                "name": name,
                "path": str(path),
                "rows": len(gpt[name]),
                "repairs": int(gpt[name]["repair"].sum()),
                "sha256": sha256_file(path),
            }
        )

    llama = {}
    for name, filename in LLAMA_DATASETS.items():
        path = llama_dir / filename
        llama[name] = load_df(path)
        manifest_rows.append(
            {
                "kind": "llama",
                "name": name,
                "path": str(path),
                "rows": len(llama[name]),
                "repairs": int(llama[name]["repair"].sum()),
                "sha256": sha256_file(path),
            }
        )

    # Table 11: cross-dataset transfer among GPT datasets.
    table11_rows = []
    for train_name, train_df in gpt.items():
        for test_name, test_df in gpt.items():
            if train_name == test_name:
                continue

            metrics = fit_and_eval(train_df, test_df)
            table11_rows.append(
                {
                    "train": train_name,
                    "test": test_name,
                    **metrics,
                }
            )

    table11 = pd.DataFrame(table11_rows).sort_values(["train", "test"])
    table11.to_csv(out_dir / "table11_cross_dataset_transfer_canonical.csv", index=False)
    (out_dir / "table11_cross_dataset_transfer_canonical.tex").write_text(
        latex_table_11(table11)
    )

    # Table 12: cross-model transfer for datasets with Llama feature files.
    table12_pairs = [
        ("FEVER_GPT", gpt["FEVER"], "FEVER_Llama", llama["FEVER_Llama"]),
        ("FEVER_Llama", llama["FEVER_Llama"], "FEVER_GPT", gpt["FEVER"]),
        ("SimpleQA_GPT", gpt["SimpleQA"], "SimpleQA_Llama", llama["SimpleQA_Llama"]),
        ("SimpleQA_Llama", llama["SimpleQA_Llama"], "SimpleQA_GPT", gpt["SimpleQA"]),
    ]

    table12_rows = []
    for train_name, train_df, test_name, test_df in table12_pairs:
        metrics = fit_and_eval(train_df, test_df)
        table12_rows.append(
            {
                "train": train_name,
                "test": test_name,
                **metrics,
            }
        )

    table12 = pd.DataFrame(table12_rows)
    table12.to_csv(out_dir / "table12_cross_model_transfer_canonical.csv", index=False)
    (out_dir / "table12_cross_model_transfer_canonical.tex").write_text(
        latex_table_12(table12)
    )

    manifest = pd.DataFrame(manifest_rows)
    manifest.to_csv(out_dir / "transfer_table_manifest.csv", index=False)

    print("\n=== Table 11: Cross-dataset transfer ===")
    print(table11[["train", "test", "train_positives", "test_positives", "auroc", "pr_auc"]].to_string(index=False))

    print("\n=== Table 12: Cross-model transfer ===")
    print(table12[["train", "test", "train_positives", "test_positives", "auroc", "pr_auc"]].to_string(index=False))

    print("\n=== Manifest ===")
    print(manifest[["kind", "name", "rows", "repairs", "sha256"]].to_string(index=False))

    print(f"\nWrote outputs to: {out_dir}")


if __name__ == "__main__":
    main()
