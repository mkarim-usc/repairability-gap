import argparse
import pandas as pd
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument("--oof_csv", required=True)
parser.add_argument("--dataset", required=True)
parser.add_argument("--out_png", required=True)
args = parser.parse_args()

df = pd.read_csv(args.oof_csv)

score_col = None

for c in df.columns:
    if "repairability_score" in c or "oof_score" in c:
        score_col = c
        break

if score_col is None:
    raise ValueError("Cannot find repairability score column")

repair = df[df["repair"] == 1][score_col]
nonrepair = df[df["repair"] == 0][score_col]

plt.figure(figsize=(6,4))

plt.hist(
    nonrepair,
    bins=20,
    density=True,
    alpha=0.6,
    label="No Repair"
)

plt.hist(
    repair,
    bins=20,
    density=True,
    alpha=0.6,
    label="Repair"
)

plt.xlabel("Predicted Repairability")
plt.ylabel("Density")
plt.title(args.dataset)
plt.legend()

plt.tight_layout()
plt.savefig(args.out_png,dpi=300)
print("Wrote:",args.out_png)
