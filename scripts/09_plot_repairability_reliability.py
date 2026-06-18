import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument("--oof_csv",required=True)
parser.add_argument("--dataset",required=True)
parser.add_argument("--out_png",required=True)
args=parser.parse_args()

df=pd.read_csv(args.oof_csv)

score_col=None

for c in df.columns:
    if "repairability_score" in c or "oof_score" in c:
        score_col=c
        break

scores=df[score_col]
y=df["repair"]

bins=np.linspace(0,1,11)

centers=[]
observed=[]

for i in range(len(bins)-1):

    mask=(scores>=bins[i])&(scores<bins[i+1])

    if mask.sum()<5:
        continue

    centers.append(scores[mask].mean())
    observed.append(y[mask].mean())

plt.figure(figsize=(5,5))

plt.plot([0,1],[0,1],"--")
plt.plot(centers,observed,marker="o")

plt.xlabel("Predicted Repairability")
plt.ylabel("Observed Repair Rate")
plt.title(args.dataset)

plt.tight_layout()
plt.savefig(args.out_png,dpi=300)

print("Wrote:",args.out_png)

