"""探勘還有哪些『未被現有特徵捕捉』的預測訊號。
針對 next-action / next-point,測幾個候選條件變數的互資訊(條件熵下降)。
寫 /tmp/signal.txt(單行乾淨)。"""
import sys, os
sys.path.insert(0, "/mnt/wdc4tb/users/jamessu/_yokai_home/2026_AICUP")
os.chdir("/mnt/wdc4tb/users/jamessu/_yokai_home/2026_AICUP")
import numpy as np, pandas as pd

tr = pd.read_csv("dataset/train.csv").sort_values(["rally_uid", "strikeNumber"])
last = tr.groupby("rally_uid").tail(1)
isterm = pd.Series(False, index=tr.index)
isterm.loc[last.index] = (last.pointId == 0).values
real = tr[~isterm].copy()
real["na"] = real.groupby("rally_uid").actionId.shift(-1)
real["np_"] = real.groupby("rally_uid").pointId.shift(-1)
sub = real.dropna(subset=["na"]).copy()
sub["na"] = sub["na"].astype(int); sub["np_"] = sub["np_"].astype(int)


def ent(s):
    p = s.value_counts(normalize=True).values
    return -(p * np.log2(p + 1e-12)).sum()


def cond_ent(df, cond_cols, tgt):
    g = df.groupby(cond_cols)[tgt]
    w = df.groupby(cond_cols).size() / len(df)
    return (w * g.apply(ent)).sum()


out = []
for tgt in ["na", "np_"]:
    H0 = ent(sub[tgt])
    out.append(f"H({tgt})={H0:.3f}")
    for cols in [["actionId"], ["spinId", "actionId"], ["strikeId", "actionId"],
                 ["actionId", "pointId"], ["spinId", "strikeId", "actionId"],
                 ["handId", "actionId", "spinId"], ["strikeNumber", "actionId"],
                 ["gamePlayerOtherId"], ["actionId", "pointId", "spinId"]]:
        ce = cond_ent(sub, cols, tgt)
        out.append(f"  IG[{'+'.join(cols)}]={H0-ce:.3f}")
with open("/tmp/signal.txt", "w") as f:
    f.write(" | ".join(out) + "\n")
