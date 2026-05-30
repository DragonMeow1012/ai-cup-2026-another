import pandas as pd, numpy as np

sub = pd.read_csv("submission.csv")
tr  = pd.read_csv("dataset/train.csv")
tr2 = pd.read_csv("dataset/train2.csv")
te  = pd.read_csv("dataset/test_new.csv")

print("=== shipped submission.csv (LB=0.2342) ===")
print("shape:", sub.shape, "cols:", list(sub.columns))
print(sub.head(8))
print("\nactionId value_counts:")
print(sub.actionId.value_counts().sort_index())
print("\npointId value_counts:")
print(sub.pointId.value_counts().sort_index())
print("\nserverGetPoint stats: min=%.3f max=%.3f mean=%.3f" % (sub.serverGetPoint.min(), sub.serverGetPoint.max(), sub.serverGetPoint.mean()))
print("serverGetPoint unique count:", sub.serverGetPoint.nunique())
print("serverGetPoint hist:")
print(pd.cut(sub.serverGetPoint, bins=[-.01,.1,.3,.5,.7,.9,1.01]).value_counts().sort_index())

# What does train say the next-stroke distribution should be?
# For each test prefix, the TRUE next stroke is unknown, but we can look at train's
# distribution of "stroke at position k+1 given prefix length k"
print("\n=== train: actionId distribution at each strikeNumber ===")
for k in [1,2,3,4,5]:
    d = tr[tr.strikeNumber==k]
    print(f"strikeNumber={k}: actionId top5 = {d.actionId.value_counts().head(5).to_dict()}")

print("\n=== train: pointId distribution at each strikeNumber ===")
for k in [1,2,3,4,5]:
    d = tr[tr.strikeNumber==k]
    print(f"strikeNumber={k}: pointId top5 = {d.pointId.value_counts().head(5).to_dict()}")

# train2 leak: how many test serverGetPoint we KNOW
print("\n=== train2 serverGetPoint leak ===")
leak = tr2.groupby("rally_uid").serverGetPoint.first()
print("n leaked rallies:", len(leak), "of", te.rally_uid.nunique(), "test rallies")
print("leaked serverGetPoint base rate:", leak.mean())

# Did submission use the leak? Check leaked uids' serverGetPoint values in submission
sub_idx = sub.set_index("rally_uid")
leaked_in_sub = sub_idx.loc[leak.index, "serverGetPoint"]
agree = ((leaked_in_sub>0.5).astype(int) == leak.values).mean()
print("submission vs leak agreement (thresh 0.5):", agree)
print("submission serverGetPoint mean on leaked rallies:", leaked_in_sub.mean(), "vs true", leak.mean())

# train overall priors
print("\n=== train overall priors ===")
print("train serverGetPoint base rate:", tr.groupby('rally_uid').serverGetPoint.first().mean())
print("train2 serverGetPoint base rate:", leak.mean())
