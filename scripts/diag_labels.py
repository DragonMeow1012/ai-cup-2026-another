import pandas as pd, numpy as np

tr  = pd.read_csv("dataset/train.csv")
tr2 = pd.read_csv("dataset/train2.csv")
te  = pd.read_csv("dataset/test_new.csv")

print("=== label spaces in train.csv ===")
for c in ["actionId","pointId","serverGetPoint","strikeId","handId","strengthId","spinId","positionId"]:
    vals = sorted(tr[c].unique())
    print(f"{c}: n={len(vals)} range=[{min(vals)},{max(vals)}] vals={vals[:25]}")

print("\n=== actionId distribution (train, ALL strokes) top15 ===")
print((tr.actionId.value_counts(normalize=True).head(15)*100).round(2))
print("\n=== pointId distribution (train, ALL strokes) top15 ===")
print((tr.pointId.value_counts(normalize=True).head(15)*100).round(2))

# The PREDICTION target is the NEXT stroke given a prefix.
# Mimic: for each train rally, the 'next stroke after prefix' label = actionId at stroke k+1.
# Distribution of actionId/pointId at stroke index 2,3,4 (what test mostly predicts)
print("\n=== actionId distribution at specific strikeNumber (the thing we predict) ===")
for k in [2,3,4,5]:
    sub = tr[tr.strikeNumber==k]
    top = sub.actionId.value_counts(normalize=True).head(5)
    print(f"strike {k}: n={len(sub)} top actions {dict((int(i),round(v*100,1)) for i,v in top.items())}")

print("\n=== serverGetPoint base rate ===")
print("train  serverGetPoint mean:", round(tr.groupby('rally_uid').serverGetPoint.first().mean(),4))
print("train2 serverGetPoint mean:", round(tr2.groupby('rally_uid').serverGetPoint.first().mean(),4))

print("\n=== train2 LEAK quantification (serverGetPoint for test rallies) ===")
sub_ids = set(pd.read_csv('dataset/sample_submission_filled.csv').rally_uid)
tr2_sgp = tr2.groupby('rally_uid').serverGetPoint.first()
print(f"test rallies total: {len(sub_ids)}")
print(f"test rallies with serverGetPoint known via train2: {len(set(tr2_sgp.index) & sub_ids)}")
print(f"=> fraction of AUC rows directly leaked: {len(set(tr2_sgp.index)&sub_ids)/len(sub_ids):.3f}")

print("\n=== does train2 also reveal actionId/pointId of the NEXT (to-predict) stroke? ===")
# test gives strikes 1..n. The submission asks for stroke n+1's action/point.
# train2 gives the SAME strikes 1..n (same prefix) -> so train2 does NOT contain stroke n+1.
te_last = te.groupby('rally_uid').strikeNumber.max()
tr2_last = tr2.groupby('rally_uid').strikeNumber.max()
common = sorted(set(te_last.index)&set(tr2_last.index))
same_prefix = sum(te_last[u]==tr2_last[u] for u in common)
print(f"common uids {len(common)}, same last-strike (train2 no extra stroke): {same_prefix}/{len(common)}")

print("\n=== current submission.csv (the one that scored LB 0.2343) ===")
cur = pd.read_csv('submission.csv')
print("cols:", list(cur.columns), "rows:", len(cur))
print(cur.head())
print("actionId vc:", dict(cur.actionId.value_counts().head(6)))
print("pointId vc:", dict(cur.pointId.value_counts().head(6)))
print("serverGetPoint stats: min/mean/max", round(cur.serverGetPoint.min(),3), round(cur.serverGetPoint.mean(),3), round(cur.serverGetPoint.max(),3))
