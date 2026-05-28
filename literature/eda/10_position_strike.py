"""G. positionId / strikeId 語義 + actionId 在第一拍 vs 其他"""
import pandas as pd
import numpy as np

train = pd.read_csv("/mnt/wdc4tb/users/jamessu/_yokai_home/2026_AICUP/dataset/train.csv")
test  = pd.read_csv("/mnt/wdc4tb/users/jamessu/_yokai_home/2026_AICUP/dataset/test_new.csv")

train["max_sn"] = train.groupby("rally_uid")["strikeNumber"].transform("max")
train["is_last"] = (train.strikeNumber == train.max_sn).astype(int)
valid = train[train.is_last==0].copy()

# positionId per strikeNumber
print("=== positionId 在不同 strikeNumber 的分布 ===")
for k in [1,2,3,4,5]:
    sub = train[(train.strikeNumber==k)&(train.is_last==0)]
    print(f"  sn={k} (n={len(sub)}): {sub.positionId.value_counts().sort_index().to_dict()}")

# strikeId 沒有 3
print("\n=== strikeId 在不同 strikeNumber 的分布 (valid) ===")
print(pd.crosstab(valid.strikeNumber, valid.strikeId).head(8))
# strikeId=1 只在 sn=1, =2 只在 sn=2, =4 在 sn>=3

# === actionId 在第一拍 (發球) 的分布 vs 在第二拍 (接發) vs 第三拍以後 ===
print("\n=== actionId 分布 by strikeId ===")
for sid in [1,2,4]:
    sub = valid[valid.strikeId==sid]
    top = sub.actionId.value_counts().head(8).to_dict()
    print(f"  strikeId={sid} (n={len(sub)}): top actionId = {top}")

# 第一拍 (發球) 是 15/16/17/18 嗎? -> 對應 PDF "球種(發球)"
print("\n=== 第 1 拍 (strikeId=1) actionId 分布完整 ===")
print(valid[valid.strikeId==1].actionId.value_counts().sort_index())
print("\n=== 第 2 拍 (strikeId=2) actionId 分布完整 ===")
print(valid[valid.strikeId==2].actionId.value_counts().sort_index())
print("\n=== 第 3+ 拍 (strikeId=4) actionId 分布完整 ===")
print(valid[valid.strikeId==4].actionId.value_counts().sort_index())

# === handId 在 valid 內: 是否大致 1 對 2 平分？===
print("\n=== handId 在 valid 內分布 ===")
print(valid.handId.value_counts().to_dict())
# handId=1 右手, =2 左手 (應該是)

# === H. 整體統計表 ===
# 各特徵 train vs test 分布偏移
print("\n=== Train vs Test distribution shift ===")
def kl_div(p, q, eps=1e-9):
    p = np.asarray(p, dtype=float); q = np.asarray(q, dtype=float)
    p = p / p.sum(); q = q / q.sum()
    mask = p>0
    return float((p[mask] * np.log((p[mask]+eps)/(q[mask]+eps))).sum())

for c in ["sex","strikeId","handId","strengthId","spinId","pointId","actionId","positionId","numberGame"]:
    tr_dist = train[train.is_last==0][c].value_counts(normalize=True)
    if c not in test.columns:
        continue
    te_dist = test[c].value_counts(normalize=True)
    # 對齊
    keys = sorted(set(tr_dist.index) | set(te_dist.index))
    p = np.array([tr_dist.get(k,0) for k in keys])
    q = np.array([te_dist.get(k,0) for k in keys])
    print(f"  {c:15s}: KL(test || train)={kl_div(q,p):.4f}, train_top={tr_dist.idxmax()}({tr_dist.max():.3f}) test_top={te_dist.idxmax()}({te_dist.max():.3f})")
