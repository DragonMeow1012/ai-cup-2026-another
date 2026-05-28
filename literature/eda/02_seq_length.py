"""A. 序列長度偏移 + train 末位/前位 entropy + 截斷模擬"""
import pandas as pd
import numpy as np
from collections import Counter
import json
import os

OUT = "/mnt/wdc4tb/users/jamessu/_yokai_home/2026_AICUP/literature/eda"
train = pd.read_csv("/mnt/wdc4tb/users/jamessu/_yokai_home/2026_AICUP/dataset/train.csv")
test  = pd.read_csv("/mnt/wdc4tb/users/jamessu/_yokai_home/2026_AICUP/dataset/test_new.csv")

# train 有些 row handId=0/strengthId=0/spinId=0/actionId=0/pointId=0  -> 那是「回合結束」padding 行
# 判斷: 看 PDF, 「回合結束」那行 strikeId=0? 但 train strikeId 沒有 0...
# 觀察: handId == 0 的 row 數
print("Train rows with handId==0:", (train.handId==0).sum())
print("Train rows with strengthId==0:", (train.strengthId==0).sum())
print("Train rows with spinId==0:", (train.spinId==0).sum())
print("Train rows with actionId==0:", (train.actionId==0).sum())
print("Train rows with pointId==0:", (train.pointId==0).sum())
print("Train rows with handId==0 & actionId==0:", ((train.handId==0)&(train.actionId==0)).sum())

# 那些是 rally 的「最後一個 strikeNumber」嗎？
last_in_rally = train.groupby("rally_uid")["strikeNumber"].idxmax()
last_rows = train.loc[last_in_rally]
print("\nTrain 最後一拍 (by max strikeNumber) handId==0 比例:",
      (last_rows.handId==0).mean())
print("Train 最後一拍 actionId==0 比例:", (last_rows.actionId==0).mean())
print("Train 最後一拍 pointId==0 比例:", (last_rows.pointId==0).mean())
print("Train 最後一拍 spinId==0 比例:", (last_rows.spinId==0).mean())
print("Train 最後一拍 strengthId==0 比例:", (last_rows.strengthId==0).mean())

# === A1: rally 長度分布 ===
train_len = train.groupby("rally_uid").size()
test_len  = test.groupby("rally_uid").size()

# 注意: train 的 rally 末位是「回合結束」標記行，所以實際拍數 = size - 1 ?
# 我們先驗證: train rally 末拍是不是普遍 = 「回合結束標記」
# 若全部 last_rows handId==0，則 train 實際拍數 = size - 1
print("\n--- Rally length distribution ---")
print("Train rally length (raw row count):")
print(train_len.describe(percentiles=[0.05,0.1,0.25,0.5,0.75,0.9,0.95,0.99]))
print("Test  rally length (raw row count):")
print(test_len.describe(percentiles=[0.05,0.1,0.25,0.5,0.75,0.9,0.95,0.99]))

# 若 train 最後一拍是 padding/結束 mark，扣 1
train_strikes = train_len - 1  # 假設每 rally 最後一行是結束標記
print("\nTrain effective strikes (size-1):")
print(train_strikes.describe(percentiles=[0.05,0.1,0.25,0.5,0.75,0.9,0.95,0.99]))

# Bin histogram for both
def histo(s, bins):
    cnt, edges = np.histogram(s, bins=bins)
    return list(zip(edges[:-1].astype(int).tolist(), edges[1:].astype(int).tolist(), cnt.tolist()))

bins = [0,1,2,3,4,5,6,8,10,15,20,60]
print("\nTrain effective length histogram:")
for lo, hi, c in histo(train_strikes, bins):
    print(f"  [{lo:>2},{hi:>2}): {c:>5} ({c/len(train_strikes)*100:5.2f}%)")
print("Test length histogram:")
for lo, hi, c in histo(test_len, bins):
    print(f"  [{lo:>2},{hi:>2}): {c:>5} ({c/len(test_len)*100:5.2f}%)")

# 對 test，「sequence_len=1/2/3」各佔多少
print("\n--- test 序列長度分布百分比 ---")
for k in [1,2,3,4,5,6,7,8,10,15]:
    pct = (test_len==k).mean()*100
    print(f"  test_len == {k:>2}: {(test_len==k).sum():>4} ({pct:5.2f}%)")

# train (effective) 分布
print("\n--- train effective 序列長度分布百分比 ---")
for k in [1,2,3,4,5,6,7,8,10,15]:
    pct = (train_strikes==k).mean()*100
    print(f"  train_eff == {k:>2}: {(train_strikes==k).sum():>4} ({pct:5.2f}%)")

# 平均/中位數
print(f"\nTrain effective mean={train_strikes.mean():.2f}, median={train_strikes.median()}, max={train_strikes.max()}")
print(f"Test           mean={test_len.mean():.2f}, median={test_len.median()}, max={test_len.max()}")

# === 寫出供報告使用的中介結果 ===
result = {
    "train_rally_size_mean": float(train_len.mean()),
    "train_rally_size_median": float(train_len.median()),
    "train_rally_size_p95": float(train_len.quantile(0.95)),
    "train_rally_size_max": int(train_len.max()),
    "train_effective_mean": float(train_strikes.mean()),
    "train_effective_median": float(train_strikes.median()),
    "train_effective_p95": float(train_strikes.quantile(0.95)),
    "test_size_mean": float(test_len.mean()),
    "test_size_median": float(test_len.median()),
    "test_size_p95": float(test_len.quantile(0.95)),
    "test_size_max": int(test_len.max()),
    "test_pct_len_1": float((test_len==1).mean()),
    "test_pct_len_2": float((test_len==2).mean()),
    "test_pct_len_3": float((test_len==3).mean()),
    "test_pct_len_le3": float((test_len<=3).mean()),
    "train_eff_pct_le3": float((train_strikes<=3).mean()),
    "train_last_handId0_ratio": float((last_rows.handId==0).mean()),
    "train_last_strikeId_values": Counter(last_rows.strikeId).most_common(),
}
with open(f"{OUT}/02_seq_length.json","w") as f:
    json.dump(result, f, indent=2, ensure_ascii=False, default=str)
print("\nSaved:", f"{OUT}/02_seq_length.json")
