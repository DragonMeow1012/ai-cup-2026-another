"""驗證 test 的結構: 是否從 strikeNumber=1 開始且連續"""
import pandas as pd
import numpy as np
from collections import Counter

test = pd.read_csv("/mnt/wdc4tb/users/jamessu/_yokai_home/2026_AICUP/dataset/test_new.csv")
train = pd.read_csv("/mnt/wdc4tb/users/jamessu/_yokai_home/2026_AICUP/dataset/train.csv")

# 每 rally 第一拍 strikeNumber 必須是 1
first_sn = test.groupby("rally_uid")["strikeNumber"].min()
print("Test 每 rally 起始 strikeNumber == 1 的比例:", (first_sn==1).mean())
print("Test 起始 strikeNumber distribution:", first_sn.value_counts().to_dict())

# strikeNumber 是否連續
def is_contiguous(g):
    s = g["strikeNumber"].sort_values().values
    return np.all(np.diff(s)==1) and s[0]==1
contig = test.groupby("rally_uid").apply(is_contiguous, include_groups=False)
print("Test strikeNumber 完全連續且從1開始的 rally 比例:", contig.mean())

# test 是否也有「末位 pointId=0」的填充情況
test_last_idx = test.groupby("rally_uid")["strikeNumber"].idxmax()
test_last = test.loc[test_last_idx]
print()
print("--- Test 最後一拍 (即 known n-1 拍中的最後一拍) 各欄位 0 比例 ---")
for c in ['handId','strengthId','spinId','actionId','pointId','positionId','strikeId']:
    print(f"  {c:15s} ==0 比例: {(test_last[c]==0).mean()*100:6.2f}%")

# 推論：test 沒有「結束標記」行，所有 rows 都是「歷史 n-1 拍」
# 那我們要預測的是第 strikeNumber = test_last.strikeNumber + 1 拍 (即下一拍 actionId/pointId)
# 同時也要預測整個 rally 最終 serverGetPoint

# === train rally 內 actionId=0/pointId=0 是不是只有最後一行 ===
train_a0 = (train.actionId==0).sum()
train_a0_not_last = ((train.actionId==0) & (train.groupby("rally_uid")["strikeNumber"].transform("max") != train.strikeNumber)).sum()
print()
print(f"Train actionId==0 總數: {train_a0}, 其中不是 rally 最後一行的: {train_a0_not_last}")

# pointId==0 但不是最後一行
train_p0 = (train.pointId==0).sum()
train_p0_not_last = ((train.pointId==0) & (train.groupby("rally_uid")["strikeNumber"].transform("max") != train.strikeNumber)).sum()
print(f"Train pointId==0 總數: {train_p0}, 其中不是 rally 最後一行的: {train_p0_not_last}")

# === 模擬 test: 對每個 test rally, 它的 sequence 長度就是 known 長度 ===
# 而 train 的 effective sequence (扣末位) 對應每個 train rally 的「完整序列」
# 若要訓練一個 next-stroke prediction，train 可以從每個 rally 切「前 k 拍 -> 預測第 k+1 拍」

# 簡單看 train 是否第一拍永遠 strikeId=1
first_idx = train.groupby("rally_uid")["strikeNumber"].idxmin()
first_rows = train.loc[first_idx]
print()
print("Train 第一拍 strikeId distribution:", first_rows.strikeId.value_counts().to_dict())
print("Train 第二拍 strikeId distribution:", train.loc[train.strikeNumber==2].strikeId.value_counts().to_dict())
print("Train 第三拍 strikeId distribution:", train.loc[train.strikeNumber==3].strikeId.value_counts().to_dict())
print("Train 第四拍 strikeId distribution:", train.loc[train.strikeNumber==4].strikeId.value_counts().to_dict())
# 預期: 1->strikeId=1(發球), 2->strikeId=2(接發), 3+ -> strikeId=4

# test 同樣
print()
print("Test 第一拍 strikeId distribution:", test.loc[test.strikeNumber==1].strikeId.value_counts().to_dict())
print("Test 第二拍 strikeId distribution:", test.loc[test.strikeNumber==2].strikeId.value_counts().to_dict())
print("Test 第三拍 strikeId distribution:", test.loc[test.strikeNumber==3].strikeId.value_counts().to_dict())

# positionId 只在前兩拍有意義 -> 驗證
print()
print("Train positionId 在 strikeNumber=1 distribution:", train.loc[train.strikeNumber==1].positionId.value_counts().to_dict())
print("Train positionId 在 strikeNumber=2 distribution:", train.loc[train.strikeNumber==2].positionId.value_counts().to_dict())
print("Train positionId 在 strikeNumber=3 distribution:", train.loc[train.strikeNumber==3].positionId.value_counts().to_dict())
print("Train positionId 在 strikeNumber>=3 中 ==0 比例:",
      (train.loc[train.strikeNumber>=3].positionId==0).mean())
