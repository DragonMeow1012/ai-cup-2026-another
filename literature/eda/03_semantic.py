"""釐清 train 最後一行的語義 + serverGetPoint 性質"""
import pandas as pd
import numpy as np
from collections import Counter

train = pd.read_csv("/mnt/wdc4tb/users/jamessu/_yokai_home/2026_AICUP/dataset/train.csv")
test  = pd.read_csv("/mnt/wdc4tb/users/jamessu/_yokai_home/2026_AICUP/dataset/test_new.csv")

# 取一個 rally 看完整內容
print("=== Train rally_uid=1 完整內容 ===")
print(train[train.rally_uid==1].to_string())
print()
print("=== Train rally_uid=2 完整內容 ===")
print(train[train.rally_uid==2].to_string())
print()
print("=== Train rally_uid=3 完整內容 ===")
print(train[train.rally_uid==3].to_string())

print()
print("=== Test rally_uid=15188 完整內容 (test 第一個) ===")
print(test[test.rally_uid==15188].to_string())
print()
print("=== Test rally_uid=15194 (應該有 4 拍) ===")
print(test[test.rally_uid==15194].to_string())

# train 最後一行特徵 (是否就是 PDF 講的「回合結束」標記)
last_idx = train.groupby("rally_uid")["strikeNumber"].idxmax()
last_rows = train.loc[last_idx]
print()
print("--- Train 最後一拍 各欄位 0 比例 ---")
for c in ['handId','strengthId','spinId','actionId','pointId','positionId','strikeId']:
    cnt0 = (last_rows[c]==0).sum()
    print(f"  {c:15s} value=0 比例: {cnt0/len(last_rows)*100:6.2f}% (n={cnt0}/{len(last_rows)})")

# 看看「最後一拍 strikeId」分布
print()
print("--- Train 最後一拍 strikeId 分布 ---")
print(last_rows.strikeId.value_counts())

# 看 train rally 倒數第二拍 vs 最後一拍 對比
sorted_train = train.sort_values(["rally_uid","strikeNumber"])
# 給每個 row 標 'is_last' 'is_second_last'
def add_pos(g):
    g = g.copy()
    g["pos_from_end"] = len(g) - 1 - np.arange(len(g))
    return g
# 速度: 用 groupby + rank
sorted_train["pos_from_end"] = sorted_train.groupby("rally_uid")["strikeNumber"].transform("max") - sorted_train["strikeNumber"]
print()
print("--- 按距 rally 末位的位置看 actionId 分布 ---")
for pos in [0,1,2,3,4]:
    sub = sorted_train[sorted_train.pos_from_end == pos]
    top5 = sub.actionId.value_counts().head(5).to_dict()
    print(f"  pos_from_end={pos} (n={len(sub)}): actionId top5 = {top5}")

print()
print("--- 按距 rally 末位的位置看 pointId 分布 ---")
for pos in [0,1,2,3,4]:
    sub = sorted_train[sorted_train.pos_from_end == pos]
    top5 = sub.pointId.value_counts().head(5).to_dict()
    print(f"  pos_from_end={pos} (n={len(sub)}): pointId top5 = {top5}")

# === serverGetPoint 在 rally 內是不是常數？===
sgp_per_rally = train.groupby("rally_uid")["serverGetPoint"].nunique()
print()
print(f"\nTrain serverGetPoint 每 rally 唯一值數 == 1 的 rally 比例: {(sgp_per_rally==1).mean()*100:.4f}%")
print(f"Train serverGetPoint 每 rally 唯一值數 distribution: {sgp_per_rally.value_counts().to_dict()}")

# 同 rally 中 strikeNumber=1 時的 gamePlayerId 是 server, 看是否 == 整局 SGP 那一方
# 規則: 第一拍的 gamePlayerId 是發球者
# rally winner 就是 rally 最後一拍的 gamePlayerId （誰打最後一拍，誰得分 -> 或是相反?)
# 我們對比: 第一拍的 gamePlayerId 是不是發球, serverGetPoint = 是 1 時，最後一拍誰打？

# 先取每 rally 的第一拍 server
first_idx = train.groupby("rally_uid")["strikeNumber"].idxmin()
first_rows = train.loc[first_idx, ["rally_uid","gamePlayerId","gamePlayerOtherId","serverGetPoint","strikeId"]]
first_rows.columns = ["rally_uid","server_id","receiver_id","sgp_first","strikeId_first"]

# 最後一拍打球者
last_rows2 = last_rows[["rally_uid","gamePlayerId","strikeNumber"]].copy()
last_rows2.columns = ["rally_uid","last_player","rally_len"]

merged = first_rows.merge(last_rows2, on="rally_uid")
merged["last_is_server"] = (merged.last_player == merged.server_id).astype(int)

# 1) 在 serverGetPoint=1 (發球者得分) 時, 最後一拍打球者
print()
print("--- 發球得分 vs 接球得分 vs 最後一拍打球者 ---")
print("sgp=1 (發球者得分) 時, 最後一拍是 server 的比例:",
      merged[merged.sgp_first==1].last_is_server.mean())
print("sgp=0 (接球者得分) 時, 最後一拍是 server 的比例:",
      merged[merged.sgp_first==0].last_is_server.mean())
# 規則應該是: 失誤球者「打了那拍」之後 rally 結束 → 失誤者得分? 還是對方得分?
# 從表看: 若最後一拍的 strikeId 是 「padding/結束」（actionId=0 之類），需要看倒數第二拍的打球者

# 看倒數第二拍 (pos_from_end=1, 即真正最後一個有效拍) 的打球者
sec_last = sorted_train[sorted_train.pos_from_end == 1].copy()
sec_last = sec_last[["rally_uid","gamePlayerId"]].rename(columns={"gamePlayerId":"sec_last_player"})
merged = merged.merge(sec_last, on="rally_uid", how="left")
merged["sec_last_is_server"] = (merged.sec_last_player == merged.server_id).astype(int)

print()
print("sgp=1 時, 倒數第二拍是 server 的比例:",
      merged[merged.sgp_first==1].sec_last_is_server.mean())
print("sgp=0 時, 倒數第二拍是 server 的比例:",
      merged[merged.sgp_first==0].sec_last_is_server.mean())

# === scoreSelf, scoreOther 推 serverGetPoint? ===
# 看 train: 同 rally_uid 內 (scoreSelf, scoreOther) 是不是常數
ss_unique = train.groupby("rally_uid").apply(lambda g: g[["scoreSelf","scoreOther"]].drop_duplicates().shape[0], include_groups=False)
print()
print(f"\nTrain 同 rally 內 (scoreSelf,scoreOther) 唯一組合數 == 1 的 rally 比例: "
      f"{(ss_unique==1).mean()*100:.2f}%")
print(f"唯一組合數 distribution: {ss_unique.value_counts().to_dict()}")
# 因為視角會交替 → 不是常數

# 同 rally 內 scoreSelf, scoreOther 的取值
print("\n例子 (rally_uid=1) score 變化:")
print(train[train.rally_uid==1][["strikeNumber","gamePlayerId","gamePlayerOtherId","scoreSelf","scoreOther","serverGetPoint"]].to_string())
