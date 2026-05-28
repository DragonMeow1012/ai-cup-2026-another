"""D. Player overlap + E. Match overlap"""
import pandas as pd
import numpy as np

train = pd.read_csv("/mnt/wdc4tb/users/jamessu/_yokai_home/2026_AICUP/dataset/train.csv")
test  = pd.read_csv("/mnt/wdc4tb/users/jamessu/_yokai_home/2026_AICUP/dataset/test_new.csv")

# === Player overlap ===
train_players = set(train.gamePlayerId.unique()) | set(train.gamePlayerOtherId.unique())
test_players  = set(test.gamePlayerId.unique())  | set(test.gamePlayerOtherId.unique())
print("Train 玩家數:", len(train_players))
print("Test  玩家數:", len(test_players))
print("交集 |T ∩ Tr|:", len(train_players & test_players))
print("Test only (沒在 train 看過):", len(test_players - train_players))
print("Train only:", len(train_players - test_players))

# 對每個 test rally, 它的 2 個 player 都在 train 看過嗎？
test_rally = test.groupby("rally_uid").agg({"gamePlayerId":"first","gamePlayerOtherId":"first"})
test_rally["self_seen"] = test_rally.gamePlayerId.isin(train_players)
test_rally["other_seen"] = test_rally.gamePlayerOtherId.isin(train_players)
test_rally["both_seen"] = test_rally.self_seen & test_rally.other_seen
test_rally["any_unseen"] = ~test_rally.both_seen

print()
print(f"\nTest rallies: {len(test_rally)}")
print(f"  兩個 player 都在 train 看過: {test_rally.both_seen.sum()} ({test_rally.both_seen.mean()*100:.2f}%)")
print(f"  只有一個沒看過: {((~test_rally.both_seen) & (test_rally.self_seen | test_rally.other_seen)).sum()}")
print(f"  兩個都沒看過: {((~test_rally.self_seen) & (~test_rally.other_seen)).sum()}")
print(f"  至少一個沒看過: {test_rally.any_unseen.sum()} ({test_rally.any_unseen.mean()*100:.2f}%)")

# === Match overlap ===
train_match = set(train["match"].unique())
test_match  = set(test["match"].unique())
print()
print("Train match 數:", len(train_match))
print("Test  match 數:", len(test_match))
print("交集:", len(train_match & test_match))
print("Test only match:", len(test_match - train_match))
print("Train only match:", len(train_match - test_match))

# 對每個 test rally, match 在 train 看過嗎
test_rally2 = test.groupby("rally_uid").agg({"match":"first"})
test_rally2["match_seen"] = test_rally2["match"].isin(train_match)
print(f"Test rally match 在 train 看過比例: {test_rally2.match_seen.mean()*100:.2f}%")

# === 對 rally_uid 是不是嚴格分開 ===
print()
print("rally_uid 是否重疊:", len(set(train.rally_uid) & set(test.rally_uid)))
print(f"train rally_uid range: [{train.rally_uid.min()}, {train.rally_uid.max()}]")
print(f"test  rally_uid range: [{test.rally_uid.min()}, {test.rally_uid.max()}]")

# === player frequency ===
from collections import Counter
train_player_freq = Counter()
for p in train.gamePlayerId: train_player_freq[p] += 1
for p in train.gamePlayerOtherId: train_player_freq[p] += 1
test_player_freq = Counter()
for p in test.gamePlayerId: test_player_freq[p] += 1
for p in test.gamePlayerOtherId: test_player_freq[p] += 1

print(f"\nTrain player 出現次數: min={min(train_player_freq.values())} median={int(np.median(list(train_player_freq.values())))} max={max(train_player_freq.values())}")
print(f"Test  player 出現次數: min={min(test_player_freq.values())} median={int(np.median(list(test_player_freq.values())))} max={max(test_player_freq.values())}")

# rare train players (出現次數 < 10): 對 test 中這些 player 的覆蓋
rare_train_players = {p for p,c in train_player_freq.items() if c<10}
test_rare = sum(1 for p in test_players if p in rare_train_players)
print(f"\nTrain 中出現 <10 次的玩家數 (稀有): {len(rare_train_players)}")
print(f"Test 玩家中屬於 train rare 的: {test_rare}")
