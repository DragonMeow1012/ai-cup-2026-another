"""模擬 test 預測目標: 給每個 test rally 對應的 known_len, 推「真的 actionId_next 分布」會像什麼"""
import pandas as pd
import numpy as np
from collections import Counter
from sklearn.metrics import f1_score

train = pd.read_csv("/mnt/wdc4tb/users/jamessu/_yokai_home/2026_AICUP/dataset/train.csv")
test  = pd.read_csv("/mnt/wdc4tb/users/jamessu/_yokai_home/2026_AICUP/dataset/test_new.csv")

train["max_sn"] = train.groupby("rally_uid")["strikeNumber"].transform("max")
train["is_last"] = (train.strikeNumber == train.max_sn).astype(int)
valid = train[train.is_last==0].copy().sort_values(["rally_uid","strikeNumber"]).reset_index(drop=True)

# 建構: 給定 known_len = k, 預測第 k+1 拍
# 從 train: 對每個 rally 若 valid_len >= k+1, 提供樣本 (input=拍1..k, label=拍k+1)
# 由於 rally valid_len = N, 可生成 k=1..N-1 的樣本
valid["actionId_next"] = valid.groupby("rally_uid")["actionId"].shift(-1)
valid["pointId_next"]  = valid.groupby("rally_uid")["pointId"].shift(-1)
valid["strikeId_next"] = valid.groupby("rally_uid")["strikeId"].shift(-1)
valid["handId_next"]   = valid.groupby("rally_uid")["handId"].shift(-1)
ns = valid.dropna(subset=["actionId_next"]).copy()
ns["actionId_next"] = ns["actionId_next"].astype(int)
ns["pointId_next"]  = ns["pointId_next"].astype(int)
ns["strikeId_next"] = ns["strikeId_next"].astype(int)

# === test 的 known_len 分布 ===
test_len = test.groupby("rally_uid").size()
print("Test known_len 分布:")
for k in sorted(test_len.unique()):
    cnt = (test_len==k).sum()
    print(f"  k={k:>3}: {cnt:>4} rallies ({cnt/len(test_len)*100:5.2f}%)")

# === 模擬: 預期 test 的 actionId_next class 分布 ===
# 對 test 中 known_len=k 的 rally, 其下一拍 actionId 的分布類似 train 中 known_len=k 的 next 分布
# 加權平均 train 各 k 的 next-action 分布 -> 預估 test next-action 分布
print("\n=== 預估 test target actionId 分布 (基於 test known_len 分布加權 train) ===")
test_n = len(test_len)
pred_action_dist = np.zeros(19)
pred_point_dist = np.zeros(10)
for k, cnt in test_len.value_counts().items():
    sub = ns[ns.strikeNumber == k]
    if len(sub)==0:
        # k 太大, 用 max k 的分布
        sub = ns[ns.strikeNumber == ns.strikeNumber.max()]
    a_dist = sub.actionId_next.value_counts(normalize=True)
    p_dist = sub.pointId_next.value_counts(normalize=True)
    w = cnt / test_n
    for cls, prob in a_dist.items():
        pred_action_dist[cls] += w * prob
    for cls, prob in p_dist.items():
        pred_point_dist[cls] += w * prob

print("預估 test actionId target 分布:")
for k in range(19):
    print(f"  actionId={k:>2}: {pred_action_dist[k]*100:5.2f}%")
print("\n預估 test pointId target 分布:")
for k in range(10):
    print(f"  pointId={k:>2}: {pred_point_dist[k]*100:5.2f}%")

# === 對 test 整體 baseline ===
# 模擬法: 對 train 各 k 取 majority class, 結合 test 各 k 比例算 weighted macro-F1 預期
# 簡化: 用 train ns 的 known_len 切分 train/val (80/20)
# 並用「per-k majority class」當預測, 計算各 k 的 F1
# 但注意 test 沒有 ground truth → 這只是 sanity check
# 真正想知道的是: 「測試集分布偏移後」一個只靠規則的模型大概表現多少
np.random.seed(0)
idx = np.random.permutation(len(ns))
cut = int(len(ns)*0.8)
tr_idx, va_idx = idx[:cut], idx[cut:]
tr = ns.iloc[tr_idx]; va = ns.iloc[va_idx]

# 訓 lookup: (known_len, actionId, pointId) -> actionId_next
key_cols = ["strikeNumber","actionId","pointId","spinId"]
lookup_a = tr.groupby(key_cols)["actionId_next"].agg(lambda s: s.value_counts().idxmax())
lookup_p = tr.groupby(key_cols)["pointId_next"].agg(lambda s: s.value_counts().idxmax())

global_a = tr.actionId_next.value_counts().idxmax()
global_p = tr.pointId_next.value_counts().idxmax()

va_key = list(zip(*[va[c].values for c in key_cols]))
preds_a = np.array([lookup_a.get(k, global_a) for k in va_key])
preds_p = np.array([lookup_p.get(k, global_p) for k in va_key])

f1_a = f1_score(va.actionId_next.values, preds_a, average='macro', labels=list(range(19)), zero_division=0)
f1_p = f1_score(va.pointId_next.values, preds_p, average='macro', labels=list(range(10)), zero_division=0)
print(f"\nLookup (sn,action,point,spin) baseline on val: A_macroF1={f1_a:.4f}, P_macroF1={f1_p:.4f}")

# === serverGetPoint baseline ===
# 規則: 用 known sequence 最後一個 valid 拍 player 是否為 server 推 sgp
# 但這只有當 rally 在 known 序列後立即結束時才正確; test 給的是「歷史 n-1 拍」, rally 還會繼續
# 所以 sgp 預測的最佳是用 「整 rally 內 player skill / 趨勢」
# 簡單 baseline: 用 (sex, server_id, receiver_id) lookup -> P(sgp)
# 對 train 計算 P(sgp=1 | gamePlayerId, gamePlayerOtherId) 作為 server win rate
first_idx = train.groupby("rally_uid")["strikeNumber"].idxmin()
first = train.loc[first_idx][["rally_uid","gamePlayerId","gamePlayerOtherId","sex","serverGetPoint"]]
first.columns = ["rally_uid","server","receiver","sex","sgp"]
print(f"\nTrain server win rate (sgp=1): {first.sgp.mean():.4f}")
# 如果都猜 1: AUC = 0.5  (baseline)
# 如果用 (server,receiver) lookup 學「對戰勝率」, 再對 unseen player fall back

# === 在 train ns 中, 「known sequence 最後一拍 = server」是否高機率指向「該 rally 最終會 sgp=0」===
ns["server"] = ns.groupby("rally_uid")["gamePlayerId"].transform("first")
ns["last_is_server_so_far"] = (ns.gamePlayerId == ns.server).astype(int)
# 但 ns 是 (input, label), input 最後一拍就是當前 row
# 看 ns 內 sgp 跟 last_is_server_so_far 的關係 (這時 input 不一定是 rally 結束)
print("\nTrain 模擬: 在「input 序列」中最後一拍是 server 是否能預測 sgp?")
ct = pd.crosstab(ns.last_is_server_so_far, ns.serverGetPoint, normalize='index')
print(ct)
print("給定 last in input is server, P(sgp=1):")
print(ct[1])
# 如果 P(sgp=1) 在兩邊都接近 0.5, 表示 input 中拍位置無強指示
