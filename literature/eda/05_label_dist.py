"""actionId / pointId / serverGetPoint label 分布 + next-stroke label 分布"""
import pandas as pd
import numpy as np
from collections import Counter
import json

train = pd.read_csv("/mnt/wdc4tb/users/jamessu/_yokai_home/2026_AICUP/dataset/train.csv")
test  = pd.read_csv("/mnt/wdc4tb/users/jamessu/_yokai_home/2026_AICUP/dataset/test_new.csv")

# 過濾「rally 末位結束標記」: 即 strikeNumber == max for each rally
train["max_sn"] = train.groupby("rally_uid")["strikeNumber"].transform("max")
train["is_last_row"] = (train.strikeNumber == train.max_sn).astype(int)

# 有效 (非結束標記) rows
valid = train[train.is_last_row == 0].copy()
end_marker = train[train.is_last_row == 1].copy()

print(f"Train total rows: {len(train)}, valid (non-end) rows: {len(valid)}, end-marker rows: {len(end_marker)}")
print()

# === Valid (非結束標記行) 的分布: 這代表 "歷史拍" 的分布 ===
print("--- Valid actionId 分布 (歷史拍) ---")
va = valid.actionId.value_counts().sort_index()
print(va)
print(f"  actionId==0 出現次數: {(valid.actionId==0).sum()} ({(valid.actionId==0).mean()*100:.2f}%)")

print("\n--- Valid pointId 分布 (歷史拍) ---")
vp = valid.pointId.value_counts().sort_index()
print(vp)
print(f"  pointId==0 出現次數: {(valid.pointId==0).sum()} ({(valid.pointId==0).mean()*100:.2f}%)")

# === 對 next-stroke prediction 的 label 是 end-marker 行嗎？不對，end-marker 是「rally 結束/留白」===
# next-stroke 的 label 應該是「對手第 n 拍要怎麼打」
# 在 train 中，如何構造 next-stroke 訓練樣本？
# 假設 rally 共有 effective N 拍 (1..N), end-marker 是 N+1 行
# 對於 strikeNumber=k (k<N) 的「歷史」, label 就是第 k+1 拍的 (actionId, pointId)
# 對於 strikeNumber=N (最後一拍), label 是「沒有下一拍」 → 在比賽中我們其實要預測「rally 末位之後的虛擬 next 拍」
# 但 train 提供的 end-marker 行 actionId/pointId 都是 0 (沒意義)
# 結論: train 的 end-marker 行不能當 label, 真正能訓練 next-stroke 的樣本是
#       「(rally 拍 1..k) 預測拍 k+1 (1 <= k < N)」, 這樣每個 rally 提供 N-1 個 next-stroke 樣本

# 建構 next-stroke label
# 對每 rally 取 valid 部分, label_i = valid_{i+1} 的 actionId/pointId
def make_next_labels(df):
    df = df.sort_values(["rally_uid","strikeNumber"]).reset_index(drop=True)
    df["actionId_next"] = df.groupby("rally_uid")["actionId"].shift(-1)
    df["pointId_next"]  = df.groupby("rally_uid")["pointId"].shift(-1)
    df["handId_next"]  = df.groupby("rally_uid")["handId"].shift(-1)
    df["spinId_next"]  = df.groupby("rally_uid")["spinId"].shift(-1)
    df["strikeId_next"] = df.groupby("rally_uid")["strikeId"].shift(-1)
    df["gamePlayerId_next"] = df.groupby("rally_uid")["gamePlayerId"].shift(-1)
    return df

valid = make_next_labels(valid)
# 過濾掉最後一個 valid row (它的 next 不在 valid 內 - next 是 end-marker)
ns = valid.dropna(subset=["actionId_next"]).copy()
ns["actionId_next"] = ns["actionId_next"].astype(int)
ns["pointId_next"]  = ns["pointId_next"].astype(int)
print(f"\n可建構 next-stroke 訓練樣本數: {len(ns)} (來自 {ns.rally_uid.nunique()} rallies)")

# === 真正的 actionId_next / pointId_next 分布 ===
print("\n--- next-stroke actionId_next 分布 (這是 task1 真正的 label 分布!) ---")
na = ns.actionId_next.value_counts().sort_index()
total = len(ns)
for k in range(19):
    c = na.get(k, 0)
    print(f"  actionId_next={k:2d}: {c:>5} ({c/total*100:5.2f}%)")

print("\n--- next-stroke pointId_next 分布 ---")
np_ = ns.pointId_next.value_counts().sort_index()
for k in range(10):
    c = np_.get(k, 0)
    print(f"  pointId_next={k:2d}: {c:>5} ({c/total*100:5.2f}%)")

# === Class imbalance metrics ===
def gini_coef(x):
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    if n == 0 or x.sum() == 0:
        return 0.0
    cum = np.cumsum(x)
    return (n + 1 - 2 * cum.sum() / cum[-1]) / n

def entropy(probs):
    p = np.asarray(probs, dtype=float)
    p = p[p>0]
    return -(p * np.log(p)).sum()

# actionId 上下界
na_arr = np.array([na.get(k,0) for k in range(19)])
np_arr = np.array([np_.get(k,0) for k in range(10)])

print("\n--- Class imbalance ---")
print(f"actionId_next: max class = {na_arr.max()} ({na_arr.max()/total*100:.2f}%) "
      f"min nonzero = {na_arr[na_arr>0].min()} ratio max/min = {na_arr.max()/max(na_arr[na_arr>0].min(),1):.1f}")
print(f"actionId_next: gini = {gini_coef(na_arr):.4f}, normalised entropy = {entropy(na_arr/total)/np.log(19):.4f}")
print(f"pointId_next : max class = {np_arr.max()} ({np_arr.max()/total*100:.2f}%) "
      f"min nonzero = {np_arr[np_arr>0].min()} ratio max/min = {np_arr.max()/max(np_arr[np_arr>0].min(),1):.1f}")
print(f"pointId_next : gini = {gini_coef(np_arr):.4f}, normalised entropy = {entropy(np_arr/total)/np.log(10):.4f}")

# 上下界: 上界 macro-F1 = 1.0  下界 = 全部猜 majority class
# 全部猜 majority class 的 macro-F1
from sklearn.metrics import f1_score, accuracy_score
y_a = ns.actionId_next.values
maj_a = np.argmax(na_arr)
pred_a = np.full_like(y_a, maj_a)
f1_a = f1_score(y_a, pred_a, average='macro', labels=list(range(19)), zero_division=0)
acc_a = (pred_a==y_a).mean()
print(f"\nactionId_next baseline (always predict majority class {maj_a}): macro-F1={f1_a:.4f}, acc={acc_a:.4f}")

y_p = ns.pointId_next.values
maj_p = np.argmax(np_arr)
pred_p = np.full_like(y_p, maj_p)
f1_p = f1_score(y_p, pred_p, average='macro', labels=list(range(10)), zero_division=0)
acc_p = (pred_p==y_p).mean()
print(f"pointId_next  baseline (always predict majority class {maj_p}): macro-F1={f1_p:.4f}, acc={acc_p:.4f}")

# 完整 entropy
print(f"\nactionId_next entropy: {entropy(na_arr/total):.4f} nats, "
      f"normalised={entropy(na_arr/total)/np.log(19):.4f}")
print(f"pointId_next  entropy: {entropy(np_arr/total):.4f} nats, "
      f"normalised={entropy(np_arr/total)/np.log(10):.4f}")

# === serverGetPoint 分布 ===
sgp = train.groupby("rally_uid").serverGetPoint.first()
print(f"\nserverGetPoint=1 (發球者得分) 比例: {sgp.mean()*100:.2f}%")
print(f"serverGetPoint=0 (接球者得分) 比例: {(1-sgp.mean())*100:.2f}%")

# Save labels for later use
ns_out = ns[["rally_uid","strikeNumber","actionId","pointId","handId","spinId","strikeId","gamePlayerId",
             "actionId_next","pointId_next"]].copy()
ns_out.to_csv("/mnt/wdc4tb/users/jamessu/_yokai_home/2026_AICUP/literature/eda/next_stroke_samples.csv", index=False)
print(f"\nSaved {len(ns_out)} next-stroke samples to next_stroke_samples.csv")
