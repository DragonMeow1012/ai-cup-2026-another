"""核心: 模擬 test 結構, 看「給定 known k 拍 -> 預測第 k+1 拍」的 baseline 與 entropy"""
import pandas as pd
import numpy as np
from collections import Counter
from sklearn.metrics import f1_score

train = pd.read_csv("/mnt/wdc4tb/users/jamessu/_yokai_home/2026_AICUP/dataset/train.csv")
test  = pd.read_csv("/mnt/wdc4tb/users/jamessu/_yokai_home/2026_AICUP/dataset/test_new.csv")

# Train: 過濾掉結束標記 (rally 末位行)
train["max_sn"] = train.groupby("rally_uid")["strikeNumber"].transform("max")
train["is_last_row"] = (train.strikeNumber == train.max_sn).astype(int)
valid = train[train.is_last_row==0].copy()  # 有效歷史拍

# === 對 test, 統計每個 rally 的 known 拍數 (即 max strikeNumber) ===
test_known_len = test.groupby("rally_uid").size()
print("Test 的 known 序列長度分布:")
print(test_known_len.value_counts().sort_index().head(15))

# === 對 train, 模擬「給 k 拍 -> 預測第 k+1 拍」===
# 對每個 rally R, 對 k = 1..N-1, 構造一個樣本: input=拍 1..k, label=拍 k+1
# 其中 N 是 valid (effective) 拍數
valid = valid.sort_values(["rally_uid","strikeNumber"]).reset_index(drop=True)
valid["actionId_next"] = valid.groupby("rally_uid")["actionId"].shift(-1)
valid["pointId_next"]  = valid.groupby("rally_uid")["pointId"].shift(-1)
valid["handId_next"]   = valid.groupby("rally_uid")["handId"].shift(-1)
valid["strikeId_next"] = valid.groupby("rally_uid")["strikeId"].shift(-1)

# 過濾掉 rally 內最後一個 valid 行 (它的 next 對應結束標記行，不能用)
ns = valid.dropna(subset=["actionId_next"]).copy()
ns["actionId_next"] = ns["actionId_next"].astype(int)
ns["pointId_next"]  = ns["pointId_next"].astype(int)
# strikeNumber 是 "已知" 拍的 strikeNumber, 也就是 "input 序列的長度"
ns["known_len"] = ns["strikeNumber"]

print(f"\nTrain 可生成的 next-stroke samples: {len(ns)}")

# === 對每個 known_len k, 看 next-stroke 的 entropy / majority baseline ===
def entropy(probs):
    p = np.asarray(probs, dtype=float)
    p = p[p>0]
    return float(-(p*np.log(p)).sum())

print("\n--- 對不同 known_len k, next-stroke label 的 entropy 與 majority baseline ---")
print(f"{'k':>3} {'n':>6} {'A_entropy':>10} {'A_maj%':>7} {'P_entropy':>10} {'P_maj%':>7} {'A_maj':>5} {'P_maj':>5}")
rows = []
for k in [1,2,3,4,5,6,7,8,10,15]:
    sub = ns[ns.known_len == k]
    if len(sub)==0: continue
    a_counts = sub.actionId_next.value_counts()
    a_total  = a_counts.sum()
    a_ent    = entropy(a_counts.values / a_total)
    a_maj    = a_counts.idxmax()
    a_maj_p  = a_counts.max()/a_total

    p_counts = sub.pointId_next.value_counts()
    p_ent    = entropy(p_counts.values / p_counts.sum())
    p_maj    = p_counts.idxmax()
    p_maj_p  = p_counts.max()/p_counts.sum()

    print(f"{k:>3d} {len(sub):>6d} {a_ent:>10.4f} {a_maj_p*100:>6.2f}% {p_ent:>10.4f} {p_maj_p*100:>6.2f}% "
          f"{a_maj:>5d} {p_maj:>5d}")
    rows.append({"k":k,"n":len(sub),"a_entropy":a_ent,"a_maj":int(a_maj),"a_maj_pct":a_maj_p,
                 "p_entropy":p_ent,"p_maj":int(p_maj),"p_maj_pct":p_maj_p})

# 全資料 baseline (混合 k)
print(f"\n--- 整體 (所有 k) ---")
a_counts = ns.actionId_next.value_counts()
p_counts = ns.pointId_next.value_counts()
print(f"all_n={len(ns)} A_entropy={entropy(a_counts/len(ns)):.4f} P_entropy={entropy(p_counts/len(ns)):.4f}")

# === 模擬 test 短序列 baseline: 把 train 截斷到 k 拍當 input ===
# 但這裡其實就是上面在 ns 裡按 known_len 分組 -> majority class baseline
# 計算 macro-F1: 給 known_len=k 的所有 sample, 用「對應 k 的 majority class」當預測
print("\n--- 短序列 baseline: 對每個 k 用對應的 majority class ---")
# 對所有 k=1..max 構造預測
ns["a_pred_majK"] = -1
ns["p_pred_majK"] = -1
for k in ns.known_len.unique():
    sub_idx = ns.known_len == k
    sub = ns[sub_idx]
    if len(sub)==0: continue
    ns.loc[sub_idx, "a_pred_majK"] = sub.actionId_next.value_counts().idxmax()
    ns.loc[sub_idx, "p_pred_majK"] = sub.pointId_next.value_counts().idxmax()

# 計算 macro-F1 (用 train 內自身)
y_a = ns.actionId_next.values
y_p = ns.pointId_next.values
f1_a_k = f1_score(y_a, ns["a_pred_majK"].values, average='macro', labels=list(range(19)), zero_division=0)
f1_p_k = f1_score(y_p, ns["p_pred_majK"].values, average='macro', labels=list(range(10)), zero_division=0)
print(f"  per-k majority baseline: actionId macro-F1 = {f1_a_k:.4f}")
print(f"  per-k majority baseline: pointId  macro-F1 = {f1_p_k:.4f}")

# 整體 majority
maj_a_all = ns.actionId_next.value_counts().idxmax()
maj_p_all = ns.pointId_next.value_counts().idxmax()
f1_a_g = f1_score(y_a, np.full_like(y_a, maj_a_all), average='macro', labels=list(range(19)), zero_division=0)
f1_p_g = f1_score(y_p, np.full_like(y_p, maj_p_all), average='macro', labels=list(range(10)), zero_division=0)
print(f"  global majority baseline: actionId macro-F1 = {f1_a_g:.4f} (maj={maj_a_all})")
print(f"  global majority baseline: pointId  macro-F1 = {f1_p_g:.4f} (maj={maj_p_all})")

# === 重要: 看 strikeId_next 是不是 deterministic by k 推導 ===
# 因為 k=1 時 next 是第 2 拍 (strikeId=2), k>=2 時 next strikeId 應該是 4
# 那 next-stroke 的 actionId 也會根據 strikeId 而集中在某些值
print("\n--- 第 k+1 拍的 strikeId 分布 (按 k) ---")
for k in [1,2,3,4,5,6]:
    sub = ns[ns.known_len == k]
    print(f"  k={k}: strikeId_next dist = {sub.strikeId_next.value_counts().to_dict()}")

# === 看 next-stroke actionId 在不同 strikeId_next 下的分布 ===
print("\n--- next actionId 在 strikeId_next=2 (接發) 的分布 (k=1 對應) ---")
sub_k1 = ns[ns.known_len==1]
print(sub_k1.actionId_next.value_counts().head(8))

print("\n--- next actionId 在 strikeId_next=4 (rally 中段) 的分布 (k=2 對應) ---")
sub_k2 = ns[ns.known_len==2]
print(sub_k2.actionId_next.value_counts().head(8))

print("\n--- next actionId 在 k=3 對應 ---")
sub_k3 = ns[ns.known_len==3]
print(sub_k3.actionId_next.value_counts().head(8))

# 儲存 baseline
import json
out = {
    "per_k_entropy": rows,
    "per_k_majority_f1_action": float(f1_a_k),
    "per_k_majority_f1_point": float(f1_p_k),
    "global_majority_f1_action": float(f1_a_g),
    "global_majority_f1_point": float(f1_p_g),
    "global_majority_action_class": int(maj_a_all),
    "global_majority_point_class": int(maj_p_all),
}
with open("/mnt/wdc4tb/users/jamessu/_yokai_home/2026_AICUP/literature/eda/06_baseline.json","w") as f:
    json.dump(out, f, indent=2, ensure_ascii=False)
