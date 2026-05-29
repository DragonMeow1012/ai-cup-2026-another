"""分析序列轉移結構,為特徵工程提供依據。"""
import pandas as pd, numpy as np

tr = pd.read_csv("dataset/train.csv").sort_values(["rally_uid", "strikeNumber"])

# 剝結束拍(末列 pointId==0)
last = tr.groupby("rally_uid").tail(1)
is_term = pd.Series(False, index=tr.index)
is_term.loc[last.index] = (last.pointId == 0).values
real = tr[~is_term].copy()

print("=== 1. 給定『當前 strikeId』, 下一拍 actionId 的條件分布 (預測力來源) ===")
# strikeId: 1=發球, 2=接發, 4=第三板後
real["next_action"] = real.groupby("rally_uid")["actionId"].shift(-1)
real["next_point"] = real.groupby("rally_uid")["pointId"].shift(-1)
for sid in [1, 2, 4]:
    sub = real[real.strikeId == sid].dropna(subset=["next_action"])
    if len(sub) == 0: continue
    top = sub.next_action.value_counts(normalize=True).head(5)
    print(f"strikeId={sid} (n={len(sub)}): next_action top5 = {dict((int(k),round(v,3)) for k,v in top.items())}")

print("\n=== 2. 給定『當前 actionId』, 下一拍 actionId (球種轉移矩陣對角線強度) ===")
for a in [1, 10, 13, 6, 2]:
    sub = real[real.actionId == a].dropna(subset=["next_action"])
    if len(sub) == 0: continue
    top = sub.next_action.value_counts(normalize=True).head(4)
    print(f"action={a} (n={len(sub)}): next top4 = {dict((int(k),round(v,3)) for k,v in top.items())}")

print("\n=== 3. 給定 (spinId, actionId), 下一拍 actionId 是否更可預測 ===")
real["pred_base"] = real.next_action.notna()
sub = real.dropna(subset=["next_action"])
# baseline entropy vs conditional
def entropy(s):
    p = s.value_counts(normalize=True).values
    return -(p*np.log(p+1e-12)).sum()
H0 = entropy(sub.next_action)
H_strike = sub.groupby("strikeId").next_action.apply(entropy)
print(f"H(next_action) 無條件 = {H0:.3f}")
print(f"H(next_action | strikeId) = {(sub.groupby('strikeId').size()/len(sub) * H_strike).sum():.3f}")
Hsa = sub.groupby(["strikeId","actionId"]).next_action.apply(entropy)
w = sub.groupby(["strikeId","actionId"]).size()/len(sub)
print(f"H(next_action | strikeId,actionId) = {(w*Hsa).sum():.3f}")

print("\n=== 4. last-stroke 直接複製當 baseline: P(next_action == cur_action) ===")
print(f"P(next_action == cur_action) = {(sub.next_action==sub.actionId).mean():.3f}")
print(f"P(next_point  == cur_point ) = {(sub.next_point==sub.pointId).mean():.3f}")

print("\n=== 5. majority-class baseline F1 概念 (最常見類別佔比) ===")
print(f"action 最常見類別佔比: {sub.next_action.value_counts(normalize=True).iloc[0]:.3f}")
print(f"point  最常見類別佔比: {sub.next_point.value_counts(normalize=True).iloc[0]:.3f}")

print("\n=== 6. serverGetPoint vs prefix 特徵的相關性 (AUC 來源在哪) ===")
# 用 rally 第一拍資訊 + 長度
rally = tr.groupby("rally_uid").agg(
    sgp=("serverGetPoint","first"),
    n_strokes=("strikeNumber","max"),
    first_action=("actionId","first"),
    first_spin=("spinId","first"),
    sex=("sex","first"),
).reset_index()
from sklearn.metrics import roc_auc_score
for col in ["n_strokes","first_action","first_spin"]:
    try:
        auc = roc_auc_score(rally.sgp, rally[col])
        print(f"AUC(serverGetPoint ~ {col}) = {auc:.3f}  (單變量, 完整 rally)")
    except Exception as e:
        print(col, "err", e)
# 關鍵: 用 prefix 能看到的東西 (前2拍) 預測 sgp 有多少訊號
print("注意: 上面 n_strokes 用了完整 rally 長度=洩漏; test 只有 prefix 看不到真長度")
