"""C. 條件互資訊"""
import pandas as pd
import numpy as np
from collections import defaultdict
from sklearn.metrics import f1_score

train = pd.read_csv("/mnt/wdc4tb/users/jamessu/_yokai_home/2026_AICUP/dataset/train.csv")

train["max_sn"] = train.groupby("rally_uid")["strikeNumber"].transform("max")
train["is_last"] = (train.strikeNumber == train.max_sn).astype(int)
valid = train[train.is_last==0].copy()

valid = valid.sort_values(["rally_uid","strikeNumber"]).reset_index(drop=True)
for c in ["actionId","pointId","handId","spinId","strikeId","strengthId","gamePlayerId","gamePlayerOtherId"]:
    valid[f"{c}_next"] = valid.groupby("rally_uid")[c].shift(-1)
ns = valid.dropna(subset=["actionId_next"]).copy()
for c in ["actionId_next","pointId_next","handId_next","spinId_next","strikeId_next"]:
    ns[c] = ns[c].astype(int)

# === 互資訊 I(X;Y) = H(Y) - H(Y|X) ===
def joint_entropy(x, y):
    df = pd.DataFrame({"x":x, "y":y})
    p_xy = df.groupby(["x","y"]).size() / len(df)
    return float(-(p_xy * np.log(p_xy)).sum())

def entropy_h(x):
    counts = pd.Series(x).value_counts(normalize=True)
    return float(-(counts * np.log(counts)).sum())

def mi(x, y):
    return entropy_h(x) + entropy_h(y) - joint_entropy(x, y)

# === pointId_next: P(pointId_next | X) ===
print("=== Mutual Information with pointId_next ===")
target = "pointId_next"
y = ns[target].values
H_y = entropy_h(y)
print(f"H({target}) = {H_y:.4f} nats (max if uniform 10 classes = {np.log(10):.4f})")
features = ["actionId","pointId","handId","strikeId","spinId","strengthId",
            "handId_next","strikeId_next","spinId_next"]
# 注意: handId_next 是「下一拍打球者」的手，在 next stroke 預測時也是未知的
# 但對 pointId_next 預測時，我們在預測 actionId_next 與 pointId_next 是「同時」
# 所以 handId_next 是不可用的 (那是 next 的屬性). 看 (現有拍特徵) 對 next 的 MI
print(f"\n  feature           : MI(feat -> {target})")
for f in features:
    x = ns[f].values
    m = mi(x, y)
    print(f"  {f:18s}: {m:.4f} nats ({m/H_y*100:.2f}% of H(Y))")

# === pair MI: 「對手手別 + 自己 spin + 自己 action」對 pointId_next ===
print("\n=== Multi-feature MI: pointId_next ===")
def joint(*cols):
    return ns[list(cols)].astype(str).agg("_".join, axis=1).values

# 把對手 hand 視為「接球方 hand」: gamePlayerOtherId 是當下被打的目標 -> 但 handId 紀錄的是當下打球者
# 換句話: 當下拍打的人是 gamePlayerId, 手是 handId. 對手 hand 不在當下行直接有
# 但對手 hand 可以從前一拍 / 後一拍推: 後一拍的 handId = 對手 (因為打球者交替)
# 確認: 加 next 行的 handId 作 「對手的手」 (此為下一拍要預測但 handId 不是 target -> 可當推論變數)
# 但實際 inference 時 handId_next 是「未知」
# 真正可用: 「rally 內已知的最後一拍打球者的對手手」 (從之前其他拍找)
# 簡化: 「對手 hand」 = handId_next (該 rally 中下一拍打球者就是當下對手)
# 對訓練,這是可知的; 對推論,這就是「對手 hand」由上一場/上一拍資料推

# 對 pointId_next 條件分布
combos = [
    ("actionId",),
    ("handId_next",),  # 對手手別
    ("spinId",),
    ("actionId","handId_next"),
    ("actionId","spinId"),
    ("actionId","spinId","handId_next"),
    ("actionId","spinId","handId_next","strikeId"),
]
for cols in combos:
    x = joint(*cols)
    m = mi(x, y)
    print(f"  cond on {cols}: MI = {m:.4f} ({m/H_y*100:.2f}% of H(Y)), n_unique_x = {len(np.unique(x))}")

# === actionId_next: P(actionId_next | X) ===
print("\n\n=== Mutual Information with actionId_next ===")
y = ns["actionId_next"].values
H_y = entropy_h(y)
print(f"H(actionId_next) = {H_y:.4f} (max if uniform 19 = {np.log(19):.4f})")
features = ["actionId","pointId","handId","strikeId","spinId","strengthId","strikeId_next"]
for f in features:
    x = ns[f].values
    m = mi(x, y)
    print(f"  {f:18s}: {m:.4f} nats ({m/H_y*100:.2f}% of H(Y))")

combos = [
    ("strikeId_next",),
    ("strikeId","actionId"),
    ("strikeId_next","actionId"),
    ("strikeId_next","actionId","pointId"),
    ("strikeId_next","actionId","pointId","spinId"),
]
for cols in combos:
    x = joint(*cols)
    m = mi(x, y)
    print(f"  cond on {cols}: MI = {m:.4f} ({m/H_y*100:.2f}% of H(Y)), n_unique = {len(np.unique(x))}")


# === lookup table baseline: 給最佳 conditional ===
# 用 (strikeId_next, actionId, pointId) 預測 actionId_next 的 macro-F1
print("\n=== Lookup-table baseline ===")
def lookup_predict(cond_cols, target_col, k_fold=5):
    """leave-one-out approx: 簡單 80/20 split"""
    rng = np.random.RandomState(0)
    idx = rng.permutation(len(ns))
    cut = int(len(ns) * 0.8)
    tr_idx, va_idx = idx[:cut], idx[cut:]
    tr = ns.iloc[tr_idx]
    va = ns.iloc[va_idx]
    # 學: P(target | cond)
    lookup = tr.groupby(list(cond_cols))[target_col].agg(lambda s: s.value_counts().idxmax())
    # global majority backup
    global_maj = tr[target_col].value_counts().idxmax()
    # predict
    va_key = list(zip(*[va[c].values for c in cond_cols])) if len(cond_cols)>1 else va[cond_cols[0]].tolist()
    preds = []
    if len(cond_cols)==1:
        for k in va_key:
            preds.append(lookup.get(k, global_maj))
    else:
        for k in va_key:
            preds.append(lookup.get(k, global_maj))
    preds = np.array(preds)
    y_va = va[target_col].values
    n_classes = 19 if target_col=="actionId_next" else 10
    f1 = f1_score(y_va, preds, average='macro', labels=list(range(n_classes)), zero_division=0)
    acc = (preds==y_va).mean()
    return f1, acc

for cond, tgt in [
    (("strikeId_next",), "actionId_next"),
    (("strikeId_next","actionId"), "actionId_next"),
    (("strikeId_next","actionId","pointId"), "actionId_next"),
    (("strikeId_next","actionId","pointId","spinId"), "actionId_next"),
    (("strikeNumber","actionId","pointId"), "actionId_next"),
    (("handId_next","actionId"), "pointId_next"),
    (("handId_next","actionId","spinId"), "pointId_next"),
    (("handId_next","actionId","pointId"), "pointId_next"),
    (("handId_next","actionId","pointId","spinId"), "pointId_next"),
]:
    f1, acc = lookup_predict(cond, tgt)
    print(f"  cond={cond} -> {tgt}: macro-F1={f1:.4f}, acc={acc:.4f}")
