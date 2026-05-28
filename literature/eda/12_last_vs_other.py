"""B3. 序列最後一拍 (valid 的 last) vs 非最後一拍的 actionId 分布"""
import pandas as pd
import numpy as np

train = pd.read_csv("/mnt/wdc4tb/users/jamessu/_yokai_home/2026_AICUP/dataset/train.csv")

train["max_sn"] = train.groupby("rally_uid")["strikeNumber"].transform("max")
train["is_last"] = (train.strikeNumber == train.max_sn).astype(int)
valid = train[train.is_last==0].copy()

# valid 內: 標記「是否為 rally valid 的最後一拍」(即 sgp 規則的 last valid)
valid["max_sn_v"] = valid.groupby("rally_uid")["strikeNumber"].transform("max")
valid["is_last_valid"] = (valid.strikeNumber == valid.max_sn_v).astype(int)

last_valid = valid[valid.is_last_valid==1]
non_last_valid = valid[valid.is_last_valid==0]
print(f"valid rows: {len(valid)}, last_valid: {len(last_valid)}, non_last_valid: {len(non_last_valid)}")

# actionId 分布
print("\n=== actionId 分布: last valid vs non-last valid ===")
print(f"{'cls':>4} {'last%':>8} {'non_last%':>10} {'diff':>8}")
la = last_valid.actionId.value_counts(normalize=True)
nla = non_last_valid.actionId.value_counts(normalize=True)
for k in range(19):
    p1 = la.get(k, 0)*100
    p2 = nla.get(k, 0)*100
    print(f"  {k:>2}  {p1:>6.2f}%   {p2:>6.2f}%   {p1-p2:+6.2f}")

print("\n=== pointId 分布: last valid vs non-last valid ===")
lp = last_valid.pointId.value_counts(normalize=True)
nlp = non_last_valid.pointId.value_counts(normalize=True)
for k in range(10):
    p1 = lp.get(k, 0)*100
    p2 = nlp.get(k, 0)*100
    print(f"  {k:>2}  {p1:>6.2f}%   {p2:>6.2f}%   {p1-p2:+6.2f}")

# === 在 last_valid 中 (rally 真正最後一拍), 看 sgp=1 vs sgp=0 時 actionId 分布 ===
# 規則: last_valid + sgp=1 → server 打了最後一拍 (得分球)
#       last_valid + sgp=0 → receiver 打了最後一拍
print("\n=== last_valid 中 sgp=1 vs sgp=0 的 actionId 分布 (top 8 each) ===")
for sgp in [1,0]:
    sub = last_valid[last_valid.serverGetPoint==sgp]
    print(f"sgp={sgp} (n={len(sub)}): {sub.actionId.value_counts().head(8).to_dict()}")

# === numberGame 與 sgp 關係 ===
print("\n=== numberGame 對 sgp 影響 ===")
ng = train.groupby("rally_uid").agg({"numberGame":"first","serverGetPoint":"first"})
print(ng.groupby("numberGame").serverGetPoint.agg(['count','mean']))

# === score 對 sgp 影響 (高分區 vs 低分區) ===
sgp_score = train.groupby("rally_uid").agg(
    server_score=("scoreSelf", "first"),
    receiver_score=("scoreOther", "first"),
    sgp=("serverGetPoint","first"))
print("\nsgp by leading status (是否領先):")
sgp_score["lead"] = np.where(sgp_score.server_score>sgp_score.receiver_score, "server_lead",
                              np.where(sgp_score.server_score<sgp_score.receiver_score, "receiver_lead", "tie"))
print(sgp_score.groupby("lead").sgp.agg(["count","mean"]))

# === 計算每個玩家的 win rate (作為 player feature) ===
# 對每 player, 統計 (作為 server 時 sgp=1 的比例)
first_idx = train.groupby("rally_uid")["strikeNumber"].idxmin()
first = train.loc[first_idx][["rally_uid","gamePlayerId","gamePlayerOtherId","serverGetPoint"]]
first.columns = ["rally_uid","server","receiver","sgp"]
srv_winrate = first.groupby("server").sgp.agg(["count","mean"]).sort_values("count",ascending=False)
print("\n=== Train server win-rate (前 10 名 by 出現次數) ===")
print(srv_winrate.head(10))
print(f"All servers mean win rate: {srv_winrate['mean'].mean():.4f}")
print(f"Server win rate std: {srv_winrate['mean'].std():.4f}")
