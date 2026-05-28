"""B. 標籤洩漏: serverGetPoint <- (scoreSelf, scoreOther) 推導"""
import pandas as pd
import numpy as np

train = pd.read_csv("/mnt/wdc4tb/users/jamessu/_yokai_home/2026_AICUP/dataset/train.csv")
test  = pd.read_csv("/mnt/wdc4tb/users/jamessu/_yokai_home/2026_AICUP/dataset/test_new.csv")

# serverGetPoint = 1 表示發球者得分
# 用 rally 內第一拍的 (scoreSelf, scoreOther) 推: 第一拍的「我」是發球者, 他的 score 在「rally 結束前」
# 若該 rally 發球者得分 -> 下個 rally 中發球者的 score+1
# 但同 rally 內 score 是 「rally 開始之前」, 所以下個 rally 開頭 score 變化 -> 此 rally 誰得分

# Approach: 觀察 sgp 是不是可由「當前 rally 第一拍的 (scoreSelf, scoreOther)」 + 「下個 rally 第一拍的 (scoreSelf, scoreOther)」推導

# 先取每 rally 第一拍
first_idx = train.groupby("rally_uid")["strikeNumber"].idxmin()
first_rows = train.loc[first_idx, ["rally_uid","match","numberGame","rally_id","gamePlayerId","gamePlayerOtherId","scoreSelf","scoreOther","serverGetPoint"]].sort_values(["match","numberGame","rally_id"]).reset_index(drop=True)
first_rows.columns = ["rally_uid","match","numberGame","rally_id","srv","rcv","ss","so","sgp"]

# 對同 (match, numberGame) 內相鄰 rally, 比較 score 差
g = first_rows.sort_values(["match","numberGame","rally_id"]).reset_index(drop=True)

# 對每對相鄰 rally, 計算「next 開始時 server 的 score - current 開始時 server 的 score」
# 但 next rally 的視角可能不同 (server 可能換人)
# 規則: 同一 match.numberGame 內, server 是固定的嗎? (桌球每 2 分換 server)
# 看每 numberGame 內 server 的變化
def server_change_pattern(g):
    return g.srv.values

# 看一個 match.numberGame:
print("=== 看 (match=1, numberGame=1) 的 rally 序列 ===")
sub = g[(g.match==1)&(g.numberGame==1)]
print(sub.to_string())

# === sgp 是不是可以從「rally 內所有 score 變化」推 ===
# 同 rally 內 (scoreSelf, scoreOther) 在 valid 內可能有 1 或 2 種組合 (因為視角交替)
# 重點: sgp 真的可從 (next rally 第一拍 score) - (cur rally 第一拍 score) 推
# 同 match.numberGame 內: server 不一定固定, 每 2 分換, 兩人都可能是 server
# 規則: 同 rally 內「以 server 為視角」, score 是「rally 開始前 server 已有的分」
# 若 sgp=1, next rally 開始時 server 得分 +1, 否則 receiver 得分 +1
# 但 next rally 的視角可能是同人, 也可能換成原 receiver 視角 → 規則複雜

# 簡化檢查: 把 same match.numberGame 內所有 rally 的 (ss+so) 變化看
g["score_sum"] = g.ss + g.so
g["score_sum_next"] = g.groupby(["match","numberGame"]).score_sum.shift(-1)
g["diff"] = g.score_sum_next - g.score_sum
# diff 應該總是 1 (每打完一 rally, 總分 +1)
print(f"\n相鄰 rally 同 game 的 score_sum diff distribution:")
print(g["diff"].value_counts(dropna=False).head(10))
# 主要是 1, 但有時 game 結束後重置 (0?) 或 NaN (最後一 rally)

# === 真正的洩漏檢查: 用 strikeNumber 最大的 row 的 (ss, so) 推 ===
# 取每 rally 的 valid (非結束標記) 最後一拍 (倒數第二行) 的 score
train["max_sn"] = train.groupby("rally_uid")["strikeNumber"].transform("max")
train["is_last"] = (train.strikeNumber == train.max_sn).astype(int)
valid = train[train.is_last==0].copy()
last_valid_idx = valid.groupby("rally_uid")["strikeNumber"].idxmax()
last_valid = valid.loc[last_valid_idx]
# 與 rally first compare
last_valid_simple = last_valid[["rally_uid","scoreSelf","scoreOther","gamePlayerId","serverGetPoint"]].rename(
    columns={"scoreSelf":"ss_last","scoreOther":"so_last","gamePlayerId":"last_player"})
combined = first_rows[["rally_uid","srv","rcv","ss","so","sgp"]].merge(last_valid_simple, on="rally_uid")

# 同 rally 內: 如果 last_player == srv (server 打最後一拍), 通常 sgp=0 (server 失誤)
combined["last_is_server"] = (combined.last_player == combined.srv).astype(int)
print(f"\nlast_is_server 與 sgp 的 cross tab:")
print(pd.crosstab(combined.last_is_server, combined.sgp))
# 應該 last_is_server=1 -> sgp=0 (失誤者得分對方); last_is_server=0 -> sgp=1

# 同 rally 內 (ss, so) 變化推 sgp ===
# 若 same rally 內出現 (ss, so) 變 (ss+1, so) 或 (ss, so+1), 那後者其實是「視角切換」, 不是 score change
# 因為同 rally 內 score 不變
# 真正關鍵: sgp 是否可由 (ss+so) 的奇偶 + rally 內 server 推?
# 我們已驗證: sgp 100% 是 rally 內常數
print(f"\nsgp 是否完全由 (rally 末位 player 是否為 server) 決定?")
ct = pd.crosstab(combined.last_is_server, combined.sgp, margins=True)
print(ct)
# 計算「給 last_is_server -> 預測 sgp」的 accuracy
combined["pred"] = 1 - combined.last_is_server
acc = (combined.pred == combined.sgp).mean()
print(f"用 last_is_server 推 sgp 的 accuracy: {acc:.4f}")

# === 對 test, 我們知道 known 的 last_player, 也知道 server 是誰 (第一拍打球者) ===
# 但問題: test 給的是「歷史 n-1 拍」, 不包含「失誤拍」的下一拍 (那是要預測的)
# rally 是否還沒結束? test 的 known 最後一拍 可能是 server 也可能是 receiver
# 若 test 的 last known 拍是 「rally 還沒結束, 後面還有拍」, 那 sgp 就無法用此規則推
# 我們只能說: 從 known sequence 中根據打球風格/失誤傾向估計 sgp

# 對 test: known last 是 server 比例
test["max_sn"] = test.groupby("rally_uid")["strikeNumber"].transform("max")
test["is_last"] = (test.strikeNumber == test.max_sn).astype(int)
test_last = test[test.is_last==1]
# 第一拍 player 就是 server
test_first = test.groupby("rally_uid").apply(
    lambda g: g.sort_values("strikeNumber").iloc[0].gamePlayerId, include_groups=False).rename("server_id").reset_index()
test_last2 = test_last.merge(test_first, on="rally_uid")
test_last2["last_is_server"] = (test_last2.gamePlayerId == test_last2.server_id).astype(int)
print()
print(f"Test known last is server 比例: {test_last2.last_is_server.mean():.4f}")
# 若這個比例 ~50%, 表示 server/receiver 各半 → 無強規則

# 對 test 每個 rally_uid 預測 sgp: 規則 = 1 - last_is_server  (即 next 拍打球者 = 對手 = 失誤了 + 對手得分)
# 但我們要預測的是 next 拍 (還沒打), 規則應該是:
#   若 next 拍 的「打球者」就是 server -> server 接到對手球準備打 -> 表示對手「上一拍打球, 還沒結束」
# 這個邏輯複雜...
# 簡單: 對 test 我們不知 rally 是否在 known 後結束, 只能說 sgp = 0.5
