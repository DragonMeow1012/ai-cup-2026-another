import pandas as pd
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)

tr  = pd.read_csv("dataset/train.csv")
tr2 = pd.read_csv("dataset/train2.csv")
te  = pd.read_csv("dataset/test_new.csv")
sub = pd.read_csv("dataset/sample_submission_filled.csv")

out = []
def p(*a): out.append(" ".join(str(x) for x in a))

p("############ 三個檔案的身分 ############")
p(f"train.csv     : {tr.rally_uid.nunique():>5} rallies, {len(tr):>6} rows, {tr.match.nunique()} matches  -> 有 serverGetPoint, 完整 rally(含結束標記)")
p(f"test_new.csv  : {te.rally_uid.nunique():>5} rallies, {len(te):>6} rows, {te.match.nunique()} matches  -> 無 serverGetPoint, 只給 rally 前段(prefix)")
p(f"train2.csv    : {tr2.rally_uid.nunique():>5} rallies, {len(tr2):>6} rows, {tr2.match.nunique()} matches  -> = 舊版 test, 有 serverGetPoint(洩漏)")
p(f"sample_sub    : {sub.rally_uid.nunique():>5} rallies (= 要交的答案數, 完全等於 test_new)")

p("\n############ 它們的 match(場次)有沒有重疊 ############")
p("train 的 match ∩ test_new 的 match =", sorted(set(tr.match)&set(te.match)), " <- 空的! train 跟 test 是【完全不同的比賽/球員】")
p("train2 的 rally ⊆ test_new 的 rally ?", set(tr2.rally_uid) <= set(te.rally_uid), " <- train2 是 test_new 的【子集】")
p("test_new 比 train2 多出的 rally 數 =", len(set(te.rally_uid)-set(tr2.rally_uid)), "(就是新加的 match 340~363)")

p("\n############ 拿同一個 rally(uid=15194)三邊對照 ############")
cols = ["rally_uid","match","strikeNumber","strikeId","actionId","pointId","serverGetPoint"]
p("\n--- train2.csv 裡的 15194(有 serverGetPoint)---")
p(tr2[tr2.rally_uid==15194][cols].to_string(index=False))
p("\n--- test_new.csv 裡的 15194(沒有 serverGetPoint 這欄)---")
cols2 = [c for c in cols if c!="serverGetPoint"]
p(te[te.rally_uid==15194][cols2].to_string(index=False))
p("\n--- 你要交的答案(sample_submission)15194 這行要填什麼 ---")
p(sub[sub.rally_uid==15194].to_string(index=False))
p(">> 注意:這個 rally 給了第 1~4 拍,你要預測【第 5 拍】的 actionId 與 pointId,")
p(">> 以及整個 rally 的 serverGetPoint。第 5 拍的真值【三個檔案都沒有】,只有主辦方知道。")
p(">> 但 serverGetPoint 的真值,train2 偷偷給了你(=", int(tr2[tr2.rally_uid==15194].serverGetPoint.iloc[0]), ")。")

p("\n############ train rally 為什麼比 test 長很多 ############")
trl = tr.groupby("rally_uid").strikeNumber.max()
tel = te.groupby("rally_uid").strikeNumber.max()
p(f"train 每 rally 拍數: 中位數 {trl.median():.0f}, 平均 {trl.mean():.2f}  (完整打完一分)")
p(f"test  每 rally 拍數: 中位數 {tel.median():.0f}, 平均 {tel.mean():.2f}  (只截前段, 而且常常只給發球那 1 拍)")

open("/tmp/explain.txt","w").write("\n".join(out))
print("\n".join(out))
