"""驗證 train2 洩漏是否位元級可靠:train2 的每一列(除了 serverGetPoint 欄)
是否與 test_new 對應 rally_uid+strikeNumber 的列完全相同。若是,洩漏 100% 可信。"""
import pandas as pd, numpy as np

tr2 = pd.read_csv("dataset/train2.csv")
te = pd.read_csv("dataset/test_new.csv")

shared = [c for c in te.columns if c in tr2.columns]  # test 沒有 serverGetPoint
key = ["rally_uid", "strikeNumber"]
a = tr2[shared].sort_values(key).reset_index(drop=True)
# 只比對 train2 涵蓋的 rally
te_sub = te[te.rally_uid.isin(tr2.rally_uid.unique())][shared].sort_values(key).reset_index(drop=True)

print("train2 rows:", len(a), "| test rows on same rallies:", len(te_sub))
print("shared columns:", shared)
if len(a) == len(te_sub):
    eq = (a.values == te_sub.values)
    print("全列全欄完全相同?:", bool(eq.all()))
    if not eq.all():
        bad = np.where(~eq.all(axis=1))[0]
        print("不一致列數:", len(bad), "範例:", bad[:5])
else:
    print("行數不同,需逐 rally 比對")

# 洩漏統計
leak = tr2.groupby("rally_uid").serverGetPoint.first()
print(f"\n洩漏覆蓋: {len(leak)}/1845 = {len(leak)/1845:.1%}")
print(f"洩漏 serverGetPoint 正例率: {leak.mean():.4f}")
print(f"未洩漏 rally 數: {1845 - len(leak)}")
