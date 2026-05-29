import pandas as pd, numpy as np

tr  = pd.read_csv("dataset/train.csv")
tr2 = pd.read_csv("dataset/train2.csv")
te  = pd.read_csv("dataset/test_new.csv")
sub = pd.read_csv("dataset/sample_submission_filled.csv")

print("=== shapes ===")
print("train ", tr.shape, "rallies", tr.rally_uid.nunique())
print("train2", tr2.shape, "rallies", tr2.rally_uid.nunique())
print("test  ", te.shape, "rallies", te.rally_uid.nunique())
print("sub   ", sub.shape, "rallies", sub.rally_uid.nunique())

print("\n=== columns ===")
print("train :", list(tr.columns))
print("train2:", list(tr2.columns))
print("test  :", list(te.columns))

s_tr, s_tr2, s_te, s_sub = set(tr.rally_uid), set(tr2.rally_uid), set(te.rally_uid), set(sub.rally_uid)
print("\n=== rally_uid overlap ===")
print("train ∩ test :", len(s_tr & s_te))
print("train2 ∩ test:", len(s_tr2 & s_te), "| train2 ⊆ test?:", s_tr2 <= s_te)
print("sub == test? :", s_sub == s_te, "| sub ⊆ test?:", s_sub <= s_te)
print("sub ∩ train2 :", len(s_sub & s_tr2))
print("train ∩ train2:", len(s_tr & s_tr2))

print("\n=== match coverage ===")
print("train matches :", sorted(tr.match.unique()))
print("train2 matches:", sorted(tr2.match.unique()))
print("test matches  :", sorted(te.match.unique()))
print("train∩test matches:", sorted(set(tr.match)&set(te.match)))

print("\n=== strikes per rally ===")
for name,d in [("train",tr),("train2",tr2),("test",te)]:
    spr = d.groupby("rally_uid").size()
    print(f"{name}: min={spr.min()} max={spr.max()} mean={spr.mean():.2f} median={spr.median()}")

print("\n=== test strikeNumber: last (max) per rally distribution ===")
lastn = te.groupby("rally_uid").strikeNumber.max()
print(lastn.value_counts().sort_index().head(20))
print("test max strikeNumber overall:", te.strikeNumber.max())

print("\n=== train strikeNumber: max per rally (full rally length) ===")
tr_last = tr.groupby("rally_uid").strikeNumber.max()
print(tr_last.value_counts().sort_index().head(20))
print("train max strikeNumber overall:", tr.strikeNumber.max())

print("\n=== compare same rally_uid in train2 vs test (is test a prefix/superset?) ===")
common = sorted(s_tr2 & s_te)
print("n common uids:", len(common))
for u in common[:6]:
    a = tr2[tr2.rally_uid==u].sort_values("strikeNumber")
    b = te[te.rally_uid==u].sort_values("strikeNumber")
    print(f"uid {u}: train2 strikeNum={list(a.strikeNumber)} | test strikeNum={list(b.strikeNumber)}")
