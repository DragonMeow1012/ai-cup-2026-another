"""比較 GBDT 訓練切點 k 的分布 vs test 真實 prefix 長度分布。
若訓練偏長、test 偏短 -> 對短切點加權可對齊。寫 /tmp/kdist.txt(乾淨)。"""
import sys, os
sys.path.insert(0, "/mnt/wdc4tb/users/jamessu/_yokai_home/2026_AICUP")
os.chdir("/mnt/wdc4tb/users/jamessu/_yokai_home/2026_AICUP")
import numpy as np, collections
from src import honesteval as H, features as F

tr, te = H.load_data()
# test 真實 prefix 長度
tlen = te.groupby("rally_uid").strikeNumber.max().values
tc = collections.Counter(tlen.tolist()); tn = len(tlen)
# 訓練切點 k 分布(build_train_xy 對每 rally k=1..kmax 各一列)
arr = [F.rally_to_arrays(g) for _, g in tr.groupby("rally_uid")]
arr = [a for a in arr if a["n_real"] >= 1]
ks = []
for a in arr:
    R = a["n_real"]
    kmax = R if a["has_term"] else R - 1
    ks.extend(range(1, kmax + 1))
kc = collections.Counter(ks); kn = len(ks)

out = ["k | train% | test%"]
for k in range(1, 9):
    out.append(f"{k} | {100*kc.get(k,0)/kn:5.1f} | {100*tc.get(k,0)/tn:5.1f}")
out.append(f"train mean_k={np.mean(ks):.2f} median={int(np.median(ks))}")
out.append(f"test  mean_k={tlen.mean():.2f} median={int(np.median(tlen))}")
# test prefix pmf normalized over k=1..max for reweight design
out.append("test_pmf(k=1..6)=" + ",".join(f"{tc.get(k,0)/tn:.3f}" for k in range(1, 7)))
out.append("train_pmf(k=1..6)=" + ",".join(f"{kc.get(k,0)/kn:.3f}" for k in range(1, 7)))
with open("/tmp/kdist.txt", "w") as f:
    f.write(" || ".join(out) + "\n")
