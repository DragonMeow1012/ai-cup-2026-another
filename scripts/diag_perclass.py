"""診斷 macro-F1 在哪些類別流失(per-class precision/recall/F1/support)。
寫 /tmp/perclass.txt(乾淨)。"""
import sys, os
sys.path.insert(0, "/mnt/wdc4tb/users/jamessu/_yokai_home/2026_AICUP")
os.chdir("/mnt/wdc4tb/users/jamessu/_yokai_home/2026_AICUP")
import numpy as np
from sklearn.metrics import f1_score, precision_recall_fscore_support

d = np.load("experiments/oof_cache/gbdt_base.npz")
yA, yP, fold = d["yA"], d["yP"], d["fold"]
pa, pp = d["pa_proba"].astype(float), d["pp_proba"].astype(float)
pa[:, [15, 16, 17, 18]] = 0
pri_a = np.bincount(yA, minlength=19).astype(float) + 1; pri_a /= pri_a.sum()
pri_p = np.bincount(yP, minlength=10).astype(float) + 1; pri_p /= pri_p.sum()

out = []
for name, proba, y, pri, beta, NC in [("ACTION", pa, yA, pri_a, 0.4, 19),
                                       ("POINT", pp, yP, pri_p, 0.6, 10)]:
    pred_raw = proba.argmax(1)
    pred_sp = (proba / pri ** beta).argmax(1)
    out.append(f"=== {name} (raw vs sqrt-prior beta={beta}) ===")
    out.append(f"macro-F1 raw={f1_score(y,pred_raw,average='macro'):.4f}  sp={f1_score(y,pred_sp,average='macro'):.4f}")
    for tag, pred in [("raw", pred_raw), ("sp", pred_sp)]:
        p, r, f, s = precision_recall_fscore_support(y, pred, labels=list(range(NC)), zero_division=0)
        out.append(f"  [{tag}] per-class F1: " + " ".join(f"{c}:{f[c]:.2f}(n{int(s[c])})" for c in range(NC)))
    # how often each predicted
    out.append(f"  true support: " + " ".join(f"{c}:{int((y==c).sum())}" for c in range(NC)))
    out.append(f"  sp predicts:  " + " ".join(f"{c}:{int((pred_sp==c).sum())}" for c in range(NC)))

with open("/tmp/perclass.txt", "w") as f:
    f.write("\n".join(out) + "\n")
