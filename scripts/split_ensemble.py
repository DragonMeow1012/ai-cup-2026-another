"""分頭 ensemble:action 與 point 各用不同的 cache 子集。
測「action=base族, point=te族」是否優於統一 ensemble。nested postproc。
寫 /tmp/split_out.txt(逐行)。
用法: python scripts/split_ensemble.py
"""
import sys, os
sys.path.insert(0, "/mnt/wdc4tb/users/jamessu/_yokai_home/2026_AICUP")
os.chdir("/mnt/wdc4tb/users/jamessu/_yokai_home/2026_AICUP")
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

CACHE = "experiments/oof_cache"
IMP = [15, 16, 17, 18]
AN, PN = 19, 10


def macro(y, p):
    return f1_score(y, p, average="macro")


def load(t):
    return np.load(f"{CACHE}/{t}.npz")


def best_beta_5fold(proba, y, pri, fold, NC):
    tr = np.where(fold < 4)[0]
    if NC == AN:
        proba = proba.copy(); proba[:, IMP] = 0
    b = max(np.linspace(0, 1.2, 13), key=lambda bb: macro(y[tr], (proba[tr] / pri ** bb).argmax(1)))
    f5 = [macro(y[fold == f], (proba[fold == f] / pri ** b).argmax(1)) for f in range(5)]
    return b, np.mean(f5), np.std(f5)


def ens_pa(tags):
    cs = [load(t) for t in tags]
    return sum(c["pa_proba"].astype(float) for c in cs) / len(cs)


def ens_pp(tags):
    cs = [load(t) for t in tags]
    return sum(c["pp_proba"].astype(float) for c in cs) / len(cs)


base = load("gbdt_base")
yA, yP, ysgp, fold = base["yA"], base["yP"], base["ysgp"], base["fold"]
pri_a = np.bincount(yA, minlength=AN).astype(float) + 1; pri_a /= pri_a.sum()
pri_p = np.bincount(yP, minlength=PN).astype(float) + 1; pri_p /= pri_p.sum()
ss = sum(load(t)["ss"].astype(float) for t in ["gbdt_base", "xgb_base", "cat_base"]) / 3
auc = np.mean([roc_auc_score(ysgp[fold == f], ss[fold == f]) for f in range(5)])

lines = []
configs = {
    "unified_3way":      (["gbdt_base", "xgb_base", "cat_base"], ["gbdt_base", "xgb_base", "cat_base"]),
    "action=base3 point=te+xgb+cat": (["gbdt_base", "xgb_base", "cat_base"], ["gbdt_te", "xgb_base", "cat_base"]),
    "action=base3 point=base+te+xgb+cat": (["gbdt_base", "xgb_base", "cat_base"], ["gbdt_base", "gbdt_te", "xgb_base", "cat_base"]),
    "action=base+xgb point=te+xgb+cat": (["gbdt_base", "xgb_base"], ["gbdt_te", "xgb_base", "cat_base"]),
}
for name, (atags, ptags) in configs.items():
    pa = ens_pa(atags); pp = ens_pp(ptags)
    ba, fa, sa = best_beta_5fold(pa, yA, pri_a, fold, AN)
    bp, fp, sp = best_beta_5fold(pp, yP, pri_p, fold, PN)
    honest = 0.4 * fa + 0.4 * fp + 0.2 * auc
    lb = 0.4 * fa + 0.4 * fp + 0.2 * 0.96
    lines.append(f"{name}: F1a={fa:.4f} F1p={fp:.4f} honest={honest:.4f} LBproj={lb:.4f}")
    with open("/tmp/split_out.txt", "w") as f:
        f.write("\n".join(lines) + "\n")
