"""乾淨讀取 OOF 快取摘要(直接 load npz,用 file.write 寫短結果,繞過 tabnine 汙染)。
用法: python scripts/summ.py <tag1> [tag2 ...]  -> 寫 /tmp/summ_out.txt
"""
import sys, os
sys.path.insert(0, "/mnt/wdc4tb/users/jamessu/_yokai_home/2026_AICUP")
os.chdir("/mnt/wdc4tb/users/jamessu/_yokai_home/2026_AICUP")
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

CACHE = "experiments/oof_cache"
out = []
for tag in sys.argv[1:]:
    d = np.load(f"{CACHE}/{tag}.npz")
    fold, yA, yP, ysgp = d["fold"], d["yA"], d["yP"], d["ysgp"]
    pa, pp, ss = d["pa_proba"], d["pp_proba"], d["ss"]
    fa = [f1_score(yA[fold == f], pa[fold == f].argmax(1), average="macro") for f in np.unique(fold)]
    fp = [f1_score(yP[fold == f], pp[fold == f].argmax(1), average="macro") for f in np.unique(fold)]
    au = [roc_auc_score(ysgp[fold == f], ss[fold == f]) for f in np.unique(fold)]
    fin = [0.4*a+0.4*b+0.2*c for a, b, c in zip(fa, fp, au)]
    out.append(f"[{tag}] n={len(yA)}")
    out.append(f"  F1a={np.mean(fa):.4f}+/-{np.std(fa):.4f}")
    out.append(f"  F1p={np.mean(fp):.4f}+/-{np.std(fp):.4f}")
    out.append(f"  AUC={np.mean(au):.4f}+/-{np.std(au):.4f}")
    out.append(f"  Final={np.mean(fin):.4f}+/-{np.std(fin):.4f}")

with open("/tmp/summ_out.txt", "w") as f:
    f.write(" | ".join(x.strip() for x in out) + "\n")
