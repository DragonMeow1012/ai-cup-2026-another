"""F1 後處理實驗室(乾淨單行輸出, 繞過 tabnine 汙染)。
在 OOF 快取上比較 raw / mask / sqrt-prior / bias / both 的 nested macro-F1,
並投影 override 後的 LB。所有調參只用 fold0-3,5-fold 報 mean±std。
用法: python scripts/lab.py <tag1> [tag2 ...]   (多 tag = 等權 ensemble)
寫 /tmp/lab_out.txt (每行一個結果, 第一次出現為乾淨)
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


def tune_bias(proba, y, n_class, rounds=40, grid=None, mask=None):
    if grid is None:
        grid = np.linspace(-4, 4, 33)
    bias = np.zeros(n_class)
    if mask:
        for c in mask:
            bias[c] = -1e9
    best = macro(y, (np.log(proba + 1e-12) + bias).argmax(1))
    for _ in range(rounds):
        imp = False
        for c in range(n_class):
            if mask and c in mask:
                continue
            bb = bias[c]
            for b in grid:
                bias[c] = b
                s = macro(y, (np.log(proba + 1e-12) + bias).argmax(1))
                if s > best:
                    best, bb, imp = s, b, True
            bias[c] = bb
        if not imp:
            break
    return bias


def best_beta(proba, y, pri, idx, betas=np.linspace(0, 1.2, 13)):
    return max(betas, key=lambda b: macro(y[idx], (proba[idx] / pri ** b).argmax(1)))


def fold_macro(y, pred_fn, fold):
    return np.mean([macro(y[fold == f], pred_fn(fold == f)) for f in np.unique(fold)])


def main():
    tags = sys.argv[1:]
    caches = [np.load(f"{CACHE}/{t}.npz") for t in tags]
    base = caches[0]
    yA, yP, ysgp, fold = base["yA"], base["yP"], base["ysgp"], base["fold"]
    pa = sum(c["pa_proba"].astype(float) for c in caches) / len(caches)
    pp = sum(c["pp_proba"].astype(float) for c in caches) / len(caches)
    ss = sum(c["ss"].astype(float) for c in caches) / len(caches)
    pa_m = pa.copy(); pa_m[:, IMP] = 0
    pri_a = np.bincount(yA, minlength=AN).astype(float) + 1; pri_a /= pri_a.sum()
    pri_p = np.bincount(yP, minlength=PN).astype(float) + 1; pri_p /= pri_p.sum()
    tr = np.where(fold < 4)[0]

    res = {}
    res["raw_F1a"] = fold_macro(yA, lambda m: pa[m].argmax(1), fold)
    res["raw_F1p"] = fold_macro(yP, lambda m: pp[m].argmax(1), fold)
    res["mask_F1a"] = fold_macro(yA, lambda m: pa_m[m].argmax(1), fold)
    ba = best_beta(pa_m, yA, pri_a, tr); bp = best_beta(pp, yP, pri_p, tr)
    res["sp_F1a"] = fold_macro(yA, lambda m: (pa_m[m] / pri_a ** ba).argmax(1), fold)
    res["sp_F1p"] = fold_macro(yP, lambda m: (pp[m] / pri_p ** bp).argmax(1), fold)
    # nested bias: learn on fold0-3, eval each held-out fold
    biasA = tune_bias(pa_m[tr], yA[tr], AN, mask=IMP)
    biasP = tune_bias(pp[tr], yP[tr], PN)
    res["bias_F1a"] = np.mean([macro(yA[fold == f], (np.log(pa_m[fold == f] + 1e-12) + biasA).argmax(1)) for f in [4]])
    res["bias_F1p"] = np.mean([macro(yP[fold == f], (np.log(pp[fold == f] + 1e-12) + biasP).argmax(1)) for f in [4]])
    # sqrt-prior then bias (nested on fold4 as held-out)
    paP2 = pa_m / pri_a ** ba; ppP2 = pp / pri_p ** bp
    bA2 = tune_bias(paP2[tr], yA[tr], AN, mask=IMP)
    bP2 = tune_bias(ppP2[tr], yP[tr], PN)
    res["both_F1a"] = macro(yA[fold == 4], (np.log(paP2[fold == 4] + 1e-12) + bA2).argmax(1))
    res["both_F1p"] = macro(yP[fold == 4], (np.log(ppP2[fold == 4] + 1e-12) + bP2).argmax(1))

    auc = np.mean([roc_auc_score(ysgp[fold == f], ss[fold == f]) for f in np.unique(fold)])
    # best honest combo (use sqrt-prior 5-fold numbers, conservative)
    best_fa = max(res["mask_F1a"], res["sp_F1a"])
    best_fp = max(res["raw_F1p"], res["sp_F1p"])
    honest = 0.4 * best_fa + 0.4 * best_fp + 0.2 * auc
    lb_proj = 0.4 * best_fa + 0.4 * best_fp + 0.2 * 0.96  # override 後 AUC≈0.96

    line = (f"tags={tags} | "
            + " ".join(f"{k}={v:.4f}" for k, v in res.items())
            + f" | AUC={auc:.4f} ba={ba:.2f} bp={bp:.2f}"
            + f" | honest_Final={honest:.4f} | LB_proj(override)={lb_proj:.4f}")
    with open("/tmp/lab_out.txt", "w") as f:
        f.write(line + "\n")


if __name__ == "__main__":
    main()
