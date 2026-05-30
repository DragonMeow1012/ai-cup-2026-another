"""Ensemble + 後處理(prior-power + action mask)組合搜尋。
beta 用 nested(fold0-3 選、全 5-fold 評 mean)避免過擬合。"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

CACHE = "experiments/oof_cache/"
IMP = [15, 16, 17, 18]


def load(t):
    return np.load(CACHE + t + ".npz")


def main():
    base = load("gbdt_base")
    yA, yP, ysgp, fold = base["yA"], base["yP"], base["ysgp"], base["fold"]
    pri_a = np.bincount(yA, minlength=19).astype(float) + 1; pri_a /= pri_a.sum()
    pri_p = np.bincount(yP, minlength=10).astype(float) + 1; pri_p /= pri_p.sum()

    import glob
    tags = [os.path.basename(p)[:-4] for p in glob.glob(CACHE + "*.npz")]
    caches = {}
    for t in tags:
        c = load(t)
        if np.array_equal(c["uid"], base["uid"]):
            caches[t] = c
        else:
            print(f"[skip {t}] uid 不對齊")
    print(f"可用 cache: {list(caches.keys())}")

    def ens(keys, which):
        return sum(caches[k][which].astype(float) for k in keys) / len(keys)

    def best_beta(proba, y, pri, betas=np.linspace(0, 1.0, 11)):
        tr = fold < 4
        return max(betas, key=lambda b: f1_score(y[tr], (proba[tr] / pri ** b).argmax(1), average="macro"))

    def score(keys):
        pa = ens(keys, "pa_proba").copy(); pa[:, IMP] = 0
        pp = ens(keys, "pp_proba")
        ba = best_beta(pa, yA, pri_a); bp = best_beta(pp, yP, pri_p)
        fa = np.mean([f1_score(yA[fold == f], (pa[fold == f] / pri_a ** ba).argmax(1), average="macro") for f in range(5)])
        fp = np.mean([f1_score(yP[fold == f], (pp[fold == f] / pri_p ** bp).argmax(1), average="macro") for f in range(5)])
        au = np.mean([roc_auc_score(ysgp[fold == f], ens(keys, "ss")[fold == f]) for f in range(5)])
        return fa, fp, au, ba, bp

    gbdt_like = [t for t in caches if t.startswith("gbdt") or t.startswith("cat") or t.startswith("xgb")]
    combos = [["gbdt_base"]]
    if "lstm" in caches:
        combos.append(["gbdt_base", "lstm"])
    combos.append(gbdt_like)
    if "lstm" in caches:
        combos.append(gbdt_like + ["lstm"])

    print("\n=== combo 搜尋 (beta nested, 5-fold mean) ===")
    best = None
    for ks in combos:
        if not ks:
            continue
        fa, fp, au, ba, bp = score(ks)
        honest = 0.4 * fa + 0.4 * fp + 0.2 * au
        proj = 0.4 * fa + 0.4 * fp + 0.2 * 0.96
        tag = "+".join(k.replace("gbdt_", "g.").replace("_base", "") for k in ks)
        print(f"  [{tag:34s}] ba={ba:.1f} bp={bp:.1f} F1a={fa:.4f} F1p={fp:.4f} AUC={au:.3f} honest={honest:.4f} proj={proj:.4f}")
        if best is None or honest > best[0]:
            best = (honest, ks, proj)
    print(f"\n>>> 最佳 honest={best[0]:.4f} combo={best[1]} proj(override)={best[2]:.4f}")


if __name__ == "__main__":
    main()
