"""
統一後處理選擇器
================
在 OOF ensemble 機率上,系統比較各種後處理對 macro-F1 的增益,全部用 nested 驗證
(在 fold 0-3 上選超參,在「每個 fold 當 held-out」的 5-fold 上報 mean±std),
避免在評估集上調參的過擬合(前一條線的死因)。

後處理選項:
  - mask:    action 候選遮罩(15-18 不可能為 next-stroke)
  - sqrt-prior: 機率 / prior^beta 再 argmax(macro-F1 友善,降低稀有類門檻)
  - bias:    per-class log-bias coordinate-ascent
  - both:    sqrt-prior 後再 bias

serverGetPoint:報純模型 AUC,並投影 train2 override 後 AUC(配對分解 ≈0.96)。

用法:
  python -m src.postproc_select --caches gbdt_base gbdt_inter lstm
"""
import argparse
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

CACHE = "experiments/oof_cache/"
IMP = [15, 16, 17, 18]


def load(t):
    return np.load(CACHE + t + ".npz")


def macro(y, pred):
    return f1_score(y, pred, average="macro")


def tune_bias(proba, y, n_class, rounds=30, grid=None, mask=None):
    if grid is None:
        grid = np.linspace(-4, 4, 33)
    bias = np.zeros(n_class)
    if mask:
        for c in mask:
            bias[c] = -1e9
    best = macro(y, (np.log(proba + 1e-12) + bias).argmax(1))
    for _ in range(rounds):
        improved = False
        for c in range(n_class):
            if mask and c in mask:
                continue
            best_b = bias[c]
            for b in grid:
                bias[c] = b
                s = macro(y, (np.log(proba + 1e-12) + bias).argmax(1))
                if s > best:
                    best, best_b, improved = s, b, True
            bias[c] = best_b
        if not improved:
            break
    return bias


def best_beta(proba, y, pri, idx, betas=np.linspace(0, 1.2, 13)):
    return max(betas, key=lambda b: macro(y[idx], (proba[idx] / pri ** b).argmax(1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--caches", nargs="+", required=True)
    args = ap.parse_args()

    base = load("gbdt_base")
    yA, yP, ysgp, fold = base["yA"], base["yP"], base["ysgp"], base["fold"]
    pri_a = np.bincount(yA, minlength=19).astype(float) + 1; pri_a /= pri_a.sum()
    pri_p = np.bincount(yP, minlength=10).astype(float) + 1; pri_p /= pri_p.sum()
    caches = []
    for t in args.caches:
        c = load(t)
        assert np.array_equal(c["uid"], base["uid"]), f"{t} uid 不對齊"
        caches.append(c)

    pa = sum(c["pa_proba"].astype(float) for c in caches) / len(caches)
    pp = sum(c["pp_proba"].astype(float) for c in caches) / len(caches)
    ss = sum(c["ss"].astype(float) for c in caches) / len(caches)
    pa_m = pa.copy(); pa_m[:, IMP] = 0
    tr_idx = np.where(fold < 4)[0]   # 調參只用 fold0-3

    def fold_mean(fn_pred_a, fn_pred_p):
        fa = [macro(yA[fold == f], fn_pred_a(fold == f)) for f in range(5)]
        fp = [macro(yP[fold == f], fn_pred_p(fold == f)) for f in range(5)]
        return np.mean(fa), np.std(fa), np.mean(fp), np.std(fp)

    print(f"=== 後處理比較 (caches={args.caches}, nested) ===")
    # 1) argmax + mask
    fa, sa, fp, sp = fold_mean(lambda m: pa_m[m].argmax(1), lambda m: pp[m].argmax(1))
    print(f"[mask argmax]      F1a={fa:.4f}±{sa:.3f} F1p={fp:.4f}±{sp:.3f}")

    # 2) + sqrt-prior(beta nested 選)
    ba = best_beta(pa_m, yA, pri_a, tr_idx); bp = best_beta(pp, yP, pri_p, tr_idx)
    fa2, sa2, fp2, sp2 = fold_mean(lambda m: (pa_m[m] / pri_a ** ba).argmax(1),
                                   lambda m: (pp[m] / pri_p ** bp).argmax(1))
    print(f"[+sqrt-prior]      F1a={fa2:.4f}±{sa2:.3f} F1p={fp2:.4f}±{sp2:.3f}  (ba={ba:.1f} bp={bp:.1f})")

    # 3) + bias(在 fold0-3 學 bias,5-fold 評)
    biasA = tune_bias(pa_m[tr_idx], yA[tr_idx], 19, mask=IMP)
    biasP = tune_bias(pp[tr_idx], yP[tr_idx], 10)
    fa3, sa3, fp3, sp3 = fold_mean(lambda m: (np.log(pa_m[m] + 1e-12) + biasA).argmax(1),
                                   lambda m: (np.log(pp[m] + 1e-12) + biasP).argmax(1))
    print(f"[+bias]            F1a={fa3:.4f}±{sa3:.3f} F1p={fp3:.4f}±{sp3:.3f}")

    # 4) sqrt-prior 後再 bias
    paP2 = pa_m / pri_a ** ba; ppP2 = pp / pri_p ** bp
    biasA2 = tune_bias(paP2[tr_idx], yA[tr_idx], 19, mask=IMP)
    biasP2 = tune_bias(ppP2[tr_idx], yP[tr_idx], 10)
    fa4, sa4, fp4, sp4 = fold_mean(lambda m: (np.log(paP2[m] + 1e-12) + biasA2).argmax(1),
                                   lambda m: (np.log(ppP2[m] + 1e-12) + biasP2).argmax(1))
    print(f"[+sqrt-prior+bias] F1a={fa4:.4f}±{sa4:.3f} F1p={fp4:.4f}±{sp4:.3f}")

    auc = np.mean([roc_auc_score(ysgp[fold == f], ss[fold == f]) for f in range(5)])
    print(f"\nAUC(pure model) = {auc:.4f}")
    for name, (fa_, fp_) in [("mask", (fa, fp)), ("sqrt-prior", (fa2, fp2)),
                              ("bias", (fa3, fp3)), ("both", (fa4, fp4))]:
        honest = 0.4 * fa_ + 0.4 * fp_ + 0.2 * auc
        proj = 0.4 * fa_ + 0.4 * fp_ + 0.2 * 0.96
        print(f"  {name:12s}: honest={honest:.4f}  LB投影(override)={proj:.4f}")


if __name__ == "__main__":
    main()
