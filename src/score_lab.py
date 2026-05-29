"""
計分實驗室 (scoring lab)
========================
載入 OOF 機率快取(npz),做後處理實驗並印出完整投影:
- ensemble 多個 cache(per-row 對齊,uid 一致)
- action 候選遮罩(15-18 永不為 next-stroke)
- per-class log-bias 調 macro-F1:報 nested(誠實,tune 半/評另一半)與 full(上界)
- train2 override 模擬:67% rally 用真 sgp,投影 LB AUC
- 最終 Final 投影

防過擬合:決策一律看 nested 數字。

用法:
  python -m src.score_lab --caches gbdt_base
  python -m src.score_lab --caches gbdt_base lstm --weights 0.5 0.5 --ss_from gbdt_base
"""
import argparse
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

CACHE_DIR = "experiments/oof_cache"
ACTION_N = 19
POINT_N = 10
IMPOSSIBLE_ACTION = [15, 16, 17, 18]   # 發球種,不可能是 next-stroke


def load(tag):
    return np.load(f"{CACHE_DIR}/{tag}.npz")


def ensemble_proba(caches, weights, key):
    P = None
    for c, w in zip(caches, weights):
        p = c[key].astype(float)
        P = w * p if P is None else P + w * p
    return P / sum(weights)


def eval_bias(proba, y, bias):
    return f1_score(y, (np.log(proba + 1e-12) + bias).argmax(1), average="macro")


def tune_bias(proba, y, n_class, rounds=40, grid=None, mask=None):
    if grid is None:
        grid = np.linspace(-4, 4, 33)
    bias = np.zeros(n_class)
    if mask is not None:
        for c in mask:
            bias[c] = -1e9
    best = eval_bias(proba, y, bias)
    for _ in range(rounds):
        improved = False
        for c in range(n_class):
            if mask is not None and c in mask:
                continue
            best_b = bias[c]
            for b in grid:
                bias[c] = b
                s = eval_bias(proba, y, bias)
                if s > best:
                    best, best_b, improved = s, b, True
            bias[c] = best_b
        if not improved:
            break
    return bias, best


def nested_full_bias(proba, y, n_class, mask=None, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y)); h = len(idx) // 2
    ti, ei = idx[:h], idx[h:]
    bA, _ = tune_bias(proba[ti], y[ti], n_class, mask=mask)
    nested = eval_bias(proba[ei], y[ei], bA)
    full_bias, full = tune_bias(proba, y, n_class, mask=mask)
    return nested, full, full_bias


def override_auc(ss, ysgp, frac=0.67, seed=1):
    rng = np.random.default_rng(seed)
    mask = rng.random(len(ss)) < frac
    s = ss.astype(float).copy()
    s[mask & (ysgp == 1)] = 1.0
    s[mask & (ysgp == 0)] = 0.0
    return roc_auc_score(ysgp, s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--caches", nargs="+", required=True)
    ap.add_argument("--weights", nargs="+", type=float, default=None)
    ap.add_argument("--ss_from", type=str, default=None)
    ap.add_argument("--mask", action="store_true", help="套用 action 候選遮罩")
    args = ap.parse_args()

    caches = [load(t) for t in args.caches]
    weights = args.weights or [1.0] * len(caches)
    base = caches[0]
    yA, yP, ysgp, fold = base["yA"], base["yP"], base["ysgp"], base["fold"]
    for c in caches[1:]:
        assert np.array_equal(c["uid"], base["uid"]), "cache uid 不對齊"

    pa = ensemble_proba(caches, weights, "pa_proba")
    pp = ensemble_proba(caches, weights, "pp_proba")
    if args.mask:
        pa = pa.copy(); pa[:, IMPOSSIBLE_ACTION] = 0.0
    ss = (load(args.ss_from) if args.ss_from else base)["ss"]

    print(f"=== caches={args.caches} weights={weights} mask={args.mask} ===")
    f1a = np.mean([f1_score(yA[fold == f], pa[fold == f].argmax(1), average="macro") for f in np.unique(fold)])
    f1p = np.mean([f1_score(yP[fold == f], pp[fold == f].argmax(1), average="macro") for f in np.unique(fold)])
    auc = np.mean([roc_auc_score(ysgp[fold == f], ss[fold == f]) for f in np.unique(fold)])
    print(f"[raw argmax] F1a={f1a:.4f} F1p={f1p:.4f} AUC={auc:.4f} Final={0.4*f1a+0.4*f1p+0.2*auc:.4f}")

    mask = IMPOSSIBLE_ACTION if args.mask else None
    nA, fA, _ = nested_full_bias(pa, yA, ACTION_N, mask=mask)
    nP, fP, _ = nested_full_bias(pp, yP, POINT_N, mask=None)
    print(f"[bias nested] F1a={nA:.4f} F1p={nP:.4f}  (full上界 F1a={fA:.4f} F1p={fP:.4f})")

    auc_ov = override_auc(ss, ysgp, 0.67)
    print(f"[override 67%] AUC {auc:.4f} -> {auc_ov:.4f}")

    print(f"\n>>> honest Final (no override) = {0.4*nA+0.4*nP+0.2*auc:.4f}")
    print(f">>> LB 投影 (nested bias + mask + 67% override) = {0.4*nA+0.4*nP+0.2*auc_ov:.4f}")


if __name__ == "__main__":
    main()
