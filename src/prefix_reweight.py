"""
優化:prefix-length 重加權(對齊 test 短 prefix 分布)
=====================================================
診斷(scripts/diag_kdist.py):test prefix 偏短(k=1,2 佔 53%),train 切點偏長
(k=1,2 佔 34%)。GBDT 對每切點建一列 → 隱含均勻看待所有 k,但 test 實際多為短 prefix。
對策:訓練時對切點 k 的樣本加權 w(k) = test_pmf(k) / train_pmf(k),讓模型把優化
重心放在它真正會面對的短 prefix 上(importance weighting,對齊已知 test 邊際,不過擬合)。

可開關:reweight=False → 全 1 權重(fall back 原行為)。
建 OOF 快取與 src/experiment 相同格式,供 lab.py 比較。

用法:
  python -m src.prefix_reweight --tag gbdt_rw --backend lgbm
  python -m src.prefix_reweight --tag gbdt_rw_cap --cap 3.0
"""
import argparse
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

from src import honesteval as H
from src import features as F
from src import gbdt as G

CACHE = "experiments/oof_cache"
AN, PN = 19, 10


def test_k_pmf(te):
    tlen = te.groupby("rally_uid").strikeNumber.max().values
    vals, cnts = np.unique(tlen, return_counts=True)
    return dict(zip(vals.astype(int), cnts / cnts.sum()))


def build_xy_with_k(tr_arr):
    """同 build_train_xy,但額外回傳每列的切點 k(用於加權)。"""
    rows, yA, yP, kk = [], [], [], []
    for a in tr_arr:
        R = a["n_real"]
        if R < 1:
            continue
        kmax = R if a["has_term"] else R - 1
        for k in range(1, kmax + 1):
            rows.append(F.make_features(a, k))
            yA.append(int(a["actionId"][k])); yP.append(int(a["pointId"][k])); kk.append(k)
    return pd.DataFrame(rows), np.array(yA), np.array(yP), np.array(kk)


def make_weights(kk, te_pmf, cap):
    """w(k)=test_pmf(k)/train_pmf(k),正規化均值=1,並 clip 到 [1/cap, cap]。"""
    vals, cnts = np.unique(kk, return_counts=True)
    train_pmf = dict(zip(vals, cnts / cnts.sum()))
    w = np.array([te_pmf.get(int(k), 1e-4) / max(train_pmf[int(k)], 1e-9) for k in kk])
    w = w / w.mean()
    w = np.clip(w, 1.0 / cap, cap)
    return w / w.mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--backend", default="lgbm")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n_estimators", type=int, default=300)
    ap.add_argument("--cap", type=float, default=3.0, help="權重 clip 上限(防極端)")
    ap.add_argument("--no_reweight", action="store_true")
    args = ap.parse_args()

    tr_raw, te_raw = H.load_data()
    ks_pmf = test_k_pmf(te_raw)
    pmf_ev, probs_ev = H.test_prefix_pmf(te_raw)
    sample_arr = F.rally_to_arrays(tr_raw[tr_raw.rally_uid == tr_raw.rally_uid.iloc[0]])
    fc = G.feature_cols_from(sample_arr)
    folds = H.match_folds(tr_raw, n_splits=args.folds, seed=args.seed)
    D = {k: [] for k in ["pa_proba", "pp_proba", "ss", "yA", "yP", "ysgp", "uid", "fold"]}
    log = []
    for fi, (tr_m, ho_m) in enumerate(folds):
        train_df = tr_raw[tr_raw["match"].isin(tr_m)]
        holdout = tr_raw[tr_raw["match"].isin(ho_m)]
        es = H.build_eval_set(holdout, pmf_ev, probs_ev, seed=args.seed + fi, include_terminal_target=True)
        tr_arr = [F.rally_to_arrays(g) for _, g in train_df.groupby("rally_uid")]
        tr_arr = [a for a in tr_arr if a["n_real"] >= 1]
        Xtr, yA, yP, kk = build_xy_with_k(tr_arr)
        Xtr = Xtr.reindex(columns=fc, fill_value=-1)
        w = None if args.no_reweight else make_weights(kk, ks_pmf, args.cap)
        Xsgp, ysgp = G.build_sgp_xy(tr_arr, fc)

        mA = _fit(args.backend, Xtr, yA, w, args.seed, args.n_estimators)
        mP = _fit(args.backend, Xtr, yP, w, args.seed, args.n_estimators)
        mS = G.fit_binary(args.backend, Xsgp, ysgp, seed=args.seed, n_estimators=args.n_estimators)

        Xev = F.build_eval_x(es["prefixes"], fc)
        paP = G.proba_full(mA, Xev, AN)
        ppP = G.proba_full(mP, Xev, PN)
        ss = mS.predict_proba(Xev)[:, 1]
        f1a = f1_score(es["y_action"], paP.argmax(1), average="macro")
        f1p = f1_score(es["y_point"], ppP.argmax(1), average="macro")
        auc = roc_auc_score(es["y_sgp"], ss) if len(np.unique(es["y_sgp"])) > 1 else 0.5
        log.append((f1a, f1p, auc))
        D["pa_proba"].append(paP); D["pp_proba"].append(ppP); D["ss"].append(ss)
        D["yA"].append(es["y_action"]); D["yP"].append(es["y_point"])
        D["ysgp"].append(es["y_sgp"]); D["uid"].append(es["uids"])
        D["fold"].append(np.full(len(Xev), fi))

    os.makedirs(CACHE, exist_ok=True)
    path = f"{CACHE}/{args.tag}.npz"
    np.savez_compressed(path, **{k: np.concatenate(v) for k, v in D.items()})
    fa = np.mean([r[0] for r in log]); fp = np.mean([r[1] for r in log]); au = np.mean([r[2] for r in log])
    fas = np.std([r[0] for r in log]); fps = np.std([r[1] for r in log])
    with open("/tmp/rw_out.txt", "w") as f:
        f.write(f"tag={args.tag} reweight={not args.no_reweight} cap={args.cap} | "
                f"F1a={fa:.4f}+/-{fas:.4f} F1p={fp:.4f}+/-{fps:.4f} AUC={au:.4f} "
                f"Final={0.4*fa+0.4*fp+0.2*au:.4f} | saved {path}\n")


def _fit(backend, X, y, w, seed, n_est):
    if backend == "lgbm":
        import lightgbm as lgb
        classes = np.unique(y); nC = len(classes)
        m = lgb.LGBMClassifier(objective="multiclass", num_class=nC, learning_rate=0.05,
                               num_leaves=31, min_child_samples=40, subsample=0.8,
                               subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                               n_estimators=n_est, random_state=seed, n_jobs=4,
                               verbose=-1, force_col_wise=True)
        m.fit(X, y, sample_weight=w)
        return m
    # 其他 backend:用 G 的介面(不帶權重時 fall back)
    return G.fit_multiclass(backend, X, y, seed=seed, n_estimators=n_est)


if __name__ == "__main__":
    main()
