"""
優化:Cascade (action -> point) OOF 快取建構器
================================================
領域知識(kb_table_tennis):落點(pointId)高度依賴球種(actionId)。
本模組讓 point 模型額外吃「預測的下一拍 action 機率分布」作為特徵(cascade)。

防洩漏設計:
  - 訓練 point 模型用的 action 特徵,來自【訓練集內部 K-fold 交叉擬合】的 OOF action 機率,
    而非真值 → 與 test 時「用 action 模型預測」的分布一致,不偷看標籤。
  - 預測 holdout/test 時,用整個訓練集訓的 action 模型輸出機率,concat 進 point 特徵。

可開關:cascade=False 時 fall back 原行為(point 不吃 action 機率)。

用法:
  python -m src.cascade_exp --tag gbdt_cascade --backend lgbm --inner 4
"""
import argparse
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import KFold

from src import honesteval as H
from src import features as F
from src import gbdt as G

CACHE_DIR = "experiments/oof_cache"
AN, PN = 19, 10


def _augment(Xpoint, action_proba):
    """把 action 機率(N×19)接到 point 特徵後面。回傳新 DataFrame。"""
    cols = [f"act_proba_{i}" for i in range(action_proba.shape[1])]
    add = pd.DataFrame(action_proba, columns=cols, index=Xpoint.index)
    return pd.concat([Xpoint, add], axis=1)


def _oof_action_proba(backend, Xtr, yA, inner, seed, n_est):
    """訓練集內部 K-fold 交叉擬合,產生 OOF action 機率(不洩漏給 point)。"""
    oof = np.zeros((len(Xtr), AN))
    kf = KFold(n_splits=inner, shuffle=True, random_state=seed)
    for ti, vi in kf.split(Xtr):
        m = G.fit_multiclass(backend, Xtr.iloc[ti], yA[ti], seed=seed, n_estimators=n_est)
        oof[vi] = G.proba_full(m, Xtr.iloc[vi], AN)
    return oof


def build(args):
    tr_raw, te_raw = H.load_data()
    ks, probs = H.test_prefix_pmf(te_raw)
    sample_arr = F.rally_to_arrays(tr_raw[tr_raw.rally_uid == tr_raw.rally_uid.iloc[0]])
    fc = G.feature_cols_from(sample_arr)
    folds = H.match_folds(tr_raw, n_splits=args.folds, seed=args.seed)
    A = {k: [] for k in ["pa_proba", "pp_proba", "ss", "yA", "yP", "ysgp", "uid", "fold"]}
    log = []
    for fi, (tr_m, ho_m) in enumerate(folds):
        train_df = tr_raw[tr_raw["match"].isin(tr_m)]
        holdout = tr_raw[tr_raw["match"].isin(ho_m)]
        es = H.build_eval_set(holdout, ks, probs, seed=args.seed + fi, include_terminal_target=True)
        tr_arr = [F.rally_to_arrays(g) for _, g in train_df.groupby("rally_uid")]
        tr_arr = [a for a in tr_arr if a["n_real"] >= 1]
        Xtr, yA, yP = F.build_train_xy(tr_arr, True, fc)
        Xsgp, ysgp = G.build_sgp_xy(tr_arr, fc)

        # action 模型(全訓練集)
        mA = G.fit_multiclass(args.backend, Xtr, yA, seed=args.seed, n_estimators=args.n_estimators)
        # sgp 模型
        mS = G.fit_binary(args.backend, Xsgp, ysgp, seed=args.seed, n_estimators=args.n_estimators)

        Xev = F.build_eval_x(es["prefixes"], fc)
        paP = G.proba_full(mA, Xev, AN)
        ss = mS.predict_proba(Xev)[:, 1]

        if args.cascade:
            # point 訓練特徵 += 訓練集 OOF action 機率(交叉擬合, 不洩漏)
            oof_a = _oof_action_proba(args.backend, Xtr, yA, args.inner, args.seed, args.n_estimators)
            Xtr_p = _augment(Xtr, oof_a)
            mP = G.fit_multiclass(args.backend, Xtr_p, yP, seed=args.seed, n_estimators=args.n_estimators)
            # holdout point 特徵 += action 模型對 holdout 的預測機率
            Xev_p = _augment(Xev, paP)
            ppP = G.proba_full(mP, Xev_p, PN)
        else:
            mP = G.fit_multiclass(args.backend, Xtr, yP, seed=args.seed, n_estimators=args.n_estimators)
            ppP = G.proba_full(mP, Xev, PN)

        f1a = f1_score(es["y_action"], paP.argmax(1), average="macro")
        f1p = f1_score(es["y_point"], ppP.argmax(1), average="macro")
        auc = roc_auc_score(es["y_sgp"], ss) if len(np.unique(es["y_sgp"])) > 1 else 0.5
        log.append((fi, len(Xev), f1a, f1p, auc, 0.4*f1a+0.4*f1p+0.2*auc))
        A["pa_proba"].append(paP); A["pp_proba"].append(ppP); A["ss"].append(ss)
        A["yA"].append(es["y_action"]); A["yP"].append(es["y_point"])
        A["ysgp"].append(es["y_sgp"]); A["uid"].append(es["uids"])
        A["fold"].append(np.full(len(Xev), fi))

    os.makedirs(CACHE_DIR, exist_ok=True)
    path = f"{CACHE_DIR}/{args.tag}.npz"
    np.savez_compressed(path, **{k: np.concatenate(v) for k, v in A.items()})
    fa = np.mean([r[2] for r in log]); fp = np.mean([r[3] for r in log])
    au = np.mean([r[4] for r in log]); fin = np.mean([r[5] for r in log])
    fas = np.std([r[2] for r in log]); fps = np.std([r[3] for r in log]); fins = np.std([r[5] for r in log])
    with open("/tmp/cascade_out.txt", "w") as f:
        f.write(f"tag={args.tag} cascade={args.cascade} | F1a={fa:.4f}+/-{fas:.4f} "
                f"F1p={fp:.4f}+/-{fps:.4f} AUC={au:.4f} Final={fin:.4f}+/-{fins:.4f} | saved {path}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--backend", default="lgbm")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--inner", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n_estimators", type=int, default=300)
    ap.add_argument("--cascade", action="store_true")
    args = ap.parse_args()
    build(args)


if __name__ == "__main__":
    main()
