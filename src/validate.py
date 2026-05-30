"""
雙錨點驗證:把一個模型(GBDT 或 LSTM)同時跑過錨點 A(模擬)與錨點 B(真碎片)。
=================================================================================
用法:
  python -m src.validate --model gbdt --folds 5      # GBDT 5-fold(CPU)
  python -m src.validate --model gbdt --single       # 單 fold smoke
  python -m src.validate --model lstm --single       # LSTM smoke(需 GPU)

錨點 A:match-CV 模擬出題 → Final / F1a / F1p / AUC_sim
錨點 B:用【全 train.csv】訓 sgp 模型,對 test_new 真實 prefix 預測,
        對 train2 的 1236 真值算 AUC_real。
report() 印出 AUC_sim vs AUC_real 的裁決。
"""
import argparse
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np

from src import anchor_eval as A
from src import honesteval as H
from src import features as F
from src import gbdt as G

ACTION_N, POINT_N = 19, 10
IMP = [15, 16, 17, 18]


# ---------- GBDT predict_fn(錨點 A 用)----------
def make_gbdt_predict_fn(feature_cols, n_estimators=300, seed=42, beta_a=0.0, beta_p=0.0):
    def predict_fn(train_df, eval_set):
        tr_arr = [F.rally_to_arrays(g) for _, g in train_df.groupby("rally_uid")]
        tr_arr = [a for a in tr_arr if a["n_real"] >= 1]
        Xtr, yA, yP = F.build_train_xy(tr_arr, True, feature_cols)
        Xsgp, ysgp = G.build_sgp_xy(tr_arr, feature_cols)
        mA = G.train_multiclass(Xtr, yA, seed=seed, n_estimators=n_estimators)
        mP = G.train_multiclass(Xtr, yP, seed=seed, n_estimators=n_estimators)
        mS = G.train_binary(Xsgp, ysgp, seed=seed, n_estimators=n_estimators)
        Xev = F.build_eval_x(eval_set["prefixes"], feature_cols)
        pa = G.proba_full(mA, Xev, ACTION_N); pa[:, IMP] = 0
        pp = G.proba_full(mP, Xev, POINT_N)
        if beta_a or beta_p:
            pri_a = np.bincount(yA, minlength=ACTION_N).astype(float) + 1; pri_a /= pri_a.sum()
            pri_p = np.bincount(yP, minlength=POINT_N).astype(float) + 1; pri_p /= pri_p.sum()
            pa = pa / pri_a ** beta_a
            pp = pp / pri_p ** beta_p
        pa_id = pa.argmax(1)
        pp_id = pp.argmax(1)
        ss = mS.predict_proba(Xev)[:, 1]
        return pa_id, pp_id, ss
    return predict_fn


# ---------- 錨點 B:全 train 訓 sgp,對 test 真碎片量 AUC ----------
def gbdt_real_fragment(feature_cols, n_estimators=300, seed=42):
    tr_raw, _ = H.load_data()
    tr_arr = [F.rally_to_arrays(g) for _, g in tr_raw.groupby("rally_uid")]
    tr_arr = [a for a in tr_arr if a["n_real"] >= 1]
    Xsgp, ysgp = G.build_sgp_xy(tr_arr, feature_cols)
    mS = G.train_binary(Xsgp, ysgp, seed=seed, n_estimators=n_estimators)
    uids, prefixes = A.test_real_prefixes()
    Xev = F.build_eval_x(prefixes, feature_cols)
    sgp_pred = mS.predict_proba(Xev)[:, 1]
    return A.real_fragment_auc(uids, sgp_pred)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gbdt", choices=["gbdt", "lstm"])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--single", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n_estimators", type=int, default=300)
    args = ap.parse_args()

    tr_raw, _ = H.load_data()
    sample_arr = F.rally_to_arrays(tr_raw[tr_raw.rally_uid == tr_raw.rally_uid.iloc[0]])
    feature_cols = G.feature_cols_from(sample_arr)

    n_splits = 1 if args.single else args.folds
    if args.model == "gbdt":
        pf = make_gbdt_predict_fn(feature_cols, n_estimators=args.n_estimators, seed=args.seed)
        print(f"[validate] GBDT folds={n_splits} n_est={args.n_estimators} n_feat={len(feature_cols)}")
        if args.single:
            # 單 fold:手動跑 1 fold(anchor_a_metrics 會跑滿 n_splits,這裡借 honesteval 直接做)
            ks, probs = H.test_prefix_pmf(H.load_data()[1])
            folds = H.match_folds(tr_raw, n_splits=5, seed=args.seed)[:1]
            results = []
            for fi, (tr_m, ho_m) in enumerate(folds):
                train_df = tr_raw[tr_raw["match"].isin(tr_m)]
                holdout = tr_raw[tr_raw["match"].isin(ho_m)]
                es = H.build_eval_set(holdout, ks, probs, seed=args.seed + fi, include_terminal_target=True)
                pa, pp, ss = pf(train_df, es)
                m = H.official_metric(es["y_action"], pa, es["y_point"], pp, es["y_sgp"], ss)
                results.append(m)
                print(f"[A fold {fi}] n={m['n']} F1a={m['F1_action']:.4f} F1p={m['F1_point']:.4f} "
                      f"AUC_sim={m['AUC']:.4f} Final={m['Final']:.4f}")
            agg = {k: (np.mean([r[k] for r in results]), np.std([r[k] for r in results]))
                   for k in ["F1_action", "F1_point", "AUC", "Final"]}
        else:
            agg, _ = A.anchor_a_metrics(pf, n_splits=n_splits, seed=args.seed)
        print("\n[B] 訓全 train.csv → 量真碎片 AUC ...")
        auc_real_info = gbdt_real_fragment(feature_cols, n_estimators=args.n_estimators, seed=args.seed)
        A.report(agg, auc_real_info)
    else:
        raise SystemExit("lstm 走 src.run_baseline;此處先驗 GBDT")


if __name__ == "__main__":
    main()
