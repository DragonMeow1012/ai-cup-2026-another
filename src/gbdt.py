"""
GBDT 逐拍預測 pipeline(LightGBM)
=================================
知識庫一致結論:短序列 + tabular 特徵,GBDT 通常勝過 LSTM/Transformer。
用 src/features.py 的手工特徵訓練 3 個 LightGBM(action / point / serverGetPoint),
跑 src/honesteval.py 的 match-level 5-fold,報官方 metric mean±std。

每個優化用 flag 控制,關閉時 fall back baseline 行為(便於 ablation)。

用法:
  python -m src.gbdt --folds 5
  python -m src.gbdt --folds 5 --class_weight       # macro-F1 class weight
  python -m src.gbdt --single                        # 單 fold 快測
"""
import argparse
import os
# 多核共享機:必須限制 LightGBM 執行緒,否則搶滿核心爭用卡死(實測 unbounded 會 hang)
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
import pandas as pd
import lightgbm as lgb

from src import honesteval as H
from src import features as F

LGB_THREADS = 4


def feature_cols_from(arr):
    k = min(max(1, arr["n_real"]), arr["n_real"]) if arr["n_real"] >= 1 else 1
    return list(F.make_features(arr, max(1, k)).keys())


# ---------- 多 backend 支援(ensemble diversity)----------
def _sample_weight(y, class_weight):
    if not class_weight:
        return None
    classes = np.unique(y)
    idx = pd.Series(y).map(pd.Series(np.arange(len(classes)), index=classes)).to_numpy()
    freq = np.bincount(idx, minlength=len(classes)).astype(float) + 1.0
    wpc = (1.0 / freq); wpc = wpc * (len(classes) / wpc.sum())
    return wpc[idx]


def train_catboost_multiclass(X, y, class_weight=False, seed=42, n_estimators=400):
    from catboost import CatBoostClassifier
    m = CatBoostClassifier(loss_function="MultiClass", iterations=n_estimators,
                           learning_rate=0.05, depth=6, l2_leaf_reg=3.0,
                           random_seed=seed, thread_count=LGB_THREADS, verbose=0,
                           auto_class_weights="Balanced" if class_weight else None)
    m.fit(X, y)
    return m


class _XGBWrap:
    """XGBoost 要求 label 連續 0..K-1;這個包裝層做 LabelEncoder,
    對外暴露 .classes_(原始類別 id)與 .predict_proba(欄序=原始類別),
    與 lgbm/catboost 介面一致,供 proba_full 使用。"""
    def __init__(self, model, classes):
        self.model = model
        self.classes_ = classes  # 原始類別 id 陣列
    def predict_proba(self, X):
        return self.model.predict_proba(X)  # 欄序對應 0..K-1 = self.classes_ 排序


def train_xgb_multiclass(X, y, class_weight=False, seed=42, n_estimators=400):
    import xgboost as xgb
    classes = np.unique(y)
    remap = {c: i for i, c in enumerate(classes)}
    y_enc = np.vectorize(remap.get)(y)
    m = xgb.XGBClassifier(objective="multi:softprob", n_estimators=n_estimators,
                          learning_rate=0.05, max_depth=6, subsample=0.8,
                          colsample_bytree=0.8, reg_lambda=1.0, random_state=seed,
                          n_jobs=LGB_THREADS, verbosity=0, tree_method="hist")
    m.fit(X, y_enc, sample_weight=_sample_weight(y_enc, class_weight))
    return _XGBWrap(m, classes)


def train_catboost_binary(X, y, seed=42, n_estimators=400):
    from catboost import CatBoostClassifier
    m = CatBoostClassifier(loss_function="Logloss", iterations=n_estimators,
                           learning_rate=0.05, depth=6, l2_leaf_reg=3.0,
                           random_seed=seed, thread_count=LGB_THREADS, verbose=0)
    m.fit(X, y)
    return m


def train_xgb_binary(X, y, seed=42, n_estimators=400):
    import xgboost as xgb
    m = xgb.XGBClassifier(objective="binary:logistic", n_estimators=n_estimators,
                          learning_rate=0.05, max_depth=6, subsample=0.8,
                          colsample_bytree=0.8, reg_lambda=1.0, random_state=seed,
                          n_jobs=LGB_THREADS, verbosity=0, tree_method="hist")
    m.fit(X, y)
    return m


def fit_multiclass(backend, X, y, class_weight=False, seed=42, n_estimators=300):
    if backend == "lgbm":
        return train_multiclass(X, y, class_weight=class_weight, seed=seed, n_estimators=n_estimators)
    if backend == "catboost":
        return train_catboost_multiclass(X, y, class_weight=class_weight, seed=seed, n_estimators=n_estimators)
    if backend == "xgboost":
        return train_xgb_multiclass(X, y, class_weight=class_weight, seed=seed, n_estimators=n_estimators)
    raise ValueError(backend)


def fit_binary(backend, X, y, seed=42, n_estimators=300):
    if backend == "lgbm":
        return train_binary(X, y, seed=seed, n_estimators=n_estimators)
    if backend == "catboost":
        return train_catboost_binary(X, y, seed=seed, n_estimators=n_estimators)
    if backend == "xgboost":
        return train_xgb_binary(X, y, seed=seed, n_estimators=n_estimators)
    raise ValueError(backend)


def proba_full(model, X, n_class):
    """回傳對齊到固定 n_class 維的機率矩陣(類別 id = 欄位 index)。"""
    p = model.predict_proba(X)
    classes = np.asarray(model.classes_).astype(int).ravel()
    out = np.zeros((len(X), n_class))
    out[:, classes] = p
    return out


def train_multiclass(X, y, class_weight=False, seed=42, n_estimators=300):
    classes = np.unique(y)
    n_class = len(classes)
    params = dict(
        objective="multiclass", num_class=n_class, learning_rate=0.05,
        num_leaves=31, min_child_samples=40, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.8, reg_lambda=1.0, n_estimators=n_estimators,
        random_state=seed, n_jobs=LGB_THREADS, verbose=-1, force_col_wise=True,
    )
    sw = None
    if class_weight:
        cnt = pd.Series(y).map(pd.Series(np.arange(n_class), index=classes)).to_numpy()
        freq = np.bincount(cnt, minlength=n_class).astype(float) + 1.0
        wpc = (1.0 / freq); wpc = wpc * (n_class / wpc.sum())
        sw = wpc[cnt]
    m = lgb.LGBMClassifier(**params)
    m.fit(X, y, sample_weight=sw)
    return m


def train_binary(X, y, seed=42, n_estimators=300):
    params = dict(
        objective="binary", learning_rate=0.05, num_leaves=31, min_child_samples=40,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
        n_estimators=n_estimators, random_state=seed, n_jobs=LGB_THREADS,
        verbose=-1, force_col_wise=True,
    )
    m = lgb.LGBMClassifier(**params)
    m.fit(X, y)
    return m


def build_sgp_xy(tr_arrays, feature_cols, include_terminal=True):
    """serverGetPoint:每個切點一列,label = rally sgp。"""
    rows, y = [], []
    for arr in tr_arrays:
        R = arr["n_real"]
        if R < 1:
            continue
        kmax = R if (arr["has_term"] and include_terminal) else R - 1
        for k in range(1, kmax + 1):
            rows.append(F.make_features(arr, k))
            y.append(arr["sgp"])
    X = pd.DataFrame(rows).reindex(columns=feature_cols, fill_value=-1)
    return X, np.array(y)


def run_fold(train_full_df, eval_set, feature_cols, args, seed=42):
    tr_arrays = [F.rally_to_arrays(g) for _, g in train_full_df.groupby("rally_uid")]
    tr_arrays = [a for a in tr_arrays if a["n_real"] >= 1]

    Xtr, yA, yP = F.build_train_xy(tr_arrays, include_terminal_target=True,
                                   feature_cols=feature_cols)
    Xsgp, ysgp = build_sgp_xy(tr_arrays, feature_cols)

    mA = train_multiclass(Xtr, yA, class_weight=args.class_weight, seed=seed,
                          n_estimators=args.n_estimators)
    mP = train_multiclass(Xtr, yP, class_weight=args.class_weight, seed=seed,
                          n_estimators=args.n_estimators)
    mS = train_binary(Xsgp, ysgp, seed=seed, n_estimators=args.n_estimators)

    Xev = F.build_eval_x(eval_set["prefixes"], feature_cols)
    pa = mA.classes_[mA.predict_proba(Xev).argmax(1)]
    pp = mP.classes_[mP.predict_proba(Xev).argmax(1)]
    ss = mS.predict_proba(Xev)[:, 1]
    return pa, pp, ss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--single", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n_estimators", type=int, default=300)
    ap.add_argument("--class_weight", action="store_true")
    args = ap.parse_args()

    tr_raw, te_raw = H.load_data()
    ks, probs = H.test_prefix_pmf(te_raw)
    sample_arr = F.rally_to_arrays(tr_raw[tr_raw.rally_uid == tr_raw.rally_uid.iloc[0]])
    feature_cols = feature_cols_from(sample_arr)
    print(f"[cfg] class_weight={args.class_weight} n_estimators={args.n_estimators} "
          f"n_features={len(feature_cols)}")

    folds = H.match_folds(tr_raw, n_splits=args.folds, seed=args.seed)
    if args.single:
        folds = folds[:1]

    results = []
    for fi, (tr_m, ho_m) in enumerate(folds):
        train_df = tr_raw[tr_raw["match"].isin(tr_m)]
        holdout_full = tr_raw[tr_raw["match"].isin(ho_m)]
        eval_set = H.build_eval_set(holdout_full, ks, probs, seed=args.seed + fi,
                                    include_terminal_target=True)
        pa, pp, ss = run_fold(train_df, eval_set, feature_cols, args, seed=args.seed)
        m = H.official_metric(eval_set["y_action"], pa, eval_set["y_point"], pp,
                              eval_set["y_sgp"], ss)
        results.append(m)
        print(f"[fold {fi}] n={m['n']} F1a={m['F1_action']:.4f} F1p={m['F1_point']:.4f} "
              f"AUC={m['AUC']:.4f} Final={m['Final']:.4f}")

    arr = {k: np.array([r[k] for r in results]) for k in ["F1_action", "F1_point", "AUC", "Final"]}
    print("\n=== GBDT honest-eval 結果 ===")
    for k in ["F1_action", "F1_point", "AUC", "Final"]:
        print(f"{k:10s}: {arr[k].mean():.4f} +/- {arr[k].std():.4f}")
    print(f"\n錨點: baseline=0.283 | GBDT Final = {arr['Final'].mean():.4f}")


if __name__ == "__main__":
    main()
