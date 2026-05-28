"""CatBoost branch — same task as `src/lgbm.py`, different boosting library.

CatBoost handles categorical features natively (better than LightGBM for our setup
where many features are categorical IDs). We use the same hand-crafted features
from `src/features.py` and the same eligible-rally val split so the test_probs are
plug-and-play in the existing ensemble pipeline.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from .evaluate import auc_safe, final_score, macro_f1_safe, threshold_optimize_per_class
from .features import build_test_table, build_train_table


N_ACTION = 19
N_POINT = 10

CAT_FEATURES = ["sex", "match", "numberGame", "rally_id",
                "player_self_last", "player_other_last", "player_first_serve",
                "handId_last", "handId_other_last", "strengthId_last", "spinId_last",
                "pointId_last", "actionId_last", "positionId_last", "strikeId_last",
                "actionId_lag1", "actionId_lag2", "actionId_lag3",
                "pointId_lag1", "pointId_lag2", "pointId_lag3",
                "spinId_lag1", "spinId_lag2", "spinId_lag3",
                "strengthId_lag1", "strengthId_lag2", "strengthId_lag3",
                "next_striker", "next_receiver", "next_hand",
                "action_bigram_last", "point_bigram_last"]


def fit_one(X, y, X_val, y_val, num_class, objective, cat_features,
            params: dict = None):
    params = dict(params or {})
    params.setdefault("iterations", 2000)
    params.setdefault("learning_rate", 0.05)
    params.setdefault("depth", 6)
    params.setdefault("l2_leaf_reg", 3)
    params.setdefault("random_seed", 42)
    params.setdefault("verbose", 0)
    params.setdefault("early_stopping_rounds", 100)
    if objective == "multiclass":
        params["loss_function"] = "MultiClass"
        params["classes_count"] = num_class
        params["class_names"] = list(range(num_class))
    else:
        params["loss_function"] = "Logloss"
    model = CatBoostClassifier(**params)
    model.fit(X, y, cat_features=cat_features, eval_set=(X_val, y_val))
    print(f"[fit] best_iter={model.best_iteration_}")
    return model


def predict_prob(model, X, num_class):
    p = model.predict_proba(X)
    if p.ndim == 2 and p.shape[1] == 2 and num_class == 2:
        return p[:, 1]
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="dataset/train.csv")
    ap.add_argument("--test", default="dataset/test_new.csv")
    ap.add_argument("--out_dir", default="experiments/exp09_catboost")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val_size", type=float, default=0.10)
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(args.train).sort_values(["rally_uid", "strikeNumber"]).reset_index(drop=True)
    test_df = pd.read_csv(args.test).sort_values(["rally_uid", "strikeNumber"]).reset_index(drop=True)

    print("[features] building train table (end-marker dropped)...")
    tr_X, tr_yA, tr_yP, tr_yS = build_train_table(train_df, drop_end_marker=True)
    print(f"[features] train table: {tr_X.shape}")

    # eligible_uids split, same as src/lgbm.py
    from sklearn.model_selection import train_test_split
    train_sorted = train_df.sort_values(["rally_uid", "strikeNumber"]).reset_index(drop=True)
    rally_lens = train_sorted.groupby("rally_uid", sort=False).size()
    eligible_uids = rally_lens[(rally_lens - 1) >= 2].index.values
    rally_srv = train_sorted.groupby("rally_uid", sort=False)["serverGetPoint"].first()
    strat = (rally_srv.loc[eligible_uids].values > 0.5).astype(int)
    _, va_uids = train_test_split(eligible_uids, test_size=args.val_size,
                                  random_state=args.seed, stratify=strat)
    val_uids = set(int(u) for u in va_uids)
    is_val = tr_X["rally_uid"].isin(val_uids).values
    tr_mask = ~is_val
    print(f"[split] train rows={tr_mask.sum()}, val rows={is_val.sum()}")

    feat_cols = [c for c in tr_X.columns if c != "rally_uid"]
    cats = [c for c in CAT_FEATURES if c in feat_cols]
    cat_idx = [feat_cols.index(c) for c in cats]
    # CatBoost needs categorical columns to be int or string dtype, not float.
    tr_X_typed = tr_X[feat_cols].copy()
    for c in cats:
        tr_X_typed[c] = tr_X_typed[c].astype("int64").astype("str")
    Xall = tr_X_typed.values
    Xt = Xall[tr_mask]; Xv = Xall[is_val]
    yAt = tr_yA.values[tr_mask]; yAv = tr_yA.values[is_val]
    yPt = tr_yP.values[tr_mask]; yPv = tr_yP.values[is_val]
    ySt = tr_yS.values[tr_mask]; ySv = tr_yS.values[is_val]

    print("[fit] action ...")
    m_action = fit_one(Xt, yAt, Xv, yAv, N_ACTION, "multiclass", cat_idx)
    pA_val = predict_prob(m_action, Xv, N_ACTION)
    pA_te = predict_prob(m_action, test_df_to_X(test_df, feat_cols, cats), N_ACTION)

    print("[fit] point ...")
    m_point = fit_one(Xt, yPt, Xv, yPv, N_POINT, "multiclass", cat_idx)
    pP_val = predict_prob(m_point, Xv, N_POINT)
    pP_te = predict_prob(m_point, test_df_to_X(test_df, feat_cols, cats), N_POINT)

    print("[fit] rally ...")
    m_rally = fit_one(Xt, ySt, Xv, ySv, 2, "binary", cat_idx)
    pR_val = predict_prob(m_rally, Xv, 2)
    pR_te = predict_prob(m_rally, test_df_to_X(test_df, feat_cols, cats), 2)

    # Last-only val
    val_df = tr_X.loc[is_val].copy()
    val_df["_yA"] = yAv; val_df["_yP"] = yPv; val_df["_yS"] = ySv
    val_df["_pA"] = list(pA_val); val_df["_pP"] = list(pP_val); val_df["_pR"] = list(pR_val)
    last = val_df.sort_values(["rally_uid", "known_len"]).groupby("rally_uid").tail(1)
    pA_last = np.stack(last["_pA"].values); pP_last = np.stack(last["_pP"].values)
    pR_last = last["_pR"].values
    yA_last = last["_yA"].values; yP_last = last["_yP"].values; yS_last = last["_yS"].values

    f1A = macro_f1_safe(yA_last, pA_last.argmax(1))
    f1P = macro_f1_safe(yP_last, pP_last.argmax(1))
    bA, f1A_t = threshold_optimize_per_class(pA_last, yA_last)
    bP, f1P_t = threshold_optimize_per_class(pP_last, yP_last)
    auc = auc_safe(yS_last, pR_last)
    print(f"[last-only] F1a={f1A:.4f} F1p={f1P:.4f} AUC={auc:.4f} "
          f"Final={final_score(f1A, f1P, auc):.4f} || tuned: "
          f"F1a={f1A_t:.4f} F1p={f1P_t:.4f} Final={final_score(f1A_t, f1P_t, auc):.4f}")

    # Save artefacts in same format as src/lgbm.py for plug-in ensemble use
    np.save(out / "val_probs_action.npy", pA_val)
    np.save(out / "val_probs_point.npy", pP_val)
    np.save(out / "val_probs_rally.npy", pR_val)
    np.save(out / "val_y_action.npy", yAv)
    np.save(out / "val_y_point.npy", yPv)
    np.save(out / "val_y_rally.npy", ySv)
    np.save(out / "val_uids.npy", val_df["rally_uid"].values)
    np.save(out / "val_lastonly_probs_action.npy", pA_last)
    np.save(out / "val_lastonly_probs_point.npy", pP_last)
    np.save(out / "val_lastonly_probs_rally.npy", pR_last)
    np.save(out / "val_lastonly_y_action.npy", yA_last)
    np.save(out / "val_lastonly_y_point.npy", yP_last)
    np.save(out / "val_lastonly_y_rally.npy", yS_last)
    np.save(out / "val_lastonly_uids.npy", last["rally_uid"].values)
    np.save(out / "test_probs_action.npy", pA_te)
    np.save(out / "test_probs_point.npy", pP_te)
    np.save(out / "test_probs_rally.npy", pR_te)
    np.save(out / "bias_action_lastonly.npy", bA)
    np.save(out / "bias_point_lastonly.npy", bP)
    json.dump({"f1a_lastonly_tuned": float(f1A_t),
               "f1p_lastonly_tuned": float(f1P_t),
               "auc_lastonly": float(auc),
               "final_lastonly_tuned": float(final_score(f1A_t, f1P_t, auc))},
              open(out / "meta.json", "w"), indent=2)
    print(f"saved to {out}/")


def test_df_to_X(test_df, feat_cols, cat_cols=None):
    te_X, _ = build_test_table(test_df)
    df = te_X[feat_cols].copy()
    if cat_cols:
        for c in cat_cols:
            if c in df.columns:
                df[c] = df[c].astype("int64").astype("str")
    return df.values


if __name__ == "__main__":
    main()
