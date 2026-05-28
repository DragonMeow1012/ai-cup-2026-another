"""LightGBM tabular branch.

Trains three independent multi-class / binary LightGBM models on the hand-crafted
features defined in `src/features.py`. Cascade (optional): point head sees action
softmax probs as extra features.

Validation matches LB spec: end-marker dropped, last-position-only F1.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb

from .evaluate import auc_safe, final_score, macro_f1_safe, threshold_optimize_per_class
from .features import build_test_table, build_train_table, compute_player_stats


N_ACTION = 19
N_POINT = 10


def fit_one(name, X, y, X_val, y_val, num_class, objective="multiclass", params=None):
    params = dict(params or {})
    params.setdefault("objective", objective)
    params.setdefault("metric", "multi_logloss" if objective == "multiclass" else "binary_logloss")
    if objective == "multiclass":
        params["num_class"] = num_class
    params.setdefault("learning_rate", 0.05)
    params.setdefault("num_leaves", 63)
    params.setdefault("max_depth", -1)
    params.setdefault("min_data_in_leaf", 50)
    params.setdefault("feature_fraction", 0.85)
    params.setdefault("bagging_fraction", 0.85)
    params.setdefault("bagging_freq", 5)
    params.setdefault("verbose", -1)
    params.setdefault("seed", 42)
    train_set = lgb.Dataset(X, label=y)
    val_set = lgb.Dataset(X_val, label=y_val, reference=train_set)
    model = lgb.train(params, train_set, num_boost_round=2000,
                      valid_sets=[train_set, val_set], valid_names=["train", "val"],
                      callbacks=[lgb.early_stopping(80, verbose=False),
                                 lgb.log_evaluation(0)])
    print(f"[{name}] best_iter={model.best_iteration}")
    return model


def predict_prob(model, X):
    p = model.predict(X, num_iteration=model.best_iteration)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="dataset/train.csv")
    ap.add_argument("--test", default="dataset/test_new.csv")
    ap.add_argument("--out_dir", default="experiments/exp05_lgbm")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val_size", type=float, default=0.10)
    ap.add_argument("--cascade", action="store_true")
    ap.add_argument("--player_stats", action="store_true",
                    help="Add per-player action/point histograms as features")
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(args.train).sort_values(["rally_uid", "strikeNumber"]).reset_index(drop=True)
    test_df = pd.read_csv(args.test).sort_values(["rally_uid", "strikeNumber"]).reset_index(drop=True)

    # Compute per-player stats from train only (incl val rallies — small leakage we accept
    # because each player has many rallies; per-rally contribution is negligible).
    player_stats = compute_player_stats(train_df, drop_end_marker=True) if args.player_stats else None
    if player_stats is not None:
        print(f"[player_stats] computed for {len(player_stats['action'])} players")
    print("[features] building train table (end-marker dropped)...")
    tr_X, tr_yA, tr_yP, tr_yS = build_train_table(train_df, drop_end_marker=True,
                                                  player_stats=player_stats)
    print(f"[features] train table: {tr_X.shape}, "
          f"n_action_classes={tr_yA.nunique()}, n_point_classes={tr_yP.nunique()}")

    # Rally-level split matching src/train.py's sklearn stratified split (seed=42 by default).
    # This makes TX and LGBM val rallies identical, enabling honest per-head ensemble eval.
    # CRITICAL: we must replicate TX's filter (rallies with effective_len >= 2 after end-marker
    # drop), otherwise the splits index different rally pools and the per-head alignment leaks.
    from sklearn.model_selection import train_test_split
    train_sorted = train_df.sort_values(["rally_uid", "strikeNumber"]).reset_index(drop=True)
    rally_lens = train_sorted.groupby("rally_uid", sort=False).size()  # incl end marker
    eligible_uids = rally_lens[(rally_lens - 1) >= 2].index.values
    rally_srv = train_sorted.groupby("rally_uid", sort=False)["serverGetPoint"].first()
    eligible_srv = rally_srv.loc[eligible_uids].values
    strat = (eligible_srv > 0.5).astype(int)
    _, va_uids = train_test_split(eligible_uids, test_size=args.val_size,
                                  random_state=args.seed, stratify=strat)
    val_uids = set(int(u) for u in va_uids)
    is_val = tr_X["rally_uid"].isin(val_uids).values
    tr_mask = ~is_val
    print(f"[split] train rows={tr_mask.sum()}, val rows={is_val.sum()}")

    feat_cols = [c for c in tr_X.columns if c != "rally_uid"]
    Xall = tr_X[feat_cols].values
    Xt = Xall[tr_mask]; Xv = Xall[is_val]
    yAt = tr_yA.values[tr_mask]; yAv = tr_yA.values[is_val]
    yPt = tr_yP.values[tr_mask]; yPv = tr_yP.values[is_val]
    ySt = tr_yS.values[tr_mask]; ySv = tr_yS.values[is_val]

    print("[fit] action multiclass...")
    m_action = fit_one("action", Xt, yAt, Xv, yAv, N_ACTION, "multiclass")
    pA_val = predict_prob(m_action, Xv)

    if args.cascade:
        Xt2 = np.concatenate([Xt, predict_prob(m_action, Xt)], axis=1)
        Xv2 = np.concatenate([Xv, pA_val], axis=1)
    else:
        Xt2, Xv2 = Xt, Xv
    print("[fit] point multiclass...")
    m_point = fit_one("point", Xt2, yPt, Xv2, yPv, N_POINT, "multiclass")
    pP_val = predict_prob(m_point, Xv2)

    print("[fit] rally binary...")
    m_rally = fit_one("rally", Xt, ySt, Xv, ySv, 2, "binary",
                      params={"learning_rate": 0.04, "num_leaves": 31})
    pR_val = predict_prob(m_rally, Xv)

    # Last-position-only eval
    val_df = tr_X.loc[is_val].copy()
    val_df["_yA"] = yAv; val_df["_yP"] = yPv; val_df["_yS"] = ySv
    val_df["_pA"] = list(pA_val); val_df["_pP"] = list(pP_val); val_df["_pR"] = list(pR_val)
    last = val_df.sort_values(["rally_uid", "known_len"]).groupby("rally_uid").tail(1)
    yA_last = last["_yA"].values; yP_last = last["_yP"].values; yS_last = last["_yS"].values
    pA_last = np.stack(last["_pA"].values); pP_last = np.stack(last["_pP"].values)
    pR_last = last["_pR"].values

    f1A_t_token = macro_f1_safe(yAv, pA_val.argmax(1))
    f1P_t_token = macro_f1_safe(yPv, pP_val.argmax(1))
    bA_t, f1A_tt = threshold_optimize_per_class(pA_val, yAv)
    bP_t, f1P_tt = threshold_optimize_per_class(pP_val, yPv)
    auc_t = auc_safe(ySv, pR_val)
    print(f"[token-avg] F1a={f1A_t_token:.4f} F1p={f1P_t_token:.4f} AUC={auc_t:.4f} "
          f"Final={final_score(f1A_t_token, f1P_t_token, auc_t):.4f}  "
          f"|| tuned F1a={f1A_tt:.4f} F1p={f1P_tt:.4f} Final={final_score(f1A_tt, f1P_tt, auc_t):.4f}")

    f1A_l = macro_f1_safe(yA_last, pA_last.argmax(1))
    f1P_l = macro_f1_safe(yP_last, pP_last.argmax(1))
    bA_l, f1A_lt = threshold_optimize_per_class(pA_last, yA_last)
    bP_l, f1P_lt = threshold_optimize_per_class(pP_last, yP_last)
    auc_l = auc_safe(yS_last, pR_last)
    Final_lt = final_score(f1A_lt, f1P_lt, auc_l)
    print(f"[last-only] F1a={f1A_l:.4f} F1p={f1P_l:.4f} AUC={auc_l:.4f} "
          f"Final={final_score(f1A_l, f1P_l, auc_l):.4f}  "
          f"|| tuned F1a={f1A_lt:.4f} F1p={f1P_lt:.4f} Final={Final_lt:.4f}")

    # Save val probs + last-only val arrays for honest ensemble tuning
    np.save(out / "val_probs_action.npy", pA_val)
    np.save(out / "val_probs_point.npy", pP_val)
    np.save(out / "val_probs_rally.npy", pR_val)
    np.save(out / "val_y_action.npy", yAv)
    np.save(out / "val_y_point.npy", yPv)
    np.save(out / "val_y_rally.npy", ySv)
    # Last-only versions (one per rally)
    np.save(out / "val_lastonly_probs_action.npy", pA_last)
    np.save(out / "val_lastonly_probs_point.npy", pP_last)
    np.save(out / "val_lastonly_probs_rally.npy", pR_last)
    np.save(out / "val_lastonly_y_action.npy", yA_last)
    np.save(out / "val_lastonly_y_point.npy", yP_last)
    np.save(out / "val_lastonly_y_rally.npy", yS_last)
    np.save(out / "val_uids.npy", val_df["rally_uid"].values)
    np.save(out / "val_lastonly_uids.npy", last["rally_uid"].values)
    m_action.save_model(str(out / "m_action.lgb"))
    m_point.save_model(str(out / "m_point.lgb"))
    m_rally.save_model(str(out / "m_rally.lgb"))
    np.save(out / "bias_action_lastonly.npy", bA_l)
    np.save(out / "bias_point_lastonly.npy", bP_l)
    json.dump({"feat_cols": feat_cols, "cascade": args.cascade,
               "f1a_lastonly_tuned": f1A_lt, "f1p_lastonly_tuned": f1P_lt,
               "auc_lastonly": auc_l, "final_lastonly_tuned": Final_lt},
              open(out / "meta.json", "w"), indent=2)

    # Test inference + save raw probs for ensembling
    print("[test] building test table...")
    te_X, te_uids = build_test_table(test_df, player_stats=player_stats)
    Xte = te_X[feat_cols].values
    pA_te = predict_prob(m_action, Xte)
    if args.cascade:
        Xte2 = np.concatenate([Xte, pA_te], axis=1)
    else:
        Xte2 = Xte
    pP_te = predict_prob(m_point, Xte2)
    pR_te = predict_prob(m_rally, Xte)
    aA = (np.log(np.clip(pA_te, 1e-9, 1)) + bA_l[None, :]).argmax(1)
    aP = (np.log(np.clip(pP_te, 1e-9, 1)) + bP_l[None, :]).argmax(1)
    pd.DataFrame({"rally_uid": te_uids, "actionId": aA.astype(int),
                  "pointId": aP.astype(int), "serverGetPoint": pR_te.astype(float)}
                 ).to_csv(out / "submission.csv", index=False)
    np.save(out / "test_probs_action.npy", pA_te)
    np.save(out / "test_probs_point.npy", pP_te)
    np.save(out / "test_probs_rally.npy", pR_te)
    print(f"saved submission + raw probs to {out}/")


if __name__ == "__main__":
    main()
