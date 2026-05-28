"""LightGBM tabular branch.

Trains three independent multi-class / binary LightGBM models on the hand-crafted
features defined in `src/features.py`. The cascade is straightforward:

  1. predict action  -> softmax probs over 19 classes
  2. predict point   (with action probs added as extra features)  -> 10 classes
  3. predict server  -> binary AUC

Validation matches the LB-honest spec: end-marker dropped, last-position-only F1.
For training we still emit *all* (rally, known_len) pairs so the model sees many
prefixes, mimicking the test length distribution.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split

from .evaluate import auc_safe, final_score, macro_f1_safe, threshold_optimize_per_class
from .features import build_test_table, build_train_table


N_ACTION = 19
N_POINT = 10


def fit_one(name: str, X, y, X_val, y_val, num_class: int, objective: str = "multiclass",
            params: dict = None):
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


def predict_prob(model, X) -> np.ndarray:
    p = model.predict(X, num_iteration=model.best_iteration)
    if p.ndim == 1:
        return p  # binary
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="dataset/train.csv")
    ap.add_argument("--test", default="dataset/test_new.csv")
    ap.add_argument("--out_dir", default="experiments/exp05_lgbm")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val_size", type=float, default=0.10)
    ap.add_argument("--cascade", action="store_true",
                    help="Use action probs as extra features for the point model.")
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(args.train).sort_values(["rally_uid", "strikeNumber"]).reset_index(drop=True)
    test_df = pd.read_csv(args.test).sort_values(["rally_uid", "strikeNumber"]).reset_index(drop=True)

    print("[features] building train table (with end-marker dropped)...")
    tr_X, tr_yA, tr_yP, tr_yS = build_train_table(train_df, drop_end_marker=True)
    print(f"[features] train table: {tr_X.shape}, n_action_classes={tr_yA.nunique()}, "
          f"n_point_classes={tr_yP.nunique()}")

    # Split train→train/val at the *rally* level (so all rows from a rally go to one side).
    uids = tr_X["rally_uid"].values
    unique_uids = np.unique(uids)
    rng = np.random.default_rng(args.seed)
    val_uids = set(rng.choice(unique_uids, size=int(len(unique_uids) * args.val_size),
                              replace=False))
    is_val = tr_X["rally_uid"].isin(val_uids).values
    tr_mask = ~is_val
    print(f"[split] train rows={tr_mask.sum()}, val rows={is_val.sum()}")

    feat_cols = [c for c in tr_X.columns if c != "rally_uid"]
    Xt = tr_X[feat_cols].values; Xv = tr_X.loc[is_val, feat_cols].values
    Xt = Xt[tr_mask]
    yAt = tr_yA[tr_mask].values; yAv = tr_yA[is_val].values
    yPt = tr_yP[tr_mask].values; yPv = tr_yP[is_val].values
    ySt = tr_yS[tr_mask].values; ySv = tr_yS[is_val].values

    # Drop server rows of dirty 15-18 actions if present (they shouldn't be in y, but just in case)
    print("[fit] action multiclass...")
    m_action = fit_one("action", Xt, yAt, Xv, yAv, N_ACTION, "multiclass")
    pA_val = predict_prob(m_action, Xv)

    if args.cascade:
        Xt2 = np.concatenate([Xt, predict_prob(m_action, Xt)], axis=1)
        Xv2 = np.concatenate([Xv, pA_val], axis=1)
    else:
        Xt2 = Xt; Xv2 = Xv
    print("[fit] point multiclass...")
    m_point = fit_one("point", Xt2, yPt, Xv2, yPv, N_POINT, "multiclass")
    pP_val = predict_prob(m_point, Xv2)

    print("[fit] rally binary...")
    m_rally = fit_one("rally", Xt, ySt, Xv, ySv, 2, "binary",
                      params={"learning_rate": 0.04, "num_leaves": 31})
    pR_val = predict_prob(m_rally, Xv)

    # Last-position-only eval: keep only the row with max known_len per rally
    val_df = tr_X.loc[is_val].copy()
    val_df["_yA"] = yAv; val_df["_yP"] = yPv; val_df["_yS"] = ySv
    val_df["_pA"] = list(pA_val); val_df["_pP"] = list(pP_val); val_df["_pR"] = list(pR_val)
    last = val_df.sort_values(["rally_uid", "known_len"]).groupby("rally_uid").tail(1)
    yA_last = last["_yA"].values; yP_last = last["_yP"].values; yS_last = last["_yS"].values
    pA_last = np.stack(last["_pA"].values); pP_last = np.stack(last["_pP"].values)
    pR_last = last["_pR"].values

    # Token-avg metrics
    f1A = macro_f1_safe(yAv, pA_val.argmax(1)); f1P = macro_f1_safe(yPv, pP_val.argmax(1))
    bA, f1A_t = threshold_optimize_per_class(pA_val, yAv)
    bP, f1P_t = threshold_optimize_per_class(pP_val, yPv)
    auc = auc_safe(ySv, pR_val)
    print(f"[token-avg] F1a={f1A:.4f} F1p={f1P:.4f} AUC={auc:.4f} Final={final_score(f1A,f1P,auc):.4f}"
          f"  || tuned F1a={f1A_t:.4f} F1p={f1P_t:.4f} Final={final_score(f1A_t,f1P_t,auc):.4f}")
    # Last-only
    f1A_l = macro_f1_safe(yA_last, pA_last.argmax(1))
    f1P_l = macro_f1_safe(yP_last, pP_last.argmax(1))
    bA_l, f1A_lt = threshold_optimize_per_class(pA_last, yA_last)
    bP_l, f1P_lt = threshold_optimize_per_class(pP_last, yP_last)
    auc_l = auc_safe(yS_last, pR_last)
    print(f"[last-only] F1a={f1A_l:.4f} F1p={f1P_l:.4f} AUC={auc_l:.4f} Final={final_score(f1A_l,f1P_l,auc_l):.4f}"
          f"  || tuned F1a={f1A_lt:.4f} F1p={f1P_lt:.4f} Final={final_score(f1A_lt,f1P_lt,auc_l):.4f}")

    # Save models + biases for inference
    m_action.save_model(str(out / "m_action.lgb"))
    m_point.save_model(str(out / "m_point.lgb"))
    m_rally.save_model(str(out / "m_rally.lgb"))
    np.save(out / "bias_action_lastonly.npy", bA_l)
    np.save(out / "bias_point_lastonly.npy", bP_l)
    json.dump({"feat_cols": feat_cols, "cascade": args.cascade,
               "f1a_lastonly_tuned": f1A_lt, "f1p_lastonly_tuned": f1P_lt,
               "auc_lastonly": auc_l,
               "final_lastonly_tuned": final_score(f1A_lt, f1P_lt, auc_l)},
              open(out / "meta.json", "w"))

    # Test inference
    print("[test] building test table...")
    te_X, te_uids = build_test_table(test_df)
    Xte = te_X[feat_cols].values
    pA_te = predict_prob(m_action, Xte)
    if args.cascade:
        Xte2 = np.concatenate([Xte, pA_te], axis=1)
    else:
        Xte2 = Xte
    pP_te = predict_prob(m_point, Xte2)
    pR_te = predict_prob(m_rally, Xte)
    aA = (pA_te + bA_l[None, :]).argmax(1)
    aP = (pP_te + bP_l[None, :]).argmax(1)
    pd.DataFrame({"rally_uid": te_uids, "actionId": aA.astype(int),
                  "pointId": aP.astype(int), "serverGetPoint": pR_te.astype(float)}
                 ).to_csv(out / "submission.csv", index=False)
    np.save(out / "test_probs_action.npy", pA_te)
    np.save(out / "test_probs_point.npy", pP_te)
    np.save(out / "test_probs_rally.npy", pR_te)
    print(f"saved submission + raw probs to {out}/")


if __name__ == "__main__":
    main()
