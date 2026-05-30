"""
實驗框架:5-fold OOF 機率快取
============================
一次跑完 match-level 5-fold GBDT,把每個 holdout 的 (action proba 19維, point proba 10維,
sgp 分數, y 標籤, uid, fold) 快取到 npz。後處理(mask/bias/ensemble/override)在 score_lab 上做。

防過擬合(見 memory/submission-discipline):全程 match-level 5-fold,報 mean±std。

用法:
  python -m src.experiment --build --tag gbdt_base
  python -m src.experiment --build --class_weight --tag gbdt_cw
  python -m src.experiment --build_lstm --epochs 8 --drop_end_marker --tag lstm
"""
import argparse
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

from src import honesteval as H
from src import features as F
from src import gbdt as G

CACHE_DIR = "experiments/oof_cache"
ACTION_N = 19
POINT_N = 10


def _fold_score(yA, paP, yP, ppP, ysgp, ss):
    f1a = f1_score(yA, paP.argmax(1), average="macro")
    f1p = f1_score(yP, ppP.argmax(1), average="macro")
    auc = roc_auc_score(ysgp, ss) if len(np.unique(ysgp)) > 1 else 0.5
    return f1a, f1p, auc, 0.4 * f1a + 0.4 * f1p + 0.2 * auc


def _save(tag, A):
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = f"{CACHE_DIR}/{tag}.npz"
    np.savez_compressed(path, **{k: np.concatenate(v) for k, v in A.items()})
    print(f"[saved] {path}")
    return path


def build_oof(args):
    tr_raw, te_raw = H.load_data()
    ks, probs = H.test_prefix_pmf(te_raw)
    sample_arr = F.rally_to_arrays(tr_raw[tr_raw.rally_uid == tr_raw.rally_uid.iloc[0]])
    feature_cols = G.feature_cols_from(sample_arr)
    print(f"[cfg] backend={args.backend} class_weight={args.class_weight} n_est={args.n_estimators} n_feat={len(feature_cols)}")
    folds = H.match_folds(tr_raw, n_splits=args.folds, seed=args.seed)
    A = {k: [] for k in ["pa_proba", "pp_proba", "ss", "yA", "yP", "ysgp", "uid", "fold"]}
    for fi, (tr_m, ho_m) in enumerate(folds):
        train_df = tr_raw[tr_raw["match"].isin(tr_m)]
        holdout_full = tr_raw[tr_raw["match"].isin(ho_m)]
        eval_set = H.build_eval_set(holdout_full, ks, probs, seed=args.seed + fi,
                                    include_terminal_target=True)
        tr_arrays = [F.rally_to_arrays(g) for _, g in train_df.groupby("rally_uid")]
        tr_arrays = [a for a in tr_arrays if a["n_real"] >= 1]
        Xtr, yA, yP = F.build_train_xy(tr_arrays, include_terminal_target=True,
                                       feature_cols=feature_cols)
        Xsgp, ysgp = G.build_sgp_xy(tr_arrays, feature_cols)
        mA = G.fit_multiclass(args.backend, Xtr, yA, class_weight=args.class_weight, seed=args.seed, n_estimators=args.n_estimators)
        mP = G.fit_multiclass(args.backend, Xtr, yP, class_weight=args.class_weight, seed=args.seed, n_estimators=args.n_estimators)
        mS = G.fit_binary(args.backend, Xsgp, ysgp, seed=args.seed, n_estimators=args.n_estimators)
        Xev = F.build_eval_x(eval_set["prefixes"], feature_cols)
        paP = G.proba_full(mA, Xev, ACTION_N)
        ppP = G.proba_full(mP, Xev, POINT_N)
        ss = mS.predict_proba(Xev)[:, 1]
        f1a, f1p, auc, fin = _fold_score(eval_set["y_action"], paP, eval_set["y_point"], ppP, eval_set["y_sgp"], ss)
        print(f"[fold {fi}] n={len(Xev)} F1a={f1a:.4f} F1p={f1p:.4f} AUC={auc:.4f} Final={fin:.4f}")
        A["pa_proba"].append(paP); A["pp_proba"].append(ppP); A["ss"].append(ss)
        A["yA"].append(eval_set["y_action"]); A["yP"].append(eval_set["y_point"])
        A["ysgp"].append(eval_set["y_sgp"]); A["uid"].append(eval_set["uids"])
        A["fold"].append(np.full(len(Xev), fi))
    path = _save(args.tag, A)
    summarize(path)


def build_oof_lstm(args):
    import torch
    from src import run_baseline as RB
    tr_raw, te_raw = H.load_data()
    ks, probs = H.test_prefix_pmf(te_raw)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_src = H.strip_end_marker(tr_raw) if args.drop_end_marker else tr_raw
    folds = H.match_folds(tr_raw, n_splits=args.folds, seed=args.seed)
    A = {k: [] for k in ["pa_proba", "pp_proba", "ss", "yA", "yP", "ysgp", "uid", "fold"]}
    for fi, (tr_m, ho_m) in enumerate(folds):
        train_df = train_src[train_src["match"].isin(tr_m)]
        holdout_full = tr_raw[tr_raw["match"].isin(ho_m)]
        eval_set = H.build_eval_set(holdout_full, ks, probs, seed=args.seed + fi, include_terminal_target=True)
        pa, pp, ss, paP, ppP, act_classes, pt_classes = RB.run_fold(
            train_df, eval_set, epochs=args.epochs, device=device, seed=args.seed)
        pa_proba = np.zeros((len(paP), ACTION_N)); pa_proba[:, act_classes] = paP
        pp_proba = np.zeros((len(ppP), POINT_N)); pp_proba[:, pt_classes] = ppP
        f1a, f1p, auc, fin = _fold_score(eval_set["y_action"], pa_proba, eval_set["y_point"], pp_proba, eval_set["y_sgp"], ss)
        print(f"[lstm fold {fi}] F1a={f1a:.4f} F1p={f1p:.4f} AUC={auc:.4f} Final={fin:.4f}")
        A["pa_proba"].append(pa_proba); A["pp_proba"].append(pp_proba); A["ss"].append(ss)
        A["yA"].append(eval_set["y_action"]); A["yP"].append(eval_set["y_point"])
        A["ysgp"].append(eval_set["y_sgp"]); A["uid"].append(eval_set["uids"])
        A["fold"].append(np.full(len(paP), fi))
    path = _save(args.tag, A)
    summarize(path)


def summarize(path):
    d = np.load(path)
    fold = d["fold"]; yA, yP, ysgp = d["yA"], d["yP"], d["ysgp"]
    pa, pp, ss = d["pa_proba"], d["pp_proba"], d["ss"]
    fa = [f1_score(yA[fold == f], pa[fold == f].argmax(1), average="macro") for f in np.unique(fold)]
    fp = [f1_score(yP[fold == f], pp[fold == f].argmax(1), average="macro") for f in np.unique(fold)]
    au = [roc_auc_score(ysgp[fold == f], ss[fold == f]) for f in np.unique(fold)]
    fin = [0.4 * a + 0.4 * b + 0.2 * c for a, b, c in zip(fa, fp, au)]
    print(f"\n=== {path} (argmax, no postproc) ===")
    print(f"F1_action {np.mean(fa):.4f}±{np.std(fa):.4f} | F1_point {np.mean(fp):.4f}±{np.std(fp):.4f} | "
          f"AUC {np.mean(au):.4f}±{np.std(au):.4f} | Final {np.mean(fin):.4f}±{np.std(fin):.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--build_lstm", action="store_true")
    ap.add_argument("--summarize", type=str, default=None)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n_estimators", type=int, default=300)
    ap.add_argument("--class_weight", action="store_true")
    ap.add_argument("--backend", type=str, default="lgbm", choices=["lgbm", "catboost", "xgboost"])
    ap.add_argument("--drop_end_marker", action="store_true")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--tag", type=str, default="gbdt_base")
    args = ap.parse_args()
    if args.build_lstm:
        build_oof_lstm(args)
    elif args.build:
        build_oof(args)
    elif args.summarize:
        summarize(args.summarize)


if __name__ == "__main__":
    main()
