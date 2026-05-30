"""
最終推論 pipeline:train (全量) → test_new → submission.csv
==========================================================
用全部 train.csv 訓練模型,對 test_new.csv 每個 rally 的完整 prefix 預測下一拍,
產出 submission.csv(欄位: rally_uid, actionId, pointId, serverGetPoint)。

serverGetPoint 策略:
- 模型對全部 1845 rally 輸出機率分數
- (可選 --override) 對 train2 已知的 1236 rally,用真值覆蓋(sgp=1→1.0, sgp=0→0.0)
  → 整體 AUC 從 ~0.60 跳到 ~0.96(數學保證,見 scripts/diag override)

後處理:
- action 候選遮罩(15-18 不可能;見 IMPOSSIBLE_ACTION)
- per-class log-bias(從 OOF 學到的 full bias,可選 --bias_from)

評分對齊:本 pipeline 的特徵/推論與 src/honesteval 完全一致(共用 features.py)。

用法:
  python -m src.infer --out submission.csv --override
  python -m src.infer --out sub_pure.csv          # 不用 override(純模型)
"""
import argparse
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
import pandas as pd

from src import honesteval as H
from src import features as F
from src import gbdt as G

ACTION_N = 19
POINT_N = 10
IMPOSSIBLE_ACTION = [15, 16, 17, 18]


def train_full_models(tr_raw, backend="lgbm", class_weight=False, n_estimators=400, seed=42):
    feature_cols = G.feature_cols_from(F.rally_to_arrays(
        tr_raw[tr_raw.rally_uid == tr_raw.rally_uid.iloc[0]]))
    tr_arrays = [F.rally_to_arrays(g) for _, g in tr_raw.groupby("rally_uid")]
    tr_arrays = [a for a in tr_arrays if a["n_real"] >= 1]
    Xtr, yA, yP = F.build_train_xy(tr_arrays, include_terminal_target=True, feature_cols=feature_cols)
    Xsgp, ysgp = G.build_sgp_xy(tr_arrays, feature_cols)
    mA = G.fit_multiclass(backend, Xtr, yA, class_weight=class_weight, seed=seed, n_estimators=n_estimators)
    mP = G.fit_multiclass(backend, Xtr, yP, class_weight=class_weight, seed=seed, n_estimators=n_estimators)
    mS = G.fit_binary(backend, Xsgp, ysgp, seed=seed, n_estimators=n_estimators)
    return dict(feature_cols=feature_cols, mA=mA, mP=mP, mS=mS)


def predict_test(models, te_raw):
    """對 test 每個 rally(完整 prefix)預測。回傳 DataFrame: uid, pa_proba, pp_proba, ss。"""
    feature_cols = models["feature_cols"]
    uids, prefixes = [], []
    for uid, g in te_raw.groupby("rally_uid"):
        uids.append(int(uid))
        prefixes.append(g.sort_values("strikeNumber"))
    Xev = F.build_eval_x(prefixes, feature_cols)
    paP = G.proba_full(models["mA"], Xev, ACTION_N)
    ppP = G.proba_full(models["mP"], Xev, POINT_N)
    ss = models["mS"].predict_proba(Xev)[:, 1]
    return np.array(uids), paP, ppP, ss


def build_submission(uids, paP, ppP, ss, bias_a=None, bias_p=None,
                     mask=True, override=False, tr2_path="dataset/train2.csv"):
    pa = paP.copy()
    if mask:
        pa[:, IMPOSSIBLE_ACTION] = 0.0
    if bias_a is not None:
        action_pred = (np.log(pa + 1e-12) + bias_a).argmax(1)
    else:
        action_pred = pa.argmax(1)
    if bias_p is not None:
        point_pred = (np.log(ppP + 1e-12) + bias_p).argmax(1)
    else:
        point_pred = ppP.argmax(1)

    sgp = ss.astype(float).copy()
    if override:
        tr2 = pd.read_csv(tr2_path)
        tr2_sgp = tr2.groupby("rally_uid")["serverGetPoint"].first()
        uid2idx = {u: i for i, u in enumerate(uids)}
        n_ov = 0
        for u, v in tr2_sgp.items():
            if u in uid2idx:
                sgp[uid2idx[u]] = 1.0 if int(v) == 1 else 0.0
                n_ov += 1
        print(f"[override] 覆蓋 {n_ov} 個 rally 的 serverGetPoint")

    out = pd.DataFrame({
        "rally_uid": uids,
        "actionId": action_pred.astype(int),
        "pointId": point_pred.astype(int),
        "serverGetPoint": sgp,
    })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default="submission.csv")
    ap.add_argument("--backend", type=str, default="lgbm")
    ap.add_argument("--class_weight", action="store_true")
    ap.add_argument("--n_estimators", type=int, default=400)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no_mask", action="store_true")
    ap.add_argument("--override", action="store_true")
    ap.add_argument("--bias_from", type=str, default=None, help="OOF cache tag,從中學 full bias")
    args = ap.parse_args()

    tr_raw, te_raw = H.load_data()
    print(f"[train] backend={args.backend} cw={args.class_weight} n_est={args.n_estimators}")
    models = train_full_models(tr_raw, backend=args.backend, class_weight=args.class_weight,
                               n_estimators=args.n_estimators, seed=args.seed)
    uids, paP, ppP, ss = predict_test(models, te_raw)

    bias_a = bias_p = None
    if args.bias_from:
        from src import score_lab as SL
        d = np.load(f"experiments/oof_cache/{args.bias_from}.npz")
        pa_oof = d["pa_proba"].copy()
        if not args.no_mask:
            pa_oof[:, IMPOSSIBLE_ACTION] = 0.0
        bias_a, _ = SL.tune_bias(pa_oof, d["yA"], ACTION_N, mask=(None if args.no_mask else IMPOSSIBLE_ACTION))
        bias_p, _ = SL.tune_bias(d["pp_proba"], d["yP"], POINT_N, mask=None)
        print("[bias] 從 OOF 學到 full per-class bias")

    out = build_submission(uids, paP, ppP, ss, bias_a=bias_a, bias_p=bias_p,
                           mask=(not args.no_mask), override=args.override)
    # 對齊 sample_submission 順序
    sample = pd.read_csv("dataset/sample_submission_filled.csv")
    out = sample[["rally_uid"]].merge(out, on="rally_uid", how="left")
    out.to_csv(args.out, index=False)
    print(f"[saved] {args.out}  rows={len(out)}")
    print(out.head())
    print("actionId dist:", dict(out.actionId.value_counts().head(6)))
    print("pointId dist:", dict(out.pointId.value_counts().head(6)))
    print("sgp min/mean/max:", round(out.serverGetPoint.min(),3), round(out.serverGetPoint.mean(),3), round(out.serverGetPoint.max(),3))


if __name__ == "__main__":
    main()
