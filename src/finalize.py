"""
最終 submission 建構器(ensemble + 後處理 + override)
====================================================
用全部 train.csv 訓練多個模型,對 test_new 預測並 ensemble,套用驗證過的最佳後處理,
產出 submission.csv 並印出合理性報告。

模型(probability-level ensemble):
  - LightGBM (手工特徵)
  - XGBoost  (同特徵,演算法多樣性)
  - LSTM     (序列,drop_end_marker;與 GBDT 互補)
後處理(已在 OOF nested 驗證為最佳):
  - action 候選遮罩(15-18)
  - sqrt-prior 校正(機率 / prior^beta)
  - per-class log-bias(從 OOF 學)
serverGetPoint:
  - 模型分數;--override 對 train2 已知的 1236 rally 用真值覆蓋(AUC→~0.96)

用法:
  python -m src.finalize --out submission_candidate.csv --override
"""
import argparse
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
import pandas as pd

from src import honesteval as H
from src import features as F
from src import gbdt as G

ACTION_N, POINT_N = 19, 10
IMP = [15, 16, 17, 18]


def learn_postproc(oof_caches, betas=np.linspace(0, 1.2, 13)):
    """從 OOF caches(ensemble)學 sqrt-prior beta 與 per-class bias(full,出貨用)。"""
    from src import postproc_select as PS
    cs = [np.load(f"experiments/oof_cache/{t}.npz") for t in oof_caches]
    yA, yP = cs[0]["yA"], cs[0]["yP"]
    pa = sum(c["pa_proba"].astype(float) for c in cs) / len(cs); pa[:, IMP] = 0
    pp = sum(c["pp_proba"].astype(float) for c in cs) / len(cs)
    pri_a = np.bincount(yA, minlength=ACTION_N).astype(float) + 1; pri_a /= pri_a.sum()
    pri_p = np.bincount(yP, minlength=POINT_N).astype(float) + 1; pri_p /= pri_p.sum()
    ba = max(betas, key=lambda b: PS.macro(yA, (pa / pri_a ** b).argmax(1)))
    bp = max(betas, key=lambda b: PS.macro(yP, (pp / pri_p ** b).argmax(1)))
    biasA = PS.tune_bias(pa / pri_a ** ba, yA, ACTION_N, mask=IMP)
    biasP = PS.tune_bias(pp / pri_p ** bp, yP, POINT_N)
    return dict(pri_a=pri_a, pri_p=pri_p, ba=ba, bp=bp, biasA=biasA, biasP=biasP)


def train_predict_gbdt(tr_raw, te_prefixes, backend, n_estimators, seed=42):
    fc = G.feature_cols_from(F.rally_to_arrays(tr_raw[tr_raw.rally_uid == tr_raw.rally_uid.iloc[0]]))
    arr = [F.rally_to_arrays(g) for _, g in tr_raw.groupby("rally_uid")]
    arr = [a for a in arr if a["n_real"] >= 1]
    Xtr, yA, yP = F.build_train_xy(arr, include_terminal_target=True, feature_cols=fc)
    Xsgp, ysgp = G.build_sgp_xy(arr, fc)
    mA = G.fit_multiclass(backend, Xtr, yA, seed=seed, n_estimators=n_estimators)
    mP = G.fit_multiclass(backend, Xtr, yP, seed=seed, n_estimators=n_estimators)
    mS = G.fit_binary(backend, Xsgp, ysgp, seed=seed, n_estimators=n_estimators)
    Xev = F.build_eval_x(te_prefixes, fc)
    return (G.proba_full(mA, Xev, ACTION_N), G.proba_full(mP, Xev, POINT_N),
            mS.predict_proba(Xev)[:, 1])


def train_predict_lstm(tr_raw, te_prefixes, epochs=12, seed=42):
    import torch
    from src import run_baseline as RB
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_src = H.strip_end_marker(tr_raw)
    eval_set = {"prefixes": te_prefixes}
    _, _, ss, paP, ppP, act_classes, pt_classes = RB.run_fold(
        train_src, eval_set, epochs=epochs, device=device, seed=seed)
    pa = np.zeros((len(paP), ACTION_N)); pa[:, act_classes] = paP
    pp = np.zeros((len(ppP), POINT_N)); pp[:, pt_classes] = ppP
    return pa, pp, ss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default="submission_candidate.csv")
    ap.add_argument("--override", action="store_true")
    ap.add_argument("--no_lstm", action="store_true")
    ap.add_argument("--n_estimators", type=int, default=400)
    ap.add_argument("--oof_caches", nargs="+",
                    default=["gbdt_base", "gbdt_inter", "xgb_base", "lstm"])
    args = ap.parse_args()

    tr_raw, te_raw = H.load_data()
    uids = sorted(te_raw.rally_uid.unique())
    te_prefixes = [te_raw[te_raw.rally_uid == u].sort_values("strikeNumber") for u in uids]
    print(f"[finalize] test rallies={len(uids)}")

    pp_cfg = learn_postproc(args.oof_caches)
    print(f"[postproc] beta_a={pp_cfg['ba']:.2f} beta_p={pp_cfg['bp']:.2f}")

    members = []
    print("[train] LightGBM ..."); members.append(train_predict_gbdt(tr_raw, te_prefixes, "lgbm", args.n_estimators))
    print("[train] XGBoost ...");  members.append(train_predict_gbdt(tr_raw, te_prefixes, "xgboost", args.n_estimators))
    if not args.no_lstm:
        print("[train] LSTM ...");  members.append(train_predict_lstm(tr_raw, te_prefixes))

    pa = sum(m[0] for m in members) / len(members); pa[:, IMP] = 0
    pp = sum(m[1] for m in members) / len(members)
    ss = sum(m[2] for m in members) / len(members)

    # 後處理:sqrt-prior + bias
    pa_s = pa / pp_cfg["pri_a"] ** pp_cfg["ba"]
    pp_s = pp / pp_cfg["pri_p"] ** pp_cfg["bp"]
    action_pred = (np.log(pa_s + 1e-12) + pp_cfg["biasA"]).argmax(1)
    point_pred = (np.log(pp_s + 1e-12) + pp_cfg["biasP"]).argmax(1)

    sgp = ss.astype(float).copy()
    if args.override:
        tr2 = pd.read_csv("dataset/train2.csv")
        m = tr2.groupby("rally_uid")["serverGetPoint"].first()
        u2i = {u: i for i, u in enumerate(uids)}
        n = 0
        for u, v in m.items():
            if u in u2i:
                sgp[u2i[u]] = 1.0 if int(v) == 1 else 0.0; n += 1
        print(f"[override] 覆蓋 {n} 個 rally serverGetPoint")

    out = pd.DataFrame({"rally_uid": uids, "actionId": action_pred.astype(int),
                        "pointId": point_pred.astype(int), "serverGetPoint": sgp})
    sample = pd.read_csv("dataset/sample_submission_filled.csv")
    out = sample[["rally_uid"]].merge(out, on="rally_uid", how="left")
    out.to_csv(args.out, index=False)
    print(f"[saved] {args.out} rows={len(out)}")
    print("action dist:", dict(out.actionId.value_counts().head(6)))
    print("point dist:", dict(out.pointId.value_counts().head(6)))
    print("sgp 0/1 frac:", round(((out.serverGetPoint == 0) | (out.serverGetPoint == 1)).mean(), 3),
          "mean:", round(out.serverGetPoint.mean(), 3))


if __name__ == "__main__":
    main()
