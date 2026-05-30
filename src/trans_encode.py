"""
優化#6:轉移機率編碼特徵 (transition target-encoding)
=====================================================
動機:GBDT 用 categorical split 很難自己重建完整的「下一拍轉移矩陣」。
直接把『給定 context 的下一拍經驗機率』算好餵進去,等於把序列先驗送到手上。

context → next 的條件機率(訓練 fold 內統計,Dirichlet 平滑;套到 holdout,
match 互斥天然不洩漏)。加入的特徵(每列幾個純量,不爆維度):
  action 目標:
    te_a1_top / te_a1_topcls / te_a1_ent   ← P(next_a | last_action)
    te_a2_top                              ← P(next_a | last_action, last_spin)
    te_a3_top                              ← P(next_a | last_action, strikeId)
  point 目標:
    te_p1_top / te_p1_topcls               ← P(next_p | last_point, next_striker_hand)
    te_p2_top                              ← P(next_p | last_action, last_point)

可開關:trans=False → 不加(fall back base)。建 OOF 快取供 lab.py 比較。
用法:
  python -m src.trans_encode --tag gbdt_te --backend lgbm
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
ALPHA = 1.0  # Dirichlet 平滑


class TransTable:
    """從訓練 arrays 學 context→next 條件機率,提供 query。"""
    def __init__(self, n_class):
        self.n_class = n_class
        self.tab = {}   # key tuple -> count vector (n_class,)
    def add(self, key, nxt):
        v = self.tab.get(key)
        if v is None:
            v = np.zeros(self.n_class); self.tab[key] = v
        v[nxt] += 1
    def query(self, key):
        v = self.tab.get(key)
        if v is None:
            return None
        p = (v + ALPHA) / (v.sum() + ALPHA * self.n_class)
        return p


def fit_tables(tr_arr):
    """掃訓練 rally 所有切點,累積各 context 的下一拍計數。"""
    A1, A2, A3 = TransTable(AN), TransTable(AN), TransTable(AN)
    P1, P2 = TransTable(PN), TransTable(PN)
    for a in tr_arr:
        R = a["n_real"]
        if R < 1:
            continue
        kmax = R if a["has_term"] else R - 1
        act, pt, sp, sk, hand = (a["actionId"], a["pointId"], a["spinId"],
                                 a["strikeId"], a["handId"])
        gpo, gp = a["gamePlayerOtherId"], a["gamePlayerId"]
        for k in range(1, kmax + 1):
            i = k - 1
            na, npt = int(act[k]), int(pt[k])
            la, lp, lsp, lsk = int(act[i]), int(pt[i]), int(sp[i]), int(sk[i])
            # next striker hand
            ns = gpo[i]; m = gp[:k] == ns
            nh = int(hand[:k][m][-1]) if m.any() else -1
            A1.add((la,), na); A2.add((la, lsp), na); A3.add((la, lsk), na)
            P1.add((lp, nh), npt); P2.add((la, lp), npt)
    return A1, A2, A3, P1, P2


def trans_feats(arr, k, tabs):
    A1, A2, A3, P1, P2 = tabs
    i = k - 1
    la, lp, lsp, lsk = (int(arr["actionId"][i]), int(arr["pointId"][i]),
                        int(arr["spinId"][i]), int(arr["strikeId"][i]))
    ns = arr["gamePlayerOtherId"][i]; m = arr["gamePlayerId"][:k] == ns
    nh = int(arr["handId"][:k][m][-1]) if m.any() else -1
    f = {}
    p = A1.query((la,))
    if p is not None:
        f["te_a1_top"] = float(p.max()); f["te_a1_topcls"] = int(p.argmax())
        f["te_a1_ent"] = float(-(p * np.log(p + 1e-12)).sum())
    else:
        f["te_a1_top"] = -1.0; f["te_a1_topcls"] = -1; f["te_a1_ent"] = -1.0
    for nm, tab, key in [("te_a2_top", A2, (la, lsp)), ("te_a3_top", A3, (la, lsk))]:
        p = tab.query(key); f[nm] = float(p.max()) if p is not None else -1.0
    p = P1.query((lp, nh))
    if p is not None:
        f["te_p1_top"] = float(p.max()); f["te_p1_topcls"] = int(p.argmax())
    else:
        f["te_p1_top"] = -1.0; f["te_p1_topcls"] = -1
    p = P2.query((la, lp)); f["te_p2_top"] = float(p.max()) if p is not None else -1.0
    return f


def augment(X, arrs_with_k, tabs):
    """對齊 X 的列順序,逐列加 trans 特徵。arrs_with_k = list of (arr, k)。"""
    rows = [trans_feats(a, k, tabs) for a, k in arrs_with_k]
    add = pd.DataFrame(rows, index=X.index)
    return pd.concat([X, add], axis=1)


def build_xy_with_meta(tr_arr):
    rows, yA, yP, meta = [], [], [], []
    for a in tr_arr:
        R = a["n_real"]
        if R < 1:
            continue
        kmax = R if a["has_term"] else R - 1
        for k in range(1, kmax + 1):
            rows.append(F.make_features(a, k))
            yA.append(int(a["actionId"][k])); yP.append(int(a["pointId"][k]))
            meta.append((a, k))
    return pd.DataFrame(rows), np.array(yA), np.array(yP), meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--backend", default="lgbm")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n_estimators", type=int, default=300)
    ap.add_argument("--no_trans", action="store_true")
    args = ap.parse_args()

    tr_raw, te_raw = H.load_data()
    pmf, probs = H.test_prefix_pmf(te_raw)
    base_fc = G.feature_cols_from(F.rally_to_arrays(tr_raw[tr_raw.rally_uid == tr_raw.rally_uid.iloc[0]]))
    folds = H.match_folds(tr_raw, n_splits=args.folds, seed=args.seed)
    D = {k: [] for k in ["pa_proba", "pp_proba", "ss", "yA", "yP", "ysgp", "uid", "fold"]}
    log = []
    for fi, (tr_m, ho_m) in enumerate(folds):
        tdf = tr_raw[tr_raw.match.isin(tr_m)]
        ho = tr_raw[tr_raw.match.isin(ho_m)]
        es = H.build_eval_set(ho, pmf, probs, seed=args.seed + fi, include_terminal_target=True)
        tr_arr = [F.rally_to_arrays(g) for _, g in tdf.groupby("rally_uid")]
        tr_arr = [a for a in tr_arr if a["n_real"] >= 1]
        Xtr, yA, yP, meta = build_xy_with_meta(tr_arr)
        Xtr = Xtr.reindex(columns=base_fc, fill_value=-1)
        Xsgp, ysgp = G.build_sgp_xy(tr_arr, base_fc)

        # eval 特徵
        Xev = F.build_eval_x(es["prefixes"], base_fc)
        ev_meta = []
        for prefix in es["prefixes"]:
            g = prefix.sort_values("strikeNumber")
            arr = {c: g[c].to_numpy() for c in
                   ["strikeNumber", "strikeId", "actionId", "pointId", "spinId", "strengthId",
                    "handId", "positionId", "scoreSelf", "scoreOther",
                    "gamePlayerId", "gamePlayerOtherId", "sex"]}
            ev_meta.append((arr, len(g)))

        if not args.no_trans:
            tabs = fit_tables(tr_arr)
            Xtr = augment(Xtr, meta, tabs)
            Xev = augment(Xev, ev_meta, tabs)
        fc = list(Xtr.columns)
        Xev = Xev.reindex(columns=fc, fill_value=-1)

        mA = G.fit_multiclass(args.backend, Xtr, yA, seed=args.seed, n_estimators=args.n_estimators)
        mP = G.fit_multiclass(args.backend, Xtr, yP, seed=args.seed, n_estimators=args.n_estimators)
        mS = G.fit_binary(args.backend, Xsgp, ysgp, seed=args.seed, n_estimators=args.n_estimators)
        paP = G.proba_full(mA, Xev, AN); ppP = G.proba_full(mP, Xev, PN)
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
    with open("/tmp/te_out.txt", "w") as f:
        f.write(f"tag={args.tag} trans={not args.no_trans} n_feat={len(fc)} | "
                f"F1a={fa:.4f}+/-{fas:.4f} F1p={fp:.4f}+/-{fps:.4f} AUC={au:.4f} "
                f"Final={0.4*fa+0.4*fp+0.2*au:.4f} | saved {path}\n")


if __name__ == "__main__":
    main()
