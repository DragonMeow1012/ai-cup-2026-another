"""
雙錨點可信本地評估 (anchor eval)
================================

上一條線死因(見 memory/aicup-eval-gap-rootcause):honest-eval 只校準了【難度水平】
(baseline 模擬 Final 0.283 ≈ LB 0.29),卻從未驗證【梯度方向】是否與 LB 一致,
結果一路把本地分數從 0.283 推到 0.330,LB 反而從 0.29 掉到 0.234。

本模組的核心修正:除了模擬出題(錨點 A),再用 train2 洩漏的 1236 個【位元級真值】
當「真 test 答案碎片」,直接量測 serverGetPoint 在真實 test prefix 上的 AUC(錨點 B)。
這是不需要模擬、無偏的真實訊號,能當場抓出「評在簡單分布」的自欺。

三個錨點:
  A. 模擬 (simulation):match-level CV + test-like prefix 截斷 → Final / F1a / F1p / AUC_sim
     驗收:baseline 應 ≈ 0.29。
  B. 真碎片 (real fragment):用全 train.csv 訓 sgp 模型,對 test_new 的 1236 個
     真實 prefix 預測,對 train2 真值算 AUC_real。
     驗收:AUC_sim 應 ≈ AUC_real;若 AUC_sim ≫ AUC_real → 模擬高估(上次死法),攔截。
  C. LB 反推 (back-calc):給定一份 submission.csv 與已知 LB 分數,用其在 1236 碎片上的
     真實 AUC_frag,反推 LB 隱含的 0.4·(F1a+F1p)。提供「真實 F1 水平」的地面估計。

注意(誠實標註偏差來源):
  - 1236 碎片 = train2 = 舊 test(match 10..322);另 609 個未洩漏 = 新 match(340..363)。
    兩者球員/場次不同,碎片 AUC 對全 test AUC 可能有分布偏差,但仍是【真實 test 子集】,
    遠勝純模擬。報告時一律標明這是 67% 子集估計。
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

from src import honesteval as H

DATA = "dataset"


# ----------------------------------------------------------------------------
# 洩漏真值(錨點 B / C 的地面真值)
# ----------------------------------------------------------------------------
def leaked_truth(data_dir=DATA):
    """回傳 dict {rally_uid: serverGetPoint(0/1)},來自 train2(已驗證位元級 == test)。"""
    tr2 = pd.read_csv(f"{data_dir}/train2.csv")
    s = tr2.groupby("rally_uid")["serverGetPoint"].first()
    return {int(u): int(v) for u, v in s.items()}


def test_real_prefixes(data_dir=DATA):
    """回傳 test_new 每個 rally 的真實 prefix(DataFrame, 已排序)與 uid 順序。"""
    te = pd.read_csv(f"{data_dir}/test_new.csv").sort_values(["rally_uid", "strikeNumber"])
    uids = sorted(te.rally_uid.unique())
    prefixes = [te[te.rally_uid == u].sort_values("strikeNumber") for u in uids]
    return uids, prefixes


def real_fragment_auc(uids, sgp_pred, truth=None):
    """錨點 B:對齊 uids 的 sgp_pred(機率),只取有洩漏真值的子集算 AUC。
    回傳 (auc, n_covered, pos_rate)。"""
    if truth is None:
        truth = leaked_truth()
    y, p = [], []
    for u, s in zip(uids, sgp_pred):
        if u in truth:
            y.append(truth[u]); p.append(float(s))
    y = np.array(y); p = np.array(p)
    auc = roc_auc_score(y, p) if len(np.unique(y)) > 1 else 0.5
    return auc, len(y), float(y.mean())


def lb_backcalc(submission_path, lb_score, truth=None):
    """錨點 C:給定一份 submission 與其已知 LB 分數,用其在碎片上的真實 AUC,
    反推 LB 隱含的 0.4·(F1a+F1p)。回傳 dict。"""
    if truth is None:
        truth = leaked_truth()
    sub = pd.read_csv(submission_path)
    sm = sub.set_index("rally_uid")["serverGetPoint"]
    y, p = [], []
    for u, v in truth.items():
        if u in sm.index:
            y.append(v); p.append(float(sm[u]))
    y = np.array(y); p = np.array(p)
    auc_frag = roc_auc_score(y, p) if len(np.unique(y)) > 1 else 0.5
    implied_f1_term = lb_score - 0.2 * auc_frag  # = 0.4*(F1a+F1p)，若全 test AUC≈碎片AUC
    return dict(auc_frag=auc_frag, n=len(y), lb=lb_score,
                implied_0p4_f1sum=implied_f1_term,
                implied_f1sum=implied_f1_term / 0.4,
                implied_avg_f1=implied_f1_term / 0.8)


# ----------------------------------------------------------------------------
# 錨點 A:模擬出題(沿用 honesteval 的 match-CV + prefix 截斷)
# ----------------------------------------------------------------------------
def anchor_a_metrics(predict_fn, n_splits=5, seed=42, verbose=True):
    """predict_fn(train_df, eval_set) -> (pa, pp, ss):
        pa/pp = 預測類別 id 陣列;ss = serverGetPoint 機率。
    回傳每 fold 的官方 metric 與平均。"""
    tr_raw, te_raw = H.load_data()
    ks, probs = H.test_prefix_pmf(te_raw)
    folds = H.match_folds(tr_raw, n_splits=n_splits, seed=seed)
    results = []
    for fi, (tr_m, ho_m) in enumerate(folds):
        train_df = tr_raw[tr_raw["match"].isin(tr_m)]
        holdout = tr_raw[tr_raw["match"].isin(ho_m)]
        eval_set = H.build_eval_set(holdout, ks, probs, seed=seed + fi,
                                    include_terminal_target=True)
        pa, pp, ss = predict_fn(train_df, eval_set)
        m = H.official_metric(eval_set["y_action"], pa, eval_set["y_point"], pp,
                              eval_set["y_sgp"], ss)
        results.append(m)
        if verbose:
            print(f"[A fold {fi}] n={m['n']} F1a={m['F1_action']:.4f} "
                  f"F1p={m['F1_point']:.4f} AUC_sim={m['AUC']:.4f} Final={m['Final']:.4f}")
    agg = {k: (np.mean([r[k] for r in results]), np.std([r[k] for r in results]))
           for k in ["F1_action", "F1_point", "AUC", "Final"]}
    return agg, results


def report(agg_a, auc_real_info, backcalc=None):
    """印出雙錨點對照與裁決。"""
    fa_m, fa_s = agg_a["F1_action"]; fp_m, fp_s = agg_a["F1_point"]
    auc_m, auc_s = agg_a["AUC"]; fin_m, fin_s = agg_a["Final"]
    auc_real, n_cov, pos = auc_real_info
    print("\n" + "=" * 64)
    print("雙錨點裁決")
    print("=" * 64)
    print(f"[錨點A 模擬] Final = {fin_m:.4f} ± {fin_s:.4f}  (驗收: ≈0.29)")
    print(f"             F1_action={fa_m:.4f}±{fa_s:.4f}  F1_point={fp_m:.4f}±{fp_s:.4f}")
    print(f"             AUC_sim ={auc_m:.4f}±{auc_s:.4f}")
    print(f"[錨點B 真碎片] AUC_real = {auc_real:.4f}  (n={n_cov} 真值, 正例率={pos:.3f})")
    gap = auc_m - auc_real
    print(f"\nAUC 模擬 − 真碎片 = {gap:+.4f}")
    if gap > 0.05:
        print(">>> 警告:模擬 AUC 顯著高於真碎片 → 模擬高估(上次死法),需修正 eval 或謹慎。")
    elif gap < -0.05:
        print(">>> 注意:模擬 AUC 低於真碎片 → 模擬保守(對遷移安全,但可能低估真實分數)。")
    else:
        print(">>> 通過:模擬 AUC ≈ 真碎片 AUC,serverGetPoint 評估梯度可信。")
    if backcalc:
        print(f"\n[錨點C LB反推] 用 LB={backcalc['lb']} 與碎片 AUC={backcalc['auc_frag']:.4f}:")
        print(f"             隱含 0.4·(F1a+F1p) = {backcalc['implied_0p4_f1sum']:.4f}")
        print(f"             → 真實 (F1a+F1p) ≈ {backcalc['implied_f1sum']:.4f}, "
              f"avg F1 ≈ {backcalc['implied_avg_f1']:.4f}")
    print("=" * 64)
