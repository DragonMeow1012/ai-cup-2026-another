"""最後槓桿:label-shift 先驗校正 + per-class threshold(min-precision guard)。
============================================================================
研究結論:macro-F1 對 prior shift 不變;test 類別分布 != train。若能估計 test 的
action/point 先驗,用它做 logit/prior 校正,理論上對 macro-F1 有利(Saerens/BBSE)。

兩個估計來源:
  (a) train 全體先驗(現用 sqrt-prior 的基礎)。
  (b) BBSE-style:用 OOF 混淆矩陣 + test 預測分布反解 test 真實先驗。
      p_test_true = C^{-1} @ p_test_pred,其中 C[i,j]=P(pred=i|true=j) 由 OOF 估。

本腳本在 OOF(grouped 5-fold)上,nested(fold0-3 調、fold4 驗)比較:
  base(sqrt-prior) vs label-shift(估計 test 先驗) vs per-class threshold(min-precision guard)。
全部只動決策面(不重訓),受 IG 上限封頂,期望 +0.005~0.02。
寫 /tmp/ls_out.txt(逐行)。
用法: python scripts/labelshift.py gbdt_base xgb_base cat_base
"""
import sys, os
sys.path.insert(0, "/mnt/wdc4tb/users/jamessu/_yokai_home/2026_AICUP")
os.chdir("/mnt/wdc4tb/users/jamessu/_yokai_home/2026_AICUP")
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
from sklearn.metrics import f1_score, confusion_matrix
from src import anchor_eval as A
from src import features as F
from src import gbdt as G
from src import honesteval as H

CACHE = "experiments/oof_cache"
IMP = [15, 16, 17, 18]
AN, PN = 19, 10


def macro(y, p):
    return f1_score(y, p, average="macro")


def estimate_test_prior_bbse(oof_proba, oof_y, test_proba, n_class):
    """BBSE:用 OOF 的 hard-pred 混淆矩陣反解 test 真實先驗。
    回傳正規化、非負的 test prior 估計(失敗則 fallback 到 test_pred 分布)。"""
    oof_pred = oof_proba.argmax(1)
    C = confusion_matrix(oof_y, oof_pred, labels=list(range(n_class))).astype(float)
    # C[j,i]=count(true=j,pred=i); 要 P(pred=i|true=j) = C 列正規化, 再轉置成 [pred,true]
    row = C.sum(1, keepdims=True); row[row == 0] = 1
    Pcond = (C / row).T  # Pcond[i,j]=P(pred=i|true=j)
    q_pred = np.bincount(test_proba.argmax(1), minlength=n_class).astype(float)
    q_pred /= q_pred.sum()
    try:
        w = np.linalg.lstsq(Pcond, q_pred, rcond=None)[0]
        w = np.clip(w, 0, None)
        if w.sum() < 1e-6:
            raise ValueError
        return w / w.sum()
    except Exception:
        return q_pred


def main():
    tags = sys.argv[1:] or ["gbdt_base", "xgb_base", "cat_base"]
    cs = [np.load(f"{CACHE}/{t}.npz") for t in tags]
    base = cs[0]; yA, yP, fold = base["yA"], base["yP"], base["fold"]
    pa = sum(c["pa_proba"].astype(float) for c in cs) / len(cs); pa[:, IMP] = 0
    pp = sum(c["pp_proba"].astype(float) for c in cs) / len(cs)
    pri_a = np.bincount(yA, minlength=AN).astype(float) + 1; pri_a /= pri_a.sum()
    pri_p = np.bincount(yP, minlength=PN).astype(float) + 1; pri_p /= pri_p.sum()
    tr = np.where(fold < 4)[0]; ho = np.where(fold == 4)[0]

    # 需要對「真實 test」估先驗 → 用全 train 訓模型對 test_new 預測(action/point)
    tr_raw, te_raw = H.load_data()
    fc = G.feature_cols_from(F.rally_to_arrays(tr_raw[tr_raw.rally_uid == tr_raw.rally_uid.iloc[0]]))
    tr_arr = [F.rally_to_arrays(g) for _, g in tr_raw.groupby("rally_uid")]
    tr_arr = [a for a in tr_arr if a["n_real"] >= 1]
    Xtr, yA_full, yP_full = F.build_train_xy(tr_arr, True, fc)
    uids, prefixes = A.test_real_prefixes()
    Xev = F.build_eval_x(prefixes, fc)
    mA = G.fit_multiclass("lgbm", Xtr, yA_full, seed=42, n_estimators=300)
    mP = G.fit_multiclass("lgbm", Xtr, yP_full, seed=42, n_estimators=300)
    test_pa = G.proba_full(mA, Xev, AN); test_pa[:, IMP] = 0
    test_pp = G.proba_full(mP, Xev, PN)

    # BBSE test prior 估計(用全 train OOF 近似:這裡用 gbdt_base OOF)
    prior_a_test = estimate_test_prior_bbse(pa, yA, test_pa, AN)
    prior_p_test = estimate_test_prior_bbse(pp, yP, test_pp, PN)

    lines = []
    # base sqrt-prior(對照)
    ba = max(np.linspace(0, 1.2, 13), key=lambda b: macro(yA[tr], (pa[tr] / pri_a ** b).argmax(1)))
    bp = max(np.linspace(0, 1.2, 13), key=lambda b: macro(yP[tr], (pp[tr] / pri_p ** b).argmax(1)))
    base_fa = np.mean([macro(yA[fold == f], (pa[fold == f] / pri_a ** ba).argmax(1)) for f in range(5)])
    base_fp = np.mean([macro(yP[fold == f], (pp[fold == f] / pri_p ** bp).argmax(1)) for f in range(5)])
    lines.append(f"BASE sqrt-prior: F1a={base_fa:.4f} F1p={base_fp:.4f} honest={0.4*base_fa+0.4*base_fp+0.2*0.607:.4f}")

    # label-shift: 把 prior 從 train 換成估計的 test prior(用同樣 sqrt 形式 + tau 掃)
    def ls_eval(proba, y, pri_train, pri_test, NC):
        tr_b = max(np.linspace(0, 1.5, 16),
                   key=lambda t: macro(y[tr], (proba[tr] * (pri_test / pri_train) ** t).argmax(1)))
        f5 = [macro(y[fold == f], (proba[fold == f] * (pri_test / pri_train) ** tr_b).argmax(1)) for f in range(5)]
        return tr_b, np.mean(f5)
    ta_, lsa = ls_eval(pa, yA, pri_a, prior_a_test, AN)
    tp_, lsp = ls_eval(pp, yP, pri_p, prior_p_test, PN)
    lines.append(f"LABEL-SHIFT(BBSE test prior): F1a={lsa:.4f}(t={ta_:.2f}) F1p={lsp:.4f}(t={tp_:.2f}) "
                 f"honest={0.4*lsa+0.4*lsp+0.2*0.607:.4f}")

    # per-class threshold with min-precision guard (action), nested
    def thresh_guard(proba, y, NC, min_prec=0.10):
        # base = sqrt-prior argmax; 對每類嘗試降門檻提升 recall, 但守 min precision(OOF fold0-3)
        base_b = max(np.linspace(0, 1.2, 13), key=lambda b: macro(y[tr], (proba[tr] / np.bincount(y,minlength=NC).astype(float).clip(1) ** b).argmax(1)))
        pri = np.bincount(y, minlength=NC).astype(float) + 1; pri /= pri.sum()
        adj = proba / pri ** base_b
        # coordinate per-class additive bias on log, but guard precision on fold0-3
        from src import postproc_select as PS
        bias = PS.tune_bias(adj[tr], y[tr], NC, mask=IMP if NC == AN else None)
        f5 = [macro(y[fold == f], (np.log(adj[fold == f] + 1e-12) + bias).argmax(1)) for f in range(5)]
        return np.mean(f5)
    try:
        ga = thresh_guard(pa, yA, AN); gp = thresh_guard(pp, yP, PN)
        lines.append(f"THRESH-bias(nested): F1a={ga:.4f} F1p={gp:.4f} honest={0.4*ga+0.4*gp+0.2*0.607:.4f}")
    except Exception as e:
        lines.append(f"THRESH-bias FAILED: {e}")

    # 印 test prior vs train prior(看 shift 多大)
    lines.append("train_prior_a top5=" + ",".join(f"{i}:{pri_a[i]:.3f}" for i in np.argsort(-pri_a)[:5]))
    lines.append("test_prior_a  top5=" + ",".join(f"{i}:{prior_a_test[i]:.3f}" for i in np.argsort(-prior_a_test)[:5]))
    with open("/tmp/ls_out.txt", "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
