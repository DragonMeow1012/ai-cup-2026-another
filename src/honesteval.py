"""
可信本地評估 (honest local evaluation)
=====================================

設計動機(見 memory/aicup-eval-gap-rootcause):
前一條實驗線本地 0.4976 但 LB 0.2342,死因是本地 val 的「條件分布」跟 LB 完全不同——
它把近乎完整的 rally 餵給模型(serverGetPoint head 因此 AUC 0.99 假象),又把 F1 評在
rally 結尾拍(好猜)。真實 test 只給很短的 prefix(中位數 2 拍),要預測 rally 早期的下一拍。

本模組嚴格複刻 LB 的出題方式:
1. 以 match 為單位 hold out(train/test 的 match 互斥,random rally split 會洩漏球員風格)。
2. 把 hold-out rally 截斷成 prefix,prefix 長度分布對齊真實 test_new.csv。
3. 每個 rally 只預測「一個」next-stroke(第 k+1 真實拍)的 actionId/pointId,
   serverGetPoint head 只能看 prefix(杜絕結尾洩漏)。
4. 官方 metric:Final = 0.4·macroF1(action) + 0.4·macroF1(point) + 0.2·AUC(serverGetPoint)。

驗收標準:把官方 baseline 跑過這套 eval,Final 必須 ≈ 0.29(LB 實測)。
"""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import KFold

KEY = ["rally_uid", "strikeNumber"]


def load_data(data_dir="dataset"):
    tr = pd.read_csv(f"{data_dir}/train.csv").sort_values(KEY).reset_index(drop=True)
    te = pd.read_csv(f"{data_dir}/test_new.csv").sort_values(KEY).reset_index(drop=True)
    return tr, te


def strip_end_marker(df):
    """剝掉每個 rally 最後一列的結束標記(actionId==0 & pointId==0)。
    回傳只含真實拍的 dataframe。"""
    df = df.sort_values(KEY)
    last_idx = df.groupby("rally_uid").tail(1).index
    is_marker = pd.Series(False, index=df.index)
    is_marker.loc[last_idx] = ((df.loc[last_idx, "actionId"] == 0) &
                               (df.loc[last_idx, "pointId"] == 0)).values
    return df[~is_marker].copy()


def test_prefix_pmf(test_df):
    """真實 test 的 prefix 長度(= 每 rally 給到的最大 strikeNumber)分布。
    回傳 (ks, probs):ks 是長度值,probs 是對應機率。"""
    lens = test_df.groupby("rally_uid")["strikeNumber"].max().values
    vals, cnts = np.unique(lens, return_counts=True)
    return vals.astype(int), (cnts / cnts.sum())


def sample_prefix_len(n_real, ks, probs, rng):
    """為一個有 n_real 個真實拍的 rally,從 test pmf 抽一個 prefix 長度 k(1<=k<=n_real-1)。
    把 pmf 限制在合法範圍內再正規化,確保 prefix 邊際分布貼近 test 又不超過 rally 長度。"""
    upper = n_real - 1
    if upper < 1:
        return None
    mask = ks <= upper
    if not mask.any():
        return 1
    p = probs[mask].astype(float)
    p = p / p.sum()
    return int(rng.choice(ks[mask], p=p))


def build_eval_set(holdout_full_df, ks, probs, seed=0, min_real=1,
                   include_terminal_target=True):
    """把 hold-out rally 截斷成 (prefix, target) 評估樣本,嚴格複刻 test 出題。

    輸入 holdout_full_df 是**含結束標記列**的原始 rally(不要先剝)。
    結束標記 = 該 rally pointId==0 且為末列(actionId 可能非 0,記錄終結拍球種)。

    出題協定(對齊真實 test):
      - prefix 只用「真實拍」(剝掉結束標記列),長度 k 抽自 test prefix 長度分布,1<=k<=R。
        (test prefix 末列 pointId==0 僅 0.6%,故 prefix 視為不含結束拍)
      - 預測標的 = 完整序列(含結束拍)第 k+1 拍:
          k < R  → 標的是真實拍(pointId 非 0)
          k == R → 標的是結束拍(pointId==0,actionId=終結球種) ← include_terminal_target=True 才納入
      - serverGetPoint 是 rally-level 標的,模型只能看 prefix。

    回傳 dict: prefixes, uids, y_action, y_point, y_sgp, k_used, is_terminal
    """
    rng = np.random.default_rng(seed)
    prefixes, uids, y_action, y_point, y_sgp, k_used, is_term = [], [], [], [], [], [], []
    for uid, g_full in holdout_full_df.groupby("rally_uid"):
        g_full = g_full.sort_values("strikeNumber").reset_index(drop=True)
        # 找結束拍:末列且 pointId==0
        has_term = bool(g_full["pointId"].iloc[-1] == 0)
        g_real = g_full.iloc[:-1] if has_term else g_full
        R = len(g_real)
        if R < min_real:
            continue
        # prefix 長度 k:1..R(k==R 時下一拍是結束拍)
        upper = R if (has_term and include_terminal_target) else R - 1
        if upper < 1:
            continue
        mask = ks <= upper
        if not mask.any():
            k = 1
        else:
            p = probs[mask].astype(float); p = p / p.sum()
            k = int(rng.choice(ks[mask], p=p))
        prefix = g_real.iloc[:k]
        target = g_full.iloc[k]  # 完整序列第 k+1 拍(可能是結束拍)
        prefixes.append(prefix)
        uids.append(uid)
        y_action.append(int(target["actionId"]))
        y_point.append(int(target["pointId"]))
        y_sgp.append(int(g_full["serverGetPoint"].iloc[0]))
        k_used.append(k)
        is_term.append(bool(k == R and has_term))
    return dict(
        prefixes=prefixes, uids=np.array(uids),
        y_action=np.array(y_action), y_point=np.array(y_point),
        y_sgp=np.array(y_sgp), k_used=np.array(k_used),
        is_terminal=np.array(is_term),
    )


def official_metric(y_action, p_action, y_point, p_point, y_sgp, s_sgp):
    """官方分數。p_action/p_point 是預測的「類別 id」(非機率);s_sgp 是 serverGetPoint 的機率/分數。
    macro-F1 用 sklearn 預設(對 y_true ∪ y_pred 出現的類別平均),與 baseline code.py 一致。"""
    f1a = f1_score(y_action, p_action, average="macro") if len(y_action) else 0.0
    f1p = f1_score(y_point, p_point, average="macro") if len(y_point) else 0.0
    auc = roc_auc_score(y_sgp, s_sgp) if len(np.unique(y_sgp)) > 1 else 0.5
    final = 0.4 * f1a + 0.4 * f1p + 0.2 * auc
    return dict(F1_action=f1a, F1_point=f1p, AUC=auc, Final=final, n=len(y_action))


def match_folds(train_df, n_splits=5, seed=42):
    """以 match 為單位的 KFold。回傳 list[(train_matches, holdout_matches)]。"""
    matches = np.sort(train_df["match"].unique())
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = []
    for tr_i, ho_i in kf.split(matches):
        folds.append((set(matches[tr_i]), set(matches[ho_i])))
    return folds
