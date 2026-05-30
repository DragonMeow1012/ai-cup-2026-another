"""
逐拍特徵建構器 (prefix → feature vector)
=========================================
核心原則:train(每個切點)與 eval(抽樣切點)、test(真實 prefix)共用同一函式,
杜絕 train/eval/test 之間的特徵 skew。

一個樣本 = 一個 rally 的「前 k 真實拍」(prefix),標的 = 第 k+1 拍(可能是結束拍)。

資料模型(對齊 honesteval):
- 一個 rally 的完整序列 = 真實拍 ×R + (可選)結束拍 ×1(末列 pointId==0)。
- prefix 只用真實拍 index 0..k-1(k<=R)。
- 標的 = 完整序列 index k:k<R → 真實拍;k==R → 結束拍(actionId=終結球種, pointId=0)。

特徵設計依據(scripts/diag_transition.py):
- strikeId 是 next-action 最強訊號;球種轉移有對角性 → lag 特徵
- prefix 長度 k 與 last strikeNumber 是【合法】特徵(test 看得到 prefix)
- pointId 編碼依接球方左右手而變(官方)→ 下一拍擊球者 handId
- 比分壓力、性別、聚合統計
不使用:raw gamePlayerId(train/test 球員互斥,無法泛化)。
"""
import numpy as np
import pandas as pd

ACTION_CLASSES = list(range(19))
POINT_CLASSES = list(range(10))


def rally_to_arrays(g_full):
    """把一個 rally(完整、已排序、含結束拍)轉成 numpy dict + n_real。
    結束拍 = 末列 pointId==0。同時帶 uid 與 serverGetPoint(若有)。"""
    g_full = g_full.sort_values("strikeNumber")
    pid = g_full["pointId"].to_numpy()
    has_term = len(pid) > 0 and pid[-1] == 0
    n_real = len(pid) - 1 if has_term else len(pid)
    d = {c: g_full[c].to_numpy() for c in
         ["strikeNumber", "strikeId", "actionId", "pointId", "spinId", "strengthId",
          "handId", "positionId", "scoreSelf", "scoreOther",
          "gamePlayerId", "gamePlayerOtherId", "sex"]}
    d["n_real"] = max(n_real, 0)
    d["has_term"] = bool(has_term)
    d["uid"] = int(g_full["rally_uid"].iloc[0])
    d["sgp"] = int(g_full["serverGetPoint"].iloc[0]) if "serverGetPoint" in g_full.columns else -1
    return d


def make_features(arr, k):
    """從 prefix(真實拍 index 0..k-1)建特徵。k>=1 且 k<=n_real。"""
    i = k - 1
    f = {}
    n = k

    f["prefix_len"] = n
    f["last_strikeNumber"] = int(arr["strikeNumber"][i])
    f["is_serve_only"] = int(n == 1)
    f["is_first_two"] = int(n <= 2)
    f["log_prefix_len"] = float(np.log1p(n))

    for c in ["strikeId", "actionId", "pointId", "spinId", "strengthId", "handId", "positionId"]:
        f[f"last_{c}"] = int(arr[c][i])

    for lag in [1, 2]:
        j = i - lag
        for c in ["actionId", "pointId", "spinId", "strengthId", "strikeId"]:
            f[f"lag{lag}_{c}"] = int(arr[c][j]) if j >= 0 else -1

    next_striker = arr["gamePlayerOtherId"][i]
    mask_self = arr["gamePlayerId"][:k] == next_striker
    f["next_striker_hand"] = int(arr["handId"][:k][mask_self][-1]) if mask_self.any() else -1
    f["next_is_third_plus"] = int(arr["strikeId"][i] in (2, 4))

    ss, so = int(arr["scoreSelf"][i]), int(arr["scoreOther"][i])
    f["scoreSelf"] = ss
    f["scoreOther"] = so
    f["score_diff"] = ss - so
    f["score_sum"] = ss + so
    f["is_deuce"] = int(ss >= 10 and so >= 10 and abs(ss - so) <= 1)
    f["is_game_point"] = int(max(ss, so) >= 10 and abs(ss - so) >= 1)
    f["sex"] = int(arr["sex"][i])

    a_pre = arr["actionId"][:k]
    p_pre = arr["pointId"][:k]
    sp_pre = arr["spinId"][:k]
    st_pre = arr["strengthId"][:k]
    f["n_distinct_action"] = int(len(np.unique(a_pre)))
    f["n_distinct_point"] = int(len(np.unique(p_pre)))
    f["mean_spin"] = float(sp_pre.mean())
    f["max_strength"] = int(st_pre.max())
    f["mean_strength"] = float(st_pre.mean())
    for a in [1, 10, 13, 6, 2, 5, 11]:
        f[f"cnt_a{a}"] = int((a_pre == a).sum())
    for p in [9, 8, 7, 5]:
        f[f"cnt_p{p}"] = int((p_pre == p).sum())

    # --- 交互特徵(GBDT 吃 categorical 組合;領域知識:球種×旋轉、落點×手、strikeId×球種)---
    la, lp, lsp, lst, lsk, lh = (int(arr["actionId"][i]), int(arr["pointId"][i]),
                                 int(arr["spinId"][i]), int(arr["strengthId"][i]),
                                 int(arr["strikeId"][i]), int(arr["handId"][i]))
    f["x_action_spin"] = la * 10 + lsp          # 球種×旋轉
    f["x_action_strike"] = la * 10 + lsk        # 球種×板位(發/接/第三板)
    f["x_point_hand"] = lp * 10 + lh            # 落點×持拍手(官方:落點編碼依左右手)
    f["x_point_nexthand"] = lp * 10 + f["next_striker_hand"]  # 落點×下一拍擊球者手
    f["x_action_point"] = la * 10 + lp          # 當前球種×落點
    f["x_strike_spin"] = lsk * 10 + lsp
    # lag-1 transition bigram
    j = i - 1
    if j >= 0:
        f["x_bigram_action"] = int(arr["actionId"][j]) * 19 + la
        f["x_bigram_point"] = int(arr["pointId"][j]) * 10 + lp
    else:
        f["x_bigram_action"] = -1
        f["x_bigram_point"] = -1
    return f


def build_train_xy(rally_arrays_list, include_terminal_target=True, feature_cols=None):
    """訓練資料:對每個 rally 取所有合法切點 k(1..n_real),標的=完整序列第 k+1 拍。
    k==n_real 時標的是結束拍(僅 include_terminal_target=True 才納入)。"""
    rows, yA, yP = [], [], []
    for arr in rally_arrays_list:
        R = arr["n_real"]
        if R < 1:
            continue
        kmax = R if (arr["has_term"] and include_terminal_target) else R - 1
        for k in range(1, kmax + 1):
            rows.append(make_features(arr, k))
            yA.append(int(arr["actionId"][k]))   # 完整序列 index k
            yP.append(int(arr["pointId"][k]))
    X = pd.DataFrame(rows)
    if feature_cols is not None:
        X = X.reindex(columns=feature_cols, fill_value=-1)
    return X, np.array(yA), np.array(yP)


def build_eval_x(eval_prefixes, feature_cols):
    """eval/test:每個 prefix(DataFrame,全部視為真實拍 1..k)建一列特徵。
    用同一 make_features,k=prefix 長度。不做結束拍偵測(prefix 本來就只含真實拍)。"""
    rows = []
    for prefix in eval_prefixes:
        g = prefix.sort_values("strikeNumber")
        arr = {c: g[c].to_numpy() for c in
               ["strikeNumber", "strikeId", "actionId", "pointId", "spinId", "strengthId",
                "handId", "positionId", "scoreSelf", "scoreOther",
                "gamePlayerId", "gamePlayerOtherId", "sex"]}
        k = len(g)
        rows.append(make_features(arr, k))
    X = pd.DataFrame(rows).reindex(columns=feature_cols, fill_value=-1)
    return X
