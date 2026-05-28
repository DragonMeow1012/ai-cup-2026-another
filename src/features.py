"""Per-rally hand-crafted features for the LightGBM / CatBoost tabular branch.

Each row = one (rally_uid, known_len) sample. The target is the *next* stroke's
action/point/rally, predicted from features summarising the visible history.

Feature groups
--------------
1. Identifiers: rally_uid (not used), sex, match, numberGame, rally_id.
2. Length: known_len, log_known_len, is_serve_only (k=1), is_first_two (k<=2).
3. Score: scoreSelf_last, scoreOther_last, score_diff_last, score_sum_last,
   is_deuce (sum>=20), is_game_point (max>=10 and |diff|<=1).
4. Player IDs: player_self_last, player_other_last, player_first_serve.
5. Last-stroke attributes: handId_last, strengthId_last, spinId_last, pointId_last,
   actionId_last, positionId_last, strikeId_last.
6. Lag features (1..3): actionId_lagk, pointId_lagk, spinId_lagk, strengthId_lagk.
7. Bigrams: (actionId_last, actionId_prev), (pointId_last, pointId_prev).
8. Counts / histograms over the visible window:
   - cnt_action_c for c in [0..18]
   - cnt_point_c for c in [0..9]
   - cnt_spin_c, cnt_strength_c, cnt_strike_c
9. Aggregated last-K stats: mean/max/min of strength, spin over last K.
10. Cross / interaction features: opponent_hand x self_spin, etc.

For train: build samples for k in 1..L-1 (predict stroke k+1).
For test: build sample for k = L (predict stroke L+1, the unseen one).
"""
from __future__ import annotations
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Class spaces (built from train).
ACTION_VALUES = list(range(19))    # 0..18
POINT_VALUES = list(range(10))     # 0..9
SPIN_VALUES = list(range(6))       # 0..5
STRENGTH_VALUES = list(range(4))   # 0..3
STRIKE_VALUES = [1, 2, 4]
HAND_VALUES = [0, 1, 2]
POSITION_VALUES = [0, 1, 2, 3]


def _count_histogram(series: np.ndarray, vals: List[int], prefix: str) -> Dict[str, int]:
    out = {f"{prefix}{v}": 0 for v in vals}
    if len(series):
        u, c = np.unique(series, return_counts=True)
        for vv, cc in zip(u, c):
            if int(vv) in vals:
                out[f"{prefix}{int(vv)}"] = int(cc)
    return out


def _safe_get(arr: np.ndarray, idx: int, default: int = -1) -> int:
    if 0 <= idx < len(arr):
        return int(arr[idx])
    return default


def rally_features_at(g: pd.DataFrame, known_len: int) -> Dict[str, float]:
    """Build a feature dict from the first `known_len` strokes of rally `g`.
    Assumes `g` is sorted by strikeNumber.
    """
    g = g.iloc[:known_len]
    feats: Dict[str, float] = {}
    feats["sex"] = int(g["sex"].iloc[0])
    feats["match"] = int(g["match"].iloc[0])
    feats["numberGame"] = int(g["numberGame"].iloc[0])
    feats["rally_id"] = int(g["rally_id"].iloc[0])
    feats["known_len"] = int(known_len)
    feats["log_known_len"] = float(np.log1p(known_len))
    feats["is_serve_only"] = int(known_len == 1)
    feats["is_first_two"] = int(known_len <= 2)
    feats["scoreSelf_last"] = int(g["scoreSelf"].iloc[-1])
    feats["scoreOther_last"] = int(g["scoreOther"].iloc[-1])
    s_self = int(g["scoreSelf"].iloc[-1]); s_other = int(g["scoreOther"].iloc[-1])
    feats["score_diff_last"] = s_self - s_other
    feats["score_sum_last"] = s_self + s_other
    feats["is_deuce"] = int(min(s_self, s_other) >= 10)
    feats["is_game_point"] = int(max(s_self, s_other) >= 10 and abs(s_self - s_other) <= 1)
    feats["player_self_last"] = int(g["gamePlayerId"].iloc[-1])
    feats["player_other_last"] = int(g["gamePlayerOtherId"].iloc[-1])
    feats["player_first_serve"] = int(g["gamePlayerId"].iloc[0])
    feats["handId_last"] = int(g["handId"].iloc[-1])
    feats["handId_other_last"] = int(g["handId"].iloc[-1])  # opponent of last striker
    feats["strengthId_last"] = int(g["strengthId"].iloc[-1])
    feats["spinId_last"] = int(g["spinId"].iloc[-1])
    feats["pointId_last"] = int(g["pointId"].iloc[-1])
    feats["actionId_last"] = int(g["actionId"].iloc[-1])
    feats["positionId_last"] = int(g["positionId"].iloc[-1])
    feats["strikeId_last"] = int(g["strikeId"].iloc[-1])
    a = g["actionId"].values; p = g["pointId"].values; sp = g["spinId"].values
    st = g["strengthId"].values; sk = g["strikeId"].values
    for k in [1, 2, 3]:
        feats[f"actionId_lag{k}"] = _safe_get(a, len(a) - 1 - k)
        feats[f"pointId_lag{k}"]  = _safe_get(p, len(p) - 1 - k)
        feats[f"spinId_lag{k}"]   = _safe_get(sp, len(sp) - 1 - k)
        feats[f"strengthId_lag{k}"] = _safe_get(st, len(st) - 1 - k)
    feats["action_bigram_last"] = feats["actionId_last"] * 32 + feats["actionId_lag1"]
    feats["point_bigram_last"]  = feats["pointId_last"] * 16 + feats["pointId_lag1"]
    feats.update(_count_histogram(a, ACTION_VALUES, "cnt_a"))
    feats.update(_count_histogram(p, POINT_VALUES, "cnt_p"))
    feats.update(_count_histogram(sp, SPIN_VALUES, "cnt_sp"))
    feats.update(_count_histogram(st, STRENGTH_VALUES, "cnt_st"))
    feats.update(_count_histogram(sk, STRIKE_VALUES, "cnt_sk"))
    feats["mean_strength"] = float(np.mean(st)) if len(st) else 0.0
    feats["mean_spin"]     = float(np.mean(sp)) if len(sp) else 0.0
    feats["max_strength"]  = int(np.max(st)) if len(st) else 0
    feats["distinct_actions"] = int(len(np.unique(a)))
    feats["distinct_points"]  = int(len(np.unique(p)))
    # Identify striker side: stroke k+1 is the opponent of stroke k.
    feats["next_striker"]     = int(g["gamePlayerOtherId"].iloc[-1])
    feats["next_receiver"]    = int(g["gamePlayerId"].iloc[-1])
    feats["next_hand"]        = int(g["handId"].iloc[-1])  # we don't know, proxy
    feats["next_is_serve"]    = int(known_len == 0)
    feats["next_is_receive"]  = int(known_len == 1)
    return feats


def compute_player_stats(train_df: pd.DataFrame, drop_end_marker: bool = True) -> Dict[str, Dict[int, np.ndarray]]:
    """Per-player action/point distribution + win_rate, computed from train.
    Vectorised: drops the per-rally end-marker using a boolean mask (no groupby+apply).
    """
    df = train_df.sort_values(["rally_uid", "strikeNumber"]).reset_index(drop=True)
    if drop_end_marker:
        max_sn = df.groupby("rally_uid")["strikeNumber"].transform("max")
        df = df[df["strikeNumber"] < max_sn].reset_index(drop=True)
    pids = df["gamePlayerId"].values
    aids = df["actionId"].clip(0, 18).values
    pids_u = np.unique(pids)
    pts = df["pointId"].clip(0, 9).values
    srv = df["serverGetPoint"].values.astype(np.float64)
    action_dist = {}; point_dist = {}; win_rate = {}
    global_a = np.bincount(aids, minlength=19).astype(np.float64)
    global_a /= max(global_a.sum(), 1)
    global_p = np.bincount(pts, minlength=10).astype(np.float64)
    global_p /= max(global_p.sum(), 1)
    # Pre-sort by gamePlayerId for fast slicing
    order = np.argsort(pids, kind="stable")
    pids_s = pids[order]; aids_s = aids[order]; pts_s = pts[order]; srv_s = srv[order]
    starts = np.searchsorted(pids_s, pids_u, side="left")
    ends = np.searchsorted(pids_s, pids_u, side="right")
    for pid, s, e in zip(pids_u, starts, ends):
        a = np.bincount(aids_s[s:e], minlength=19).astype(np.float64)
        p = np.bincount(pts_s[s:e], minlength=10).astype(np.float64)
        if a.sum() > 0:
            a /= a.sum()
        if p.sum() > 0:
            p /= p.sum()
        action_dist[int(pid)] = a
        point_dist[int(pid)] = p
        win_rate[int(pid)] = float(srv_s[s:e].mean())
    return {"action": action_dist, "point": point_dist, "win_rate": win_rate,
            "_global_action": global_a, "_global_point": global_p}


def _player_lookup(pid: int, stats: Dict[str, np.ndarray], key: str) -> np.ndarray:
    if key in ("action", "point"):
        d = stats[key]
        if int(pid) in d:
            return d[int(pid)]
        return stats[f"_global_{key}"]
    if key == "win_rate":
        return stats["win_rate"].get(int(pid), 0.55)
    raise ValueError(key)


def _flatten_player_dists(feats: Dict[str, float], pid: int, stats: Dict[str, np.ndarray],
                          prefix: str):
    a = _player_lookup(pid, stats, "action")
    p = _player_lookup(pid, stats, "point")
    wr = _player_lookup(pid, stats, "win_rate")
    for i, v in enumerate(a):
        feats[f"{prefix}_a{i}"] = float(v)
    for i, v in enumerate(p):
        feats[f"{prefix}_p{i}"] = float(v)
    feats[f"{prefix}_wr"] = float(wr)


def build_train_table(train_df: pd.DataFrame, drop_end_marker: bool = True,
                      player_stats: Optional[Dict] = None,
                      ) -> Tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """For each rally, emit one row per (rally_uid, k=1..L_eff-1).
    Returns (features, y_action, y_point, y_server).
    """
    rows, ya, yp, ys = [], [], [], []
    for uid, g in train_df.sort_values(["rally_uid", "strikeNumber"]).groupby("rally_uid", sort=False):
        g = g.sort_values("strikeNumber")
        srv = int(g["serverGetPoint"].iloc[0])
        if drop_end_marker:
            g = g.iloc[:-1]
        L = len(g)
        for k in range(1, L):  # known_len = k, predicting stroke k+1 (index k)
            feats = rally_features_at(g, k)
            feats["rally_uid"] = uid
            if player_stats is not None:
                _flatten_player_dists(feats, int(feats["player_self_last"]),
                                      player_stats, "ps")
                _flatten_player_dists(feats, int(feats["player_other_last"]),
                                      player_stats, "po")
            rows.append(feats)
            ya.append(int(g["actionId"].iloc[k]))
            yp.append(int(g["pointId"].iloc[k]))
            ys.append(srv)
    df = pd.DataFrame(rows)
    return df, pd.Series(ya), pd.Series(yp), pd.Series(ys)


def build_test_table(test_df: pd.DataFrame, player_stats: Optional[Dict] = None
                     ) -> Tuple[pd.DataFrame, np.ndarray]:
    """Build test features: one row per rally, using the full visible history."""
    rows, uids = [], []
    for uid, g in test_df.sort_values(["rally_uid", "strikeNumber"]).groupby("rally_uid", sort=False):
        g = g.sort_values("strikeNumber")
        L = len(g)
        feats = rally_features_at(g, L)
        feats["rally_uid"] = uid
        if player_stats is not None:
            _flatten_player_dists(feats, int(feats["player_self_last"]),
                                  player_stats, "ps")
            _flatten_player_dists(feats, int(feats["player_other_last"]),
                                  player_stats, "po")
        rows.append(feats); uids.append(uid)
    return pd.DataFrame(rows), np.array(uids, dtype=np.int64)
