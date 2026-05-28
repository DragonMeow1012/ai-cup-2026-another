"""Data loading and rally tensor packing.

Convention
----------
- Input rally has rows ordered by `strikeNumber`.
- For next-stroke prediction we use the standard shift:
    X[t] = features at stroke t (1..T-1)
    y_action[t] = actionId of stroke t+1 (the *next* stroke)
    y_point [t] = pointId  of stroke t+1
- Rally-level label: serverGetPoint (constant within a rally).
- All categorical IDs are remapped to start at 1 so that 0 is the padding token.
- Lengths are returned so pack_padded / attention masks can be built.

Test-time
---------
For test rallies we observe strokes 1..n-1; we encode the full rally and read out the
prediction at position L-1 (last visible stroke) to obtain stroke n.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


# Categorical token features per stroke (extend cautiously: each adds an embedding).
# Note: pointId & actionId here are *current* stroke values (history), the LABELS are shifted.
DEFAULT_FEATURES: List[str] = [
    "sex", "handId", "strengthId", "spinId",
    "pointId", "actionId", "positionId",
    "strikeId", "scoreSelf", "scoreOther", "strikeNumber",
]

# Player ID features (separate because cardinality is high).
PLAYER_FEATURES: List[str] = ["gamePlayerId", "gamePlayerOtherId"]

PAD = 0
IGN = -100  # ignore_index for CE


@dataclass
class FeatureSpec:
    """Holds per-feature vocab built from TRAIN only. Test values outside the vocab
    are mapped to 0 (pad/unk)."""
    cat_features: List[str] = field(default_factory=lambda: list(DEFAULT_FEATURES))
    player_features: List[str] = field(default_factory=lambda: list(PLAYER_FEATURES))
    vocab: Dict[str, np.ndarray] = field(default_factory=dict)  # name -> sorted unique values
    n_action: int = 0
    n_point: int = 0
    action_classes: np.ndarray = field(default_factory=lambda: np.array([]))
    point_classes: np.ndarray = field(default_factory=lambda: np.array([]))
    score_clip: int = 25
    strike_clip: int = 40

    def fit(self, train_df: pd.DataFrame) -> "FeatureSpec":
        for c in self.cat_features + self.player_features:
            vals = train_df[c]
            if c == "strikeNumber":
                vals = vals.clip(0, self.strike_clip)
            if c in ("scoreSelf", "scoreOther"):
                vals = vals.clip(0, self.score_clip)
            self.vocab[c] = np.sort(vals.unique())
        ac = np.sort(train_df["actionId"].unique())
        pc = np.sort(train_df["pointId"].unique())
        self.action_classes = ac
        self.point_classes = pc
        self.n_action = len(ac)
        self.n_point = len(pc)
        return self

    def vocab_size(self, c: str) -> int:
        # +1 for PAD/UNK at index 0
        return int(len(self.vocab[c])) + 1

    def encode_column(self, series: pd.Series, c: str) -> np.ndarray:
        if c == "strikeNumber":
            series = series.clip(0, self.strike_clip)
        if c in ("scoreSelf", "scoreOther"):
            series = series.clip(0, self.score_clip)
        # +1 to keep 0 as PAD/UNK; unseen categories -> NaN -> -1 -> +1 = 0 (PAD)
        codes = pd.Categorical(series, categories=self.vocab[c]).codes + 1
        return np.asarray(codes, dtype=np.int64)

    def map_action(self, arr: np.ndarray) -> np.ndarray:
        idx = {v: i for i, v in enumerate(self.action_classes)}
        out = np.full_like(arr, fill_value=IGN, dtype=np.int64)
        for v, i in idx.items():
            out[arr == v] = i
        return out

    def map_point(self, arr: np.ndarray) -> np.ndarray:
        idx = {v: i for i, v in enumerate(self.point_classes)}
        out = np.full_like(arr, fill_value=IGN, dtype=np.int64)
        for v, i in idx.items():
            out[arr == v] = i
        return out


def encode_rally(g: pd.DataFrame, spec: FeatureSpec) -> Dict[str, np.ndarray]:
    """Encode a single rally group (already sorted by strikeNumber).
    Returns a dict with arrays of length T (or T-1 in training-time shifted versions).
    """
    feat_arr = np.stack(
        [spec.encode_column(g[c], c) for c in spec.cat_features], axis=1
    )  # (T, F)
    player_arr = np.stack(
        [spec.encode_column(g[c], c) for c in spec.player_features], axis=1
    )  # (T, P)
    return {"feat": feat_arr, "player": player_arr}


def build_training_pairs(
    train_df: pd.DataFrame,
    spec: FeatureSpec,
    min_len: int = 2,
    drop_end_marker: bool = True,
) -> Tuple[List[Dict[str, np.ndarray]], np.ndarray, np.ndarray]:
    """Yield per-rally (X, yA, yP, yR, L) lists.
    X[t] = stroke t features; yA[t]/yP[t] = action/point of stroke t+1.

    `drop_end_marker=True` (EDA-1 fix): train CSV contains an artificial "rally end"
    sentinel row at the bottom of each rally (pointId=0 99.99%, actionId=0 13.6%).
    The official baseline and our exp01 fed it as a next-stroke label, polluting ~18%
    of training labels. Setting this flag drops that row before building pairs.
    """
    rallies: List[Dict[str, np.ndarray]] = []
    yR_list: List[int] = []
    L_list: List[int] = []
    for _, g in train_df.groupby("rally_uid", sort=False):
        g = g.sort_values("strikeNumber")
        srv = int(g["serverGetPoint"].iloc[0])
        if drop_end_marker:
            g = g.iloc[:-1]
        if len(g) < min_len:
            continue
        enc = encode_rally(g, spec)
        feat = enc["feat"][:-1]
        player = enc["player"][:-1]
        yA = spec.map_action(g["actionId"].values[1:].astype(np.int64))
        yP = spec.map_point(g["pointId"].values[1:].astype(np.int64))
        rallies.append({"feat": feat, "player": player, "yA": yA, "yP": yP})
        yR_list.append(srv)
        L_list.append(int(len(feat)))
    return rallies, np.array(yR_list, dtype=np.float32), np.array(L_list, dtype=np.int64)


def build_test_rallies(
    test_df: pd.DataFrame,
    spec: FeatureSpec,
) -> Tuple[List[Dict[str, np.ndarray]], np.ndarray, np.ndarray]:
    """Encode test rallies. At inference we want the *full visible* history, so we keep
    all T strokes; the head is read at position L-1.
    """
    rallies = []
    uids = []
    L_list = []
    for uid, g in test_df.groupby("rally_uid", sort=False):
        g = g.sort_values("strikeNumber")
        enc = encode_rally(g, spec)
        rallies.append({"feat": enc["feat"], "player": enc["player"]})
        uids.append(int(uid))
        L_list.append(int(len(g)))
    return rallies, np.array(uids, dtype=np.int64), np.array(L_list, dtype=np.int64)


def pad2d(a: np.ndarray, maxlen: int, pad_val: int = PAD) -> np.ndarray:
    out = np.full((maxlen, a.shape[1]), pad_val, dtype=a.dtype)
    T = min(len(a), maxlen)
    out[:T] = a[:T]
    return out


def pad1d(a: np.ndarray, maxlen: int, pad_val=IGN) -> np.ndarray:
    out = np.full((maxlen,), pad_val, dtype=a.dtype)
    T = min(len(a), maxlen)
    out[:T] = a[:T]
    return out


class RallyDataset(Dataset):
    def __init__(self, rallies, yR, L, maxlen, has_label=True):
        self.maxlen = maxlen
        self.has_label = has_label
        F = rallies[0]["feat"].shape[1]
        P = rallies[0]["player"].shape[1]
        N = len(rallies)
        self.feat = np.zeros((N, maxlen, F), dtype=np.int64)
        self.player = np.zeros((N, maxlen, P), dtype=np.int64)
        if has_label:
            self.yA = np.full((N, maxlen), IGN, dtype=np.int64)
            self.yP = np.full((N, maxlen), IGN, dtype=np.int64)
            self.yR = yR.astype(np.float32)
        self.L = np.clip(L, 1, maxlen).astype(np.int64)
        for i, r in enumerate(rallies):
            T = min(len(r["feat"]), maxlen)
            self.feat[i, :T] = r["feat"][:T]
            self.player[i, :T] = r["player"][:T]
            if has_label:
                self.yA[i, :T] = r["yA"][:T]
                self.yP[i, :T] = r["yP"][:T]

    def __len__(self):
        return self.feat.shape[0]

    def __getitem__(self, i):
        item = {
            "feat": torch.from_numpy(self.feat[i]).long(),
            "player": torch.from_numpy(self.player[i]).long(),
            "L": torch.tensor(self.L[i], dtype=torch.long),
        }
        if self.has_label:
            item["yA"] = torch.from_numpy(self.yA[i]).long()
            item["yP"] = torch.from_numpy(self.yP[i]).long()
            item["yR"] = torch.tensor(self.yR[i], dtype=torch.float32)
        return item


def load_csvs(train_path: str, test_path: str, subsample: float = 1.0,
              seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(train_path).sort_values(["rally_uid", "strikeNumber"]).reset_index(drop=True)
    test = pd.read_csv(test_path).sort_values(["rally_uid", "strikeNumber"]).reset_index(drop=True)
    if subsample < 1.0:
        rng = np.random.default_rng(seed)
        uids = train["rally_uid"].unique()
        keep = rng.choice(uids, size=max(2, int(len(uids) * subsample)), replace=False)
        train = train[train["rally_uid"].isin(keep)].reset_index(drop=True)
    return train, test
