"""Test-time post-hoc constraints derived from the EDA.

Findings encoded here (from `literature/eda_report.md`):
- H.3: When the only visible stroke is the serve (known_len=1, strikeNumber=1),
  the NEXT stroke is the receive (strikeId=2). In train, valid receive actionIds
  are {1, 3, 4, 6, 7, 8, 9, 10, 11, 12} (a 10-class subset of 0..14). All other
  classes can be safely masked from the action prediction.
- H.11: actionId=0 (noted as "unknown" in the schema) appears only 4 times as a
  next-stroke target across the whole train set, so masking it during inference
  is an essentially free move.

We do this in *probability* space: mass moved off masked classes is renormalised
into the remaining classes. This keeps log-bias threshold tuning consistent.
"""
from __future__ import annotations
from typing import List, Optional

import numpy as np
import pandas as pd


RECEIVE_ACTION_IDS = [1, 3, 4, 6, 7, 8, 9, 10, 11, 12]


def per_rally_known_len(test_df: pd.DataFrame) -> pd.Series:
    """Return per-rally known_len (number of visible strokes)."""
    return test_df.groupby("rally_uid").size()


def k1_action_mask(action_classes: np.ndarray) -> np.ndarray:
    """0/1 mask of shape (n_action,): 1 = allowed when next stroke is the receive."""
    allowed = set(RECEIVE_ACTION_IDS)
    mask = np.array([1.0 if int(a) in allowed else 0.0 for a in action_classes],
                    dtype=np.float32)
    return mask


def apply_k1_mask(probs_action: np.ndarray, known_len: np.ndarray,
                  action_classes: np.ndarray, mask_zero: bool = True) -> np.ndarray:
    """For rallies where known_len == 1, zero out non-receive actions and renormalise.
    Also (optionally) drop actionId == 0 from any rally as a near-free heuristic.
    """
    out = probs_action.copy()
    receive_mask = k1_action_mask(action_classes)  # 1 = keep
    is_k1 = (known_len == 1)
    if is_k1.any():
        out[is_k1] = out[is_k1] * receive_mask[None, :]
        s = out[is_k1].sum(axis=1, keepdims=True)
        out[is_k1] = np.where(s > 0, out[is_k1] / s, out[is_k1])
    if mask_zero:
        zero_idx = np.where(action_classes == 0)[0]
        if len(zero_idx) > 0:
            out[:, zero_idx[0]] = 0.0
            s = out.sum(axis=1, keepdims=True)
            out = np.where(s > 0, out / s, out)
    return out


def k2_action_mask(action_classes: np.ndarray) -> np.ndarray:
    """k=2 (predicting stroke 3 onwards): next strikeId is 4. Valid actions = {1..14}.
    Returns 0/1 mask of shape (n_action,)."""
    allowed = set(range(1, 15))
    return np.array([1.0 if int(a) in allowed else 0.0 for a in action_classes],
                    dtype=np.float32)
