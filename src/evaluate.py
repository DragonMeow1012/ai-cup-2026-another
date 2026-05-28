"""Scoring + per-class threshold optimization for Macro-F1."""
from __future__ import annotations
from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score


def macro_f1_safe(y, yhat) -> float:
    if len(y) == 0:
        return 0.0
    return float(f1_score(y, yhat, average="macro", zero_division=0))


def auc_safe(y, p) -> float:
    if len(set(y)) < 2:
        return 0.5
    return float(roc_auc_score(y, p))


def final_score(f1_a: float, f1_p: float, auc: float) -> float:
    return 0.4 * f1_a + 0.4 * f1_p + 0.2 * auc


def threshold_optimize_per_class(
    probs: np.ndarray, y: np.ndarray, n_iter: int = 60, eps: float = 1e-6
) -> Tuple[np.ndarray, float]:
    """Coordinate-ascent per-class bias adjustment that improves macro-F1.
    probs: (N, C) softmax probabilities.
    Returns: bias vector (C,) such that argmax(log(probs)+bias) maximises macro-F1.
    """
    C = probs.shape[1]
    log_p = np.log(np.clip(probs, eps, 1.0))
    bias = np.zeros(C, dtype=np.float64)

    def f1_with(b):
        yh = (log_p + b[None, :]).argmax(axis=1)
        return macro_f1_safe(y, yh)

    best = f1_with(bias)
    grid = np.linspace(-3.0, 3.0, 31)
    for _ in range(n_iter):
        improved = False
        for c in range(C):
            best_b, best_f = bias[c], best
            for v in grid:
                bias[c] = v
                f = f1_with(bias)
                if f > best_f + 1e-6:
                    best_b, best_f = v, f
            bias[c] = best_b
            if best_f > best + 1e-6:
                improved = True
                best = best_f
        if not improved:
            break
    return bias, best
