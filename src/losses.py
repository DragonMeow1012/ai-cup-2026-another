"""Loss functions for long-tailed multi-class classification.

Includes:
- Weighted CE (inverse-freq, effective number)
- Focal loss (Lin et al. 2017)
- Class-Balanced focal (Cui et al. 2019)
- Logit-Adjusted loss (Menon et al. 2021)
- PolyLoss (Leng et al. 2022)
- Soft macro-F1 surrogate
- Uncertainty-weighted multi-task aggregator (Kendall 2018)

All ops respect `ignore_index=IGN` for padded positions.
"""
from __future__ import annotations
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


IGN = -100


def class_balanced_weights(counts: np.ndarray, beta: float = 0.9999) -> torch.Tensor:
    """Cui et al. 2019. counts: (C,) per-class counts."""
    counts = np.asarray(counts, dtype=np.float64)
    effective = 1.0 - np.power(beta, counts)
    w = (1.0 - beta) / np.maximum(effective, 1e-12)
    w = w / w.sum() * len(counts)
    return torch.tensor(w, dtype=torch.float32)


def inv_freq_weights(counts: np.ndarray) -> torch.Tensor:
    counts = np.asarray(counts, dtype=np.float64) + 1.0
    w = 1.0 / counts
    w = w / w.sum() * len(counts)
    return torch.tensor(w, dtype=torch.float32)


class FocalCE(nn.Module):
    """Focal cross entropy with optional per-class weights."""
    def __init__(self, weight: Optional[torch.Tensor] = None, gamma: float = 1.5,
                 ignore_index: int = IGN, label_smoothing: float = 0.0):
        super().__init__()
        self.gamma = gamma
        self.ignore_index = ignore_index
        self.register_buffer("weight", weight if weight is not None else torch.empty(0))
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # logits: (N, C), target: (N,)
        if self.weight.numel() == 0:
            ce = F.cross_entropy(logits, target, reduction="none",
                                 ignore_index=self.ignore_index,
                                 label_smoothing=self.label_smoothing)
        else:
            ce = F.cross_entropy(logits, target, reduction="none",
                                 ignore_index=self.ignore_index,
                                 weight=self.weight,
                                 label_smoothing=self.label_smoothing)
        valid = (target != self.ignore_index)
        if self.gamma > 0:
            with torch.no_grad():
                pt = torch.exp(-ce)  # ce = -log p_t
            ce = ((1 - pt) ** self.gamma) * ce
        return ce[valid].mean() if valid.any() else logits.sum() * 0.0


class LogitAdjustedCE(nn.Module):
    """Menon et al. 2021. Add log(prior) to logits during training."""
    def __init__(self, class_counts: np.ndarray, tau: float = 1.0,
                 ignore_index: int = IGN):
        super().__init__()
        prior = class_counts / class_counts.sum()
        adj = tau * np.log(np.maximum(prior, 1e-12)).astype(np.float32)
        self.register_buffer("adj", torch.tensor(adj))
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(logits + self.adj[None, :], target,
                               ignore_index=self.ignore_index)


class PolyLoss(nn.Module):
    """PolyLoss (Leng et al. 2022). epsilon=1.0 is the recommended Poly-1 variant."""
    def __init__(self, weight: Optional[torch.Tensor] = None, epsilon: float = 1.0,
                 ignore_index: int = IGN):
        super().__init__()
        self.epsilon = epsilon
        self.ignore_index = ignore_index
        self.register_buffer("weight", weight if weight is not None else torch.empty(0))

    def forward(self, logits, target):
        w = None if self.weight.numel() == 0 else self.weight
        ce = F.cross_entropy(logits, target, reduction="none",
                             ignore_index=self.ignore_index, weight=w)
        valid = (target != self.ignore_index)
        if not valid.any():
            return logits.sum() * 0.0
        probs = F.softmax(logits, dim=-1)
        pt = probs[torch.arange(logits.size(0), device=logits.device), target.clamp(min=0)]
        poly = ce + self.epsilon * (1 - pt)
        return poly[valid].mean()


class SoftMacroF1Loss(nn.Module):
    """Differentiable surrogate of macro-F1. Uses softmax probs as soft predictions."""
    def __init__(self, num_classes: int, ignore_index: int = IGN, eps: float = 1e-7):
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.eps = eps

    def forward(self, logits, target):
        valid = (target != self.ignore_index)
        if not valid.any():
            return logits.sum() * 0.0
        p = F.softmax(logits[valid], dim=-1)  # (N, C)
        t = F.one_hot(target[valid].clamp(min=0), num_classes=self.num_classes).float()
        tp = (p * t).sum(dim=0)
        fp = (p * (1 - t)).sum(dim=0)
        fn = ((1 - p) * t).sum(dim=0)
        f1 = (2 * tp + self.eps) / (2 * tp + fp + fn + self.eps)
        return 1 - f1.mean()


class UncertaintyMTL(nn.Module):
    """Kendall et al. 2018 — learnable log-variances per task."""
    def __init__(self, n_tasks: int):
        super().__init__()
        self.log_var = nn.Parameter(torch.zeros(n_tasks))

    def forward(self, losses):
        # losses: list of scalar tensors
        total = 0
        for i, l in enumerate(losses):
            precision = torch.exp(-self.log_var[i])
            total = total + precision * l + 0.5 * self.log_var[i]
        return total
