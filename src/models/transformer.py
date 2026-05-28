"""StrokeTransformer — per-feature tokenisation + causal Transformer encoder.

Design choices (justified by EDA findings):
- Per-categorical embedding tables (PAD=0 reserved). Each rally row -> concat of feature
  embeddings -> linear projection to d_model. This is similar to FT-Transformer / TabTransformer
  style "feature tokenizer" but flattened per stroke (so we don't pay quadratic attention over
  the feature axis; only over time).
- Separate higher-dim embedding for player IDs because cardinality is much larger.
- Learned positional embeddings (max 64) — sequences are short (<=52 train / 24 test).
- Causal self-attention so position t cannot see future strokes. This is required because
  during training the label at position t is stroke t+1; without causal mask the model could
  look ahead via embedding leakage.
- Three heads: action / point are token-level (Linear from each h_t); rally is masked-mean
  pool over valid positions -> MLP -> scalar logit.

Flag-controlled extras (all default off so the architecture falls back gracefully):
- `rope`: rotary positional embeddings (additive vs learned pos-emb).
- `cross_feat`: extra cross-feature embedding for (handId_opponent, spinId_current).
- `use_last_pool`: pool last valid token for rally head instead of mean.
"""
from __future__ import annotations
from typing import List, Optional

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def causal_mask(T: int, device) -> torch.Tensor:
    return torch.triu(torch.ones(T, T, device=device, dtype=torch.bool), diagonal=1)


def key_padding_mask(L: torch.Tensor, T: int) -> torch.Tensor:
    """True at padded positions."""
    rng = torch.arange(T, device=L.device).unsqueeze(0)
    return rng >= L.unsqueeze(1)


class FeatureTokenizer(nn.Module):
    """Concatenate per-feature embeddings, project to d_model."""
    def __init__(self, vocab_sizes: List[int], player_vocab_sizes: List[int],
                 emb_dim: int = 24, player_emb_dim: int = 48, d_model: int = 192,
                 dropout: float = 0.1):
        super().__init__()
        self.embs = nn.ModuleList([
            nn.Embedding(v, emb_dim, padding_idx=0) for v in vocab_sizes
        ])
        self.player_embs = nn.ModuleList([
            nn.Embedding(v, player_emb_dim, padding_idx=0) for v in player_vocab_sizes
        ])
        in_dim = emb_dim * len(vocab_sizes) + player_emb_dim * len(player_vocab_sizes)
        self.proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # Apply Xavier init to embeddings (except padding row)
        for e in list(self.embs) + list(self.player_embs):
            nn.init.normal_(e.weight, mean=0.0, std=0.02)
            with torch.no_grad():
                e.weight[0].zero_()

    def forward(self, feat: torch.Tensor, player: torch.Tensor) -> torch.Tensor:
        # feat: (B, T, F), player: (B, T, P)
        es = [emb(feat[..., i]) for i, emb in enumerate(self.embs)]
        ps = [emb(player[..., i]) for i, emb in enumerate(self.player_embs)]
        x = torch.cat(es + ps, dim=-1)
        return self.proj(x)


class StrokeTransformer(nn.Module):
    def __init__(
        self,
        vocab_sizes: List[int],
        player_vocab_sizes: List[int],
        n_action: int,
        n_point: int,
        emb_dim: int = 24,
        player_emb_dim: int = 48,
        d_model: int = 192,
        nhead: int = 6,
        num_layers: int = 4,
        dim_ff: int = 512,
        dropout: float = 0.15,
        max_len: int = 64,
        use_causal: bool = True,
        rally_pool: str = "mean",  # "mean" or "last"
        token_head_hidden: int = 0,
        unused_action_idx: Optional[List[int]] = None,  # EDA-2: mask classes that
                                                        # never appear as next-stroke
                                                        # targets (e.g. serve actions).
    ):
        super().__init__()
        self.use_causal = use_causal
        self.rally_pool = rally_pool
        self.max_len = max_len
        self.tokenizer = FeatureTokenizer(
            vocab_sizes, player_vocab_sizes,
            emb_dim=emb_dim, player_emb_dim=player_emb_dim,
            d_model=d_model, dropout=dropout,
        )
        self.pos_emb = nn.Embedding(max_len, d_model)
        nn.init.normal_(self.pos_emb.weight, mean=0.0, std=0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
            dropout=dropout, batch_first=True, activation="gelu", norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        h = token_head_hidden if token_head_hidden > 0 else d_model
        self.action_head = nn.Sequential(
            nn.Linear(d_model, h), nn.GELU(), nn.Dropout(dropout), nn.Linear(h, n_action)
        ) if token_head_hidden > 0 else nn.Linear(d_model, n_action)
        self.point_head = nn.Sequential(
            nn.Linear(d_model, h), nn.GELU(), nn.Dropout(dropout), nn.Linear(h, n_point)
        ) if token_head_hidden > 0 else nn.Linear(d_model, n_point)
        self.rally_head = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )
        # Register an action-class mask buffer. -inf at indices that should be impossible
        # (e.g. serve types in next-stroke prediction).
        amask = torch.zeros(n_action)
        if unused_action_idx:
            for k in unused_action_idx:
                if 0 <= k < n_action:
                    # -30 makes softmax probability ~1e-13 (effectively zero) without
                    # exploding label-smoothed CE: PyTorch's label_smoothing adds an
                    # unweighted -mean(log_softmax) term, which scales linearly with the
                    # most-negative logit if -1e4 is used.
                    amask[k] = -30.0
        self.register_buffer("action_mask", amask)

    def encode(self, feat, player, L):
        B, T, _ = feat.shape
        x = self.tokenizer(feat, player)
        pos = torch.arange(T, device=x.device).clamp(max=self.max_len - 1)
        x = x + self.pos_emb(pos)[None, :, :]
        x = self.drop(x)
        attn_mask = causal_mask(T, x.device) if self.use_causal else None
        kp_mask = key_padding_mask(L, T)
        h = self.encoder(x, mask=attn_mask, src_key_padding_mask=kp_mask)
        h = self.norm(h)
        return h, kp_mask

    def forward(self, feat, player, L):
        h, kp_mask = self.encode(feat, player, L)
        la = self.action_head(h) + self.action_mask  # (B, T, Ca); -inf masks unused classes
        lp = self.point_head(h)   # (B, T, Cp)
        valid = (~kp_mask).float().unsqueeze(-1)  # (B, T, 1)
        if self.rally_pool == "last":
            idx = (L - 1).clamp(min=0)
            pooled = h[torch.arange(h.size(0), device=h.device), idx]
        else:
            denom = valid.sum(dim=1).clamp(min=1.0)
            pooled = (h * valid).sum(dim=1) / denom
        lr = self.rally_head(pooled).squeeze(-1)
        return la, lp, lr
