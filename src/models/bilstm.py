"""StrokeBiLSTM — modern replacement for the official baseline.

Improvements vs baseline LSTM:
- Bidirectional 2-layer LSTM (the baseline is uni-directional 1-layer).
- Per-feature embeddings + player ID embeddings (the baseline uses only feature embeddings).
- Multi-head attention pooling for the rally head (the baseline uses masked mean).
- Optional cascade head: pointId logits conditioned on actionId softmax (proven helpful in
  the LazOof69 V5Z framework — see literature/public_repos.md).
- Optional auxiliary forward-only LSTM for next-stroke supervision.
All extras are flag-controlled so disabling them recovers a standard BiLSTM.
"""
from __future__ import annotations
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureEmbed(nn.Module):
    def __init__(self, vocab_sizes: List[int], player_vocab_sizes: List[int],
                 emb_dim: int = 20, player_emb_dim: int = 16, dropout: float = 0.2):
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(v, emb_dim, padding_idx=0)
                                   for v in vocab_sizes])
        self.player_embs = nn.ModuleList([nn.Embedding(v, player_emb_dim, padding_idx=0)
                                          for v in player_vocab_sizes])
        self.out_dim = emb_dim * len(vocab_sizes) + player_emb_dim * len(player_vocab_sizes)
        self.drop = nn.Dropout(dropout)
        for e in list(self.embs) + list(self.player_embs):
            nn.init.normal_(e.weight, mean=0.0, std=0.02)
            with torch.no_grad():
                e.weight[0].zero_()

    def forward(self, feat, player):
        es = [emb(feat[..., i]) for i, emb in enumerate(self.embs)]
        ps = [emb(player[..., i]) for i, emb in enumerate(self.player_embs)]
        return self.drop(torch.cat(es + ps, dim=-1))


class AttnPool(nn.Module):
    """Multi-head additive attention pooling over valid positions."""
    def __init__(self, d_model: int, num_heads: int = 4):
        super().__init__()
        self.num_heads = num_heads
        assert d_model % num_heads == 0
        self.head_dim = d_model // num_heads
        self.q = nn.Parameter(torch.randn(num_heads, self.head_dim) * 0.02)
        self.kv = nn.Linear(d_model, d_model * 2)

    def forward(self, x: torch.Tensor, mask_pad: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D); mask_pad: (B, T) True at padded positions
        B, T, D = x.shape
        kv = self.kv(x)
        k, v = kv.chunk(2, dim=-1)
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)  # (B,H,T,d)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        q = self.q.view(1, self.num_heads, 1, self.head_dim)  # (1,H,1,d)
        scores = (q * k).sum(dim=-1)  # (B,H,T)
        scores = scores.masked_fill(mask_pad.unsqueeze(1), float("-inf"))
        attn = F.softmax(scores, dim=-1)  # (B,H,T)
        pooled = torch.einsum("bht,bhtd->bhd", attn, v)  # (B,H,d)
        return pooled.reshape(B, D)


class StrokeBiLSTM(nn.Module):
    def __init__(
        self,
        vocab_sizes: List[int],
        player_vocab_sizes: List[int],
        n_action: int,
        n_point: int,
        emb_dim: int = 20,
        player_emb_dim: int = 16,
        hidden: int = 192,
        num_layers: int = 2,
        dropout: float = 0.3,
        bidirectional: bool = True,
        rally_pool: str = "attn",     # "mean" | "last" | "attn" | "attn_last"
        use_cascade: bool = True,     # point head conditioned on action softmax
        use_aux_fwd: bool = False,    # auxiliary forward LSTM for next-stroke (no leakage)
        token_head_hidden: int = 0,
        max_len: int = 64,            # unused, kept for API symmetry
        unused_action_idx: Optional[List[int]] = None,  # mask classes (e.g. serve types)
    ):
        super().__init__()
        self.embed = FeatureEmbed(vocab_sizes, player_vocab_sizes, emb_dim,
                                  player_emb_dim, dropout=dropout)
        self.lstm = nn.LSTM(
            input_size=self.embed.out_dim,
            hidden_size=hidden,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        D = hidden * (2 if bidirectional else 1)
        self.norm = nn.LayerNorm(D)
        self.drop = nn.Dropout(dropout)
        h = token_head_hidden if token_head_hidden > 0 else D
        if token_head_hidden > 0:
            self.action_head = nn.Sequential(
                nn.Linear(D, h), nn.GELU(), nn.Dropout(dropout), nn.Linear(h, n_action))
            pt_in = D + n_action if use_cascade else D
            self.point_head = nn.Sequential(
                nn.Linear(pt_in, h), nn.GELU(), nn.Dropout(dropout), nn.Linear(h, n_point))
        else:
            self.action_head = nn.Linear(D, n_action)
            pt_in = D + n_action if use_cascade else D
            self.point_head = nn.Linear(pt_in, n_point)
        self.use_cascade = use_cascade
        self.rally_pool = rally_pool
        self.attn_pool = AttnPool(D, num_heads=4) if "attn" in rally_pool else None
        self.rally_mlp = nn.Sequential(
            nn.Linear(D * (2 if rally_pool == "attn_last" else 1), D), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(D, 1),
        )
        # Optional auxiliary forward-only LSTM (causally safe; no peeking ahead).
        self.use_aux_fwd = use_aux_fwd
        if use_aux_fwd:
            self.aux_lstm = nn.LSTM(self.embed.out_dim, hidden, num_layers=1,
                                    batch_first=True, bidirectional=False)
            self.aux_head_a = nn.Linear(hidden, n_action)
            self.aux_head_p = nn.Linear(hidden + n_action if use_cascade else hidden, n_point)
        amask = torch.zeros(n_action)
        if unused_action_idx:
            for k in unused_action_idx:
                if 0 <= k < n_action:
                    amask[k] = -30.0  # softmax ≈ 0 without exploding label-smoothing
                                        # contribution.
        self.register_buffer("action_mask", amask)

    def _pool(self, h: torch.Tensor, L: torch.Tensor) -> torch.Tensor:
        mask_pad = torch.arange(h.size(1), device=h.device)[None, :] >= L[:, None]
        if self.rally_pool == "mean":
            valid = (~mask_pad).float().unsqueeze(-1)
            return (h * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
        if self.rally_pool == "last":
            idx = (L - 1).clamp(min=0)
            return h[torch.arange(h.size(0), device=h.device), idx]
        if self.rally_pool == "attn":
            return self.attn_pool(h, mask_pad)
        if self.rally_pool == "attn_last":
            idx = (L - 1).clamp(min=0)
            last = h[torch.arange(h.size(0), device=h.device), idx]
            return torch.cat([self.attn_pool(h, mask_pad), last], dim=-1)
        raise ValueError(self.rally_pool)

    def forward(self, feat, player, L):
        x = self.embed(feat, player)
        # pack to skip pad in LSTM
        L_cpu = L.detach().cpu()
        packed = nn.utils.rnn.pack_padded_sequence(x, L_cpu, batch_first=True, enforce_sorted=False)
        out_packed, _ = self.lstm(packed)
        h, _ = nn.utils.rnn.pad_packed_sequence(out_packed, batch_first=True, total_length=x.size(1))
        h = self.norm(self.drop(h))
        la = self.action_head(h) + self.action_mask  # (B, T, Ca)
        if self.use_cascade:
            a_soft = F.softmax(la, dim=-1)
            lp = self.point_head(torch.cat([h, a_soft], dim=-1))  # (B, T, Cp)
        else:
            lp = self.point_head(h)
        pooled = self._pool(h, L)
        lr = self.rally_mlp(pooled).squeeze(-1)
        if self.use_aux_fwd:
            aux_packed = nn.utils.rnn.pack_padded_sequence(
                x, L_cpu, batch_first=True, enforce_sorted=False)
            aux_out, _ = self.aux_lstm(aux_packed)
            aux_h, _ = nn.utils.rnn.pad_packed_sequence(
                aux_out, batch_first=True, total_length=x.size(1))
            la_aux = self.aux_head_a(aux_h) + self.action_mask
            if self.use_cascade:
                a_soft_aux = F.softmax(la_aux, dim=-1)
                lp_aux = self.aux_head_p(torch.cat([aux_h, a_soft_aux], dim=-1))
            else:
                lp_aux = self.aux_head_p(aux_h)
            return la, lp, lr, la_aux, lp_aux
        return la, lp, lr
