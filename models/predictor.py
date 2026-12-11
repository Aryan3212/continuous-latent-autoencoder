from __future__ import annotations

import torch
import torch.nn as nn

from models.conformer import FeedForward, MultiHeadSelfAttentionRotary
from schema import PredictorCfg


class _PredictorBlock(nn.Module):
    """Pre-LN RoPE Transformer block for masked latent prediction."""

    def __init__(self, d_model: int, num_heads: int, ff_dim: int, dropout: float = 0.0):
        super().__init__()
        self.norm_attn = nn.LayerNorm(d_model)
        self.attn = MultiHeadSelfAttentionRotary(d_model, num_heads, dropout=dropout)
        self.attn_dropout = nn.Dropout(dropout)
        self.norm_ff = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, ff_dim, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn_dropout(self.attn(self.norm_attn(x)))
        x = x + self.ff(self.norm_ff(x))
        return x


class LatentPredictor(nn.Module):
    """Lightweight RoPE Transformer predictor mapping masked encoder latents to target space.

    Input:  (B, D, T')   masked-view encoder output
    Output: (B, P, T')   predicted target projection
    """

    def __init__(self, in_dim: int, out_dim: int, cfg: PredictorCfg):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, cfg.d_model)
        self.blocks = nn.ModuleList(
            _PredictorBlock(
                d_model=cfg.d_model,
                num_heads=cfg.num_heads,
                ff_dim=cfg.feedforward_dim,
                dropout=cfg.dropout,
            )
            for _ in range(cfg.n_layers)
        )
        self.norm_out = nn.LayerNorm(cfg.d_model)
        self.out_proj = nn.Linear(cfg.d_model, out_dim)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.in_proj(z.transpose(1, 2))  # (B, T', d_pred)
        for blk in self.blocks:
            x = blk(x)
        x = self.out_proj(self.norm_out(x))  # (B, T', P)
        return x.transpose(1, 2).contiguous()
