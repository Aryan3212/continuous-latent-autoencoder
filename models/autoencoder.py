from __future__ import annotations

import torch
import torch.nn as nn

from models.decoder_generator import build_decoder
from models.encoder import Encoder
from models.frontend_conv import build_frontend
from models.predictor import LatentPredictor
from models.projector import Projector
from schema import ModelCfg


class TargetProjector(nn.Module):
    """Per-frame LayerNorm + Linear projection for frontend JEPA targets.

    Input:  (B, C, T)   frontend features (h0)
    Output: (B, P, T)   projected target features
    """

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.proj = nn.Linear(in_dim, out_dim)
        self.output_dim = out_dim

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = z.transpose(1, 2)
        x = self.proj(self.norm(x))
        return x.transpose(1, 2).contiguous()


class Autoencoder(nn.Module):
    """Frontend, encoder, projector, optional target projector / JEPA predictor, and decoder."""

    def __init__(self, cfg: ModelCfg):
        super().__init__()
        self.frontend = build_frontend(cfg.frontend)
        self.encoder = Encoder(self.frontend.out_channels, cfg.encoder)
        self.projector = Projector(cfg.encoder.d_model, cfg.projector)
        t_out = cfg.target_projector.output_dim or cfg.projector.output_dim
        self.target_projector: TargetProjector | None = (
            TargetProjector(self.frontend.out_channels, t_out)
            if cfg.target_projector.enabled
            else None
        )
        self.predictor: LatentPredictor | None = (
            LatentPredictor(cfg.encoder.d_model, cfg.projector.output_dim, cfg.predictor)
            if cfg.predictor.enabled
            else None
        )
        self.decoder = build_decoder(
            cfg.encoder.d_model,
            cfg.decoder,
            samples_per_frame=cfg.frontend.total_stride,
        )
