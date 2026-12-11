from __future__ import annotations

import math

import torch.nn as nn

from models.decoder_generator import build_decoder
from models.encoder import Encoder
from models.frontend_conv import ConvFrontend
from models.predictor import LatentPredictor
from models.projector import Projector
from schema import ModelCfg


class Autoencoder(nn.Module):
    """Frontend, encoder, projector, optional JEPA predictor, and waveform decoder."""

    def __init__(self, cfg: ModelCfg):
        super().__init__()
        self.frontend = ConvFrontend(cfg.frontend)
        self.encoder = Encoder(self.frontend.out_channels, cfg.encoder)
        self.projector = Projector(cfg.encoder.d_model, cfg.projector)
        self.predictor: LatentPredictor | None = (
            LatentPredictor(cfg.encoder.d_model, cfg.projector.output_dim, cfg.predictor)
            if cfg.predictor.enabled
            else None
        )
        self.decoder = build_decoder(
            cfg.encoder.d_model,
            cfg.decoder,
            samples_per_frame=math.prod(cfg.frontend.strides),
        )
