from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from schema import VISRegCfg


class VISReg(nn.Module):
    """VISReg (Vector-ISotropic Gaussianisation) from
    https://haiyuwu.github.io/visreg/. Paper-faithful implementation.

    Enforces each batch of points to be an isotropic N(0, I) distribution via
    three terms (computed over the ``B`` dimension of the input):

      - center_loss: pulls the per-sample mean to 0 (mu.pow(2).mean())
      - scale_loss:  pulls per-point std to 1 ((std - 1).pow(2).mean())
      - shape_loss:  matches the sorted random projections to the quantiles of
                     a standard normal (computed once per B, cached).

    Input: ``z`` of shape ``(N, B, D)`` — ``N`` independent samples, each a
    population of ``B`` points in ``D`` dims. Output: a single scalar loss.

    There are no learnable parameters; the projection matrix ``W`` is resampled
    (unseeded, as in the paper) on every forward pass, so each call is an
    independent Monte-Carlo estimate of the Gaussianisation objective. This is
    fine under DDP (each rank gets its own projection, and the averaged
    gradient remains an unbiased estimate).
    """

    def __init__(self, cfg: VISRegCfg):
        super().__init__()
        self.K = cfg.num_projections
        self._target_cache: dict[tuple[int, str], torch.Tensor] = {}

    def _get_target(self, B: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (int(B), str(device))
        target = self._target_cache.get(key)
        if target is None:
            q = torch.linspace(1, B, B, device="cpu", dtype=torch.float32) / (B + 1)
            target = torch.erfinv(2 * q - 1).mul_(math.sqrt(2))
            if B >= 2:
                # Match target RMS to 1.0 to remove finite-batch (B=32/64) quantile truncation bias against z_norm's unit empirical RMS.
                target = target / target.square().mean().sqrt().clamp_min(1.0e-6)
            target = target.to(device=device, dtype=torch.float32)
            self._target_cache[key] = target
        return target.to(dtype=dtype)

    def terms(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Run statistics, random projections, sorting, and quantile matching in FP32
        # so BF16/FP16 autocast never corrupts tail quantiles or small variances.
        autocast_dev = z.device.type if z.device.type in ("cuda", "xla", "cpu") else "cpu"
        with torch.autocast(device_type=autocast_dev, enabled=False):
            z32 = z.float()
            _, B, D = z32.shape

            mu = z32.mean(dim=1, keepdim=True)
            center_loss = mu.pow(2).mean()

            z_centered = z32 - mu
            std = z_centered.norm(dim=1).div(math.sqrt(B)) + 1e-6
            scale_loss = (std - 1.0).pow(2).mean()

            z_norm = z_centered / std.detach().unsqueeze(1)
            W = F.normalize(torch.randn(D, self.K, device=z32.device, dtype=torch.float32), dim=0)
            p_sorted = (z_norm @ W).sort(dim=1).values
            target = self._get_target(B, z32.device, torch.float32).view(1, B, 1)
            shape_loss = (p_sorted - target).pow(2).mean()

            return center_loss, scale_loss, shape_loss

    def forward_with_terms(self, z: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        center_loss, scale_loss, shape_loss = self.terms(z)
        # Retain the original addition order for numerical/checkpoint continuity.
        total = scale_loss + shape_loss + center_loss
        return total, {
            "visreg/center_loss": center_loss.detach(),
            "visreg/scale_loss": scale_loss.detach(),
            "visreg/shape_loss": shape_loss.detach(),
        }

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        total, _ = self.forward_with_terms(z)
        return total
