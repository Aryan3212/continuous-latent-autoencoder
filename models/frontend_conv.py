from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from schema import FrontendCfg


class _ExactStridedConv1d(nn.Conv1d):
    """Strided Conv1d with exact ceil(L / stride) output length and centered padding."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        k = self.kernel_size[0]
        s = self.stride[0]
        rem = x.size(-1) % s
        extra = (s - rem) % s
        pad_total = max(k - s, 0)
        pad_left = pad_total // 2
        pad_right = pad_total - pad_left + extra
        if pad_left > 0 or pad_right > 0:
            x = F.pad(x, (pad_left, pad_right))
        return super().forward(x)


class ConvFrontend(nn.Module):
    """Strided convolutional waveform frontend."""

    def __init__(self, cfg: FrontendCfg):
        super().__init__()
        layers: list[nn.Module] = []
        in_ch = 1
        for out_ch, k, s in zip(cfg.channels, cfg.kernels, cfg.strides):
            if cfg.exact_padding:
                layers.append(_ExactStridedConv1d(in_ch, out_ch, kernel_size=k, stride=s, padding=0))
            else:
                pad = k // 2
                layers.append(nn.Conv1d(in_ch, out_ch, kernel_size=k, stride=s, padding=pad))
            gn_groups = math.gcd(cfg.groups, out_ch)
            layers.append(nn.GroupNorm(num_groups=gn_groups, num_channels=out_ch))
            layers.append(nn.GELU())
            in_ch = out_ch
        self.net = nn.Sequential(*layers)
        self.out_channels = cfg.channels[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
