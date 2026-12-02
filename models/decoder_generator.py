from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.conformer import FeedForward, MultiHeadSelfAttentionRotary
from schema import DecoderCfg


class FiLM(nn.Module):
    def __init__(self, cond_dim: int, target_channels: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(cond_dim, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(hidden, 2 * target_channels, kernel_size=1),
        )

    def forward(self, cond: torch.Tensor, length: int) -> torch.Tensor:
        if cond.size(-1) != length:
            cond = F.interpolate(cond, size=length, mode="linear", align_corners=False)
        return self.net(cond)


class ResBlockFiLM(nn.Module):
    def __init__(self, channels: int, dilations: list[int], cond_dim: int, film_hidden: int):
        super().__init__()
        self.convs = nn.ModuleList()
        for d in dilations:
            self.convs.append(
                nn.Conv1d(channels, channels, kernel_size=3, padding=d, dilation=d)
            )
        self.film = FiLM(cond_dim, channels, hidden=film_hidden)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        g_b = self.film(cond, x.size(-1))
        gamma, beta = g_b.chunk(2, dim=1)
        h = x
        for conv in self.convs:
            h = conv(h)
            h = (1.0 + gamma) * h + beta
            h = F.gelu(h)
        return x + h


class _SameLengthConv1d(nn.Conv1d):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        total_pad = self.kernel_size[0] - 1
        left = self.kernel_size[0] // 2
        return super().forward(F.pad(x, (left, total_pad - left)))


class WaveformDecoder(nn.Module):
    """Upsample continuous latents into a waveform."""

    def __init__(self, latent_dim: int, cfg: DecoderCfg):
        super().__init__()
        up_strides = cfg.up_strides
        up_kernels = cfg.up_kernels
        res_dilations = cfg.res_dilations
        self.in_conv = nn.Conv1d(latent_dim, cfg.channels, kernel_size=3, padding=1)

        ups: list[nn.Module] = []
        resblocks: list[nn.Module] = []
        in_ch = cfg.channels
        for s, k in zip(up_strides, up_kernels):
            ups.append(
                nn.Sequential(
                    nn.Upsample(scale_factor=float(s), mode="linear", align_corners=False),
                    _SameLengthConv1d(in_ch, in_ch // 2, kernel_size=k),
                )
            )
            out_ch = in_ch // 2
            for _ in range(cfg.res_blocks_per_up):
                resblocks.append(
                    ResBlockFiLM(
                        channels=out_ch,
                        dilations=res_dilations,
                        cond_dim=latent_dim,
                        film_hidden=cfg.film_hidden,
                    )
                )
            in_ch = out_ch

        self.ups = nn.ModuleList(ups)
        self.resblocks = nn.ModuleList(resblocks)
        self.out_conv = nn.Conv1d(in_ch, 1, kernel_size=7, padding=3)
        self.res_blocks_per_up = cfg.res_blocks_per_up

    def forward(self, z: torch.Tensor, target_len: int | None = None) -> torch.Tensor:
        x = self.in_conv(z)
        rb_i = 0
        for up in self.ups:
            x = F.gelu(up(x))
            for _ in range(self.res_blocks_per_up):
                x = self.resblocks[rb_i](x, z)
                rb_i += 1
        x = torch.tanh(self.out_conv(x))
        if target_len is not None:
            x = x[..., :target_len]
        return x


class _DecoderTransformerBlock(nn.Module):
    """Pre-LN RoPE Transformer block for latent-rate decoding."""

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


class _ConvNeXtBlock1d(nn.Module):
    """Vocos-style 1-D ConvNeXt block operating on channels-first (B, D, T) tensors."""

    def __init__(self, d_model: int, kernel_size: int = 7, mult: int = 3):
        super().__init__()
        self.dw = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=d_model,
        )
        self.norm = nn.LayerNorm(d_model)
        self.pw1 = nn.Linear(d_model, d_model * mult)
        self.pw2 = nn.Linear(d_model * mult, d_model)
        self.gamma = nn.Parameter(torch.full((d_model,), 1.0e-2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        y = self.dw(x)
        if y.size(-1) != residual.size(-1):
            y = y[..., : residual.size(-1)]
        y = y.transpose(1, 2)
        y = self.norm(y)
        y = self.pw2(F.gelu(self.pw1(y)))
        y = y * self.gamma
        return residual + y.transpose(1, 2)


class TransformerVocosDecoder(nn.Module):
    """Hybrid Transformer + Vocos iSTFT waveform decoder.

    Runs Pre-LN RoPE Transformer blocks at the latent frame rate for global
    harmonic/phonetic context, interpolates to the exact STFT hop grid, sharpens
    local transients with Vocos ConvNeXt blocks, and synthesizes a phase-coherent
    waveform via FP32 complex or polar iSTFT.
    """

    def __init__(
        self, latent_dim: int, cfg: DecoderCfg, samples_per_frame: int | None = None
    ):
        super().__init__()
        self.n_fft = int(cfg.istft_n_fft)
        self.hop_length = int(cfg.istft_hop_length)
        self.win_length = int(cfg.istft_win_length)
        self.n_bins = self.n_fft // 2 + 1
        self.samples_per_frame = (
            int(samples_per_frame) if samples_per_frame is not None else 2 * self.hop_length
        )
        self.istft_head = cfg.istft_head

        self.in_proj = nn.Linear(latent_dim, cfg.d_model)
        self.blocks = nn.ModuleList(
            _DecoderTransformerBlock(
                d_model=cfg.d_model,
                num_heads=cfg.num_heads,
                ff_dim=cfg.feedforward_dim,
                dropout=cfg.dropout,
            )
            for _ in range(cfg.n_layers)
        )
        self.norm_mid = nn.LayerNorm(cfg.d_model)
        self.convnext = nn.ModuleList(
            _ConvNeXtBlock1d(cfg.d_model, kernel_size=cfg.convnext_kernel)
            for _ in range(cfg.convnext_layers)
        )
        self.norm_out = nn.LayerNorm(cfg.d_model)
        if self.istft_head == "complex":
            self.head = nn.Linear(cfg.d_model, 2 * self.n_bins)
            # Start quiet so step-0 reconstructions stay bounded.
            with torch.no_grad():
                nn.init.normal_(self.head.weight, mean=0.0, std=0.01)
                nn.init.zeros_(self.head.bias)
        elif self.istft_head == "polar":
            self.head = nn.Linear(cfg.d_model, 2 * self.n_bins)
            # Vocos-style (log_mag, phase) head: start log-magnitude quiet and phase
            # centered so step-0 reconstructions stay bounded while cos^2 + sin^2 == 1
            # identically (zero origin singularity and zero phase-uncertainty shrinkage).
            with torch.no_grad():
                nn.init.normal_(self.head.weight, mean=0.0, std=0.02)
                nn.init.zeros_(self.head.bias)
                self.head.bias[: self.n_bins].fill_(-2.0)
        else:
            raise ValueError(
                f"unknown istft_head={self.istft_head!r} (expected 'complex'|'polar')"
            )

        self.register_buffer(
            "window",
            torch.hann_window(self.win_length, dtype=torch.float32),
            persistent=False,
        )

    def forward(self, z: torch.Tensor, target_len: int | None = None) -> torch.Tensor:
        # z: (B, latent_dim, T')
        x = self.in_proj(z.transpose(1, 2))  # (B, T', d_model)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm_mid(x).transpose(1, 2)  # (B, d_model, T')

        out_len = (
            int(target_len)
            if target_len is not None
            else int(z.size(-1)) * self.samples_per_frame
        )
        t_stft = out_len // self.hop_length + 1

        if x.size(-1) != t_stft:
            x = F.interpolate(x, size=t_stft, mode="linear", align_corners=False)

        for cn in self.convnext:
            x = cn(x)

        autocast_dev = "cuda" if z.device.type == "cuda" else "cpu"
        with torch.amp.autocast(device_type=autocast_dev, enabled=False):
            x32 = x.transpose(1, 2).float()  # (B, T_stft, d_model)
            x32 = F.layer_norm(
                x32,
                (x32.size(-1),),
                self.norm_out.weight.float() if self.norm_out.weight is not None else None,
                self.norm_out.bias.float() if self.norm_out.bias is not None else None,
                self.norm_out.eps,
            )
            spec_params32 = F.linear(
                x32,
                self.head.weight.float(),
                self.head.bias.float() if self.head.bias is not None else None,
            ).transpose(1, 2)
            if self.istft_head == "complex":
                re, im = spec_params32.chunk(2, dim=1)
                max_mag = 244.69193226422038  # math.exp(5.5), smooth safety ceiling only on extreme spikes
                mag = torch.sqrt(re.square() + im.square() + 1.0e-12)
                scale = (max_mag / mag).clamp_max(1.0)
                spec = torch.complex(re * scale, im * scale)
            else:
                log_mag, phase = spec_params32.chunk(2, dim=1)
                mag = torch.exp(log_mag.clamp(-12.0, 5.5))
                spec = torch.complex(mag * torch.cos(phase), mag * torch.sin(phase))
            win = self.window.to(device=spec.device, dtype=torch.float32)
            wav = torch.istft(
                spec,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
                window=win,
                center=True,
                length=out_len,
            )
        return wav.unsqueeze(1)


def build_decoder(
    latent_dim: int, cfg: DecoderCfg, samples_per_frame: int | None = None
) -> nn.Module:
    if cfg.decoder_type == "conv_film":
        return WaveformDecoder(latent_dim, cfg)
    if cfg.decoder_type == "transformer_istft":
        return TransformerVocosDecoder(latent_dim, cfg, samples_per_frame=samples_per_frame)
    raise ValueError(
        f"unknown decoder_type={cfg.decoder_type!r} (expected 'conv_film'|'transformer_istft')"
    )
