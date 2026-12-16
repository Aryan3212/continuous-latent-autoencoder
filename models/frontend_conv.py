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


def _build_conv_stack(in_ch: int, cfg: FrontendCfg) -> nn.Sequential:
    layers: list[nn.Module] = []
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
    return nn.Sequential(*layers)


class ConvFrontend(nn.Module):
    """Strided convolutional waveform frontend."""

    def __init__(self, cfg: FrontendCfg):
        super().__init__()
        self.net = _build_conv_stack(1, cfg)
        self.out_channels = cfg.channels[-1]
        self.total_stride = cfg.total_stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LogMelFrontend(nn.Module):
    """FP32 80-bin Log-Mel spectrogram + exact-padded strided Conv1d subsampler.

    Matches GLaS-JEPA (25 ms window, 5 ms hop -> 200 Hz Mel, stride-4 Conv -> exact 50 Hz)
    while preserving relative utterance loudness by default (``mel_cmvn=False``) so the
    downstream Vocos decoder can synthesize matched-loudness waveforms. When
    ``mel_cmvn=True``, subtracts per-bin mean (channel/EQ tilt) and divides by the
    utterance-global scalar std to avoid amplifying silent high-frequency bins.
    """

    def __init__(self, cfg: FrontendCfg):
        super().__init__()
        import torchaudio

        self.n_fft = int(cfg.mel_n_fft)
        self.win_length = int(cfg.mel_win_length)
        self.hop_length = int(cfg.mel_hop_length)
        self.mel_eps = float(cfg.mel_eps)
        self.cmvn = bool(cfg.mel_cmvn)
        self.melspec = torchaudio.transforms.MelSpectrogram(
            sample_rate=int(cfg.sample_rate),
            n_fft=self.n_fft,
            win_length=self.win_length,
            hop_length=self.hop_length,
            f_min=float(cfg.mel_fmin),
            f_max=cfg.mel_fmax,
            n_mels=int(cfg.n_mels),
            power=2.0,
            center=True,
        )
        win = self.melspec.spectrogram.window.detach().float().cpu()
        pad_l = (self.n_fft - self.win_length) // 2
        pad_r = self.n_fft - self.win_length - pad_l
        win_padded = F.pad(win, (pad_l, pad_r))
        n_freqs = self.n_fft // 2 + 1
        k = torch.arange(n_freqs, dtype=torch.float32).unsqueeze(1)
        n = torch.arange(self.n_fft, dtype=torch.float32).unsqueeze(0)
        ang = 2.0 * math.pi * k * n / float(self.n_fft)
        dft_cos = (win_padded.unsqueeze(0) * torch.cos(ang)).unsqueeze(1).contiguous()
        dft_sin = (-win_padded.unsqueeze(0) * torch.sin(ang)).unsqueeze(1).contiguous()
        mel_fb_t = self.melspec.mel_scale.fb.detach().float().cpu().t().contiguous()
        self.register_buffer("_dft_cos", dft_cos, persistent=False)
        self.register_buffer("_dft_sin", dft_sin, persistent=False)
        self.register_buffer("_mel_fb_t", mel_fb_t, persistent=False)

        self.net = _build_conv_stack(int(cfg.n_mels), cfg)
        self.out_channels = cfg.channels[-1]
        self.total_stride = cfg.total_stride

    def _conv_melspec(self, wav: torch.Tensor) -> torch.Tensor:
        pad = self.n_fft // 2
        if wav.size(-1) > pad:
            left = wav[:, 1 : pad + 1].flip(-1)
            right = wav[:, -pad - 1 : -1].flip(-1)
            wav_pad = torch.cat((left, wav, right), dim=-1).unsqueeze(1)
        else:
            wav_pad = F.pad(wav.unsqueeze(1), (pad, pad), mode="reflect")
        re = F.conv1d(wav_pad, self._dft_cos.float(), stride=self.hop_length)
        im = F.conv1d(wav_pad, self._dft_sin.float(), stride=self.hop_length)
        power = re.square() + im.square()
        return torch.matmul(self._mel_fb_t.float(), power)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, L)
        autocast_dev = x.device.type if x.device.type in ("cuda", "xla", "cpu") else "cpu"
        with torch.autocast(device_type=autocast_dev, enabled=False):
            wav = x.squeeze(1).float()                          # (B, L)
            mel = self._conv_melspec(wav) if x.device.type == "xla" else self.melspec(wav)  # (B, n_mels, floor(L/hop)+1)
            t_mel = max(1, math.ceil(wav.size(-1) / self.hop_length))
            mel = mel[..., :t_mel]                              # (B, n_mels, ceil(L/hop))
            h = torch.log(mel.clamp_min(0.0) + self.mel_eps)
            if self.cmvn:
                mean = h.mean(dim=-1, keepdim=True)
                h_centered = h - mean
                std = h_centered.std(dim=(-2, -1), keepdim=True, unbiased=False).clamp_min(1.0e-5)
                h = h_centered / std
            else:
                h = (h + 5.0) * 0.25
        return self.net(h.to(dtype=x.dtype))


def build_frontend(cfg: FrontendCfg) -> nn.Module:
    """Construct the configured acoustic frontend (raw-wave Conv or Log-Mel)."""
    if cfg.frontend_type == "logmel":
        return LogMelFrontend(cfg)
    if cfg.frontend_type == "conv":
        return ConvFrontend(cfg)
    raise ValueError(f"unknown frontend_type={cfg.frontend_type!r}")
