from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid")


class WandbCfg(_Base):
    enabled: bool = True
    project: str = "continuous-latent-ae"
    name: str | None = None


class RunCfg(_Base):
    run_id: str | None = None
    out_dir: str = "runs"
    seed: int = 0
    amp: bool = True
    amp_dtype: Literal["fp16", "bf16"] = "fp16"
    gpu_mem_fraction: float = Field(0.92, gt=0.0, le=1.0)
    wandb: WandbCfg = Field(default_factory=WandbCfg)
    hf_repo_id: str | None = None
    hf_private: bool = True
    hf_auto_publish: bool = False


class DataCfg(_Base):
    sample_rate: int = 16000
    segment_seconds: float = 3.0
    train_manifest: str
    # ``files`` is the established JSONL + random-file-access path.  ``tar``
    # consumes the optional, canonical packed representation produced by
    # scripts/prepare_audio_shards.py; train_manifest remains provenance.
    backend: Literal["files", "tar"] = "files"
    shard_manifest: str | None = None
    val_manifest: str | None = None
    num_workers: int = 4
    pin_memory: bool = True
    persistent_workers: bool = False
    prefetch_factor: int = 2
    shuffle_buffer_mb: int = Field(512, ge=1)
    repeat_short_clips: bool = False
    min_duration_seconds: float = Field(0.0, ge=0.0)
    max_hours: float = Field(0.0, ge=0.0)

    @model_validator(mode="after")
    def validate_backend(self) -> "DataCfg":
        if self.backend == "tar" and not self.shard_manifest:
            raise ValueError("data.shard_manifest is required when data.backend=tar")
        return self


class WaveAugCfg(_Base):
    enabled: bool = False
    noise_prob: float = 0.0
    noise_snr_min: float = 3.0
    noise_snr_max: float = 20.0
    lowpass_prob: float = 0.0
    lowpass_min_freq: float = 2000.0
    lowpass_max_freq: float = 8000.0
    gain_prob: float = 0.0
    gain_min: float = 0.5
    gain_max: float = 1.5
    clip_prob: float = 0.0
    clip_min: float = 0.5


class SpanMaskCfg(_Base):
    enabled: bool = False
    ratio: float = Field(0.25, ge=0.0, le=1.0)
    min_span_frames: int = Field(2, ge=1)
    max_span_frames: int = Field(8, ge=1)
    min_gap_frames: int = Field(1, ge=0)

    @model_validator(mode="after")
    def validate_span_range(self) -> "SpanMaskCfg":
        if self.max_span_frames < self.min_span_frames:
            raise ValueError("max_span_frames must be >= min_span_frames")
        return self


class NoiseCfg(_Base):
    enabled: bool = False
    std: float = Field(0.0, ge=0.0)


class AugCfg(_Base):
    clean_first_global_view: bool = False
    waveform_aug_global: WaveAugCfg = Field(default_factory=WaveAugCfg)
    waveform_aug_local: WaveAugCfg | None = None
    waveform_aug_local_mask: SpanMaskCfg = Field(default_factory=SpanMaskCfg)
    frontend_frame_global_mask: SpanMaskCfg = Field(default_factory=SpanMaskCfg)
    frontend_frame_local_mask: SpanMaskCfg = Field(default_factory=SpanMaskCfg)
    frontend_frame_noise: NoiseCfg = Field(default_factory=NoiseCfg)
    decoder_input_mask: SpanMaskCfg = Field(default_factory=SpanMaskCfg)
    decoder_input_noise: NoiseCfg = Field(default_factory=NoiseCfg)


class FrontendCfg(_Base):
    frontend_type: Literal["conv", "logmel"] = "conv"
    channels: list[PositiveInt]
    kernels: list[PositiveInt]
    strides: list[PositiveInt]
    groups: int = Field(1, ge=1)
    exact_padding: bool = False
    # Log-Mel frontend parameters (used when frontend_type == "logmel").
    sample_rate: PositiveInt = 16000
    n_mels: PositiveInt = 80
    mel_n_fft: PositiveInt = 512
    mel_win_length: PositiveInt = 400
    mel_hop_length: PositiveInt = 80
    mel_fmin: float = 0.0
    mel_fmax: float | None = None
    mel_eps: float = Field(1.0e-5, gt=0.0)
    mel_cmvn: bool = False

    @property
    def total_stride(self) -> int:
        conv_stride = math.prod(self.strides)
        if self.frontend_type == "logmel":
            return int(self.mel_hop_length) * conv_stride
        return conv_stride

    @model_validator(mode="after")
    def validate_stack(self) -> "FrontendCfg":
        if not self.channels or not (
            len(self.channels) == len(self.kernels) == len(self.strides)
        ):
            raise ValueError("channels, kernels, and strides must have the same non-zero length")
        if self.frontend_type == "logmel" and self.mel_win_length > self.mel_n_fft:
            raise ValueError("mel_win_length must be <= mel_n_fft")
        return self


class MHCCfg(_Base):
    enabled: bool = True
    num_streams: int = Field(2, ge=1)
    start_layer: int = Field(2, ge=0)
    period: int = Field(3, ge=1)
    sinkhorn_iters: int = Field(10, ge=1)
    tau: float = Field(0.05, gt=0.0)
    dropout: float = Field(0.0, ge=0.0, le=1.0)
    identity_mix: bool = True
    alpha_init: float = 0.01

    @model_validator(mode="after")
    def validate_identity_mix(self) -> "MHCCfg":
        if self.identity_mix and not 0.0 < self.alpha_init < 1.0:
            raise ValueError("alpha_init must be in (0, 1) when identity_mix is enabled")
        return self


class EncoderCfg(_Base):
    encoder_type: Literal["conformer", "fastconformer"] = "conformer"
    d_model: int = Field(256, ge=1)
    n_layers: int = Field(4, ge=1)
    num_heads: int = Field(4, ge=1)
    feedforward_dim: int = Field(768, ge=1)
    dropout: float = 0.1
    cnn_module_kernel: PositiveInt = 31
    conv_norm: Literal["batchnorm", "layernorm", "groupnorm"] = "batchnorm"
    use_se: bool = True
    use_mask_token: bool = False
    xscaling: bool = False
    mhc: MHCCfg = Field(default_factory=MHCCfg)

    @model_validator(mode="after")
    def validate_attention(self) -> "EncoderCfg":
        if self.d_model % (2 * self.num_heads):
            raise ValueError("d_model must be divisible by 2 * num_heads")
        if self.cnn_module_kernel % 2 == 0:
            raise ValueError("cnn_module_kernel must be odd")
        return self


class DecoderCfg(_Base):
    decoder_type: Literal["conv_film", "transformer_istft"] = "conv_film"
    # Legacy conv_film parameters
    channels: int = 256
    up_strides: list[PositiveInt] = Field(default_factory=lambda: [4, 4, 4, 4, 5])
    up_kernels: list[PositiveInt] = Field(default_factory=lambda: [8, 8, 8, 8, 10])
    res_blocks_per_up: int = 2
    res_dilations: list[int] = Field(default_factory=lambda: [1, 3, 9])
    film_hidden: int = 128
    # Hybrid Transformer + Vocos iSTFT parameters
    d_model: int = Field(384, ge=1)
    n_layers: int = Field(4, ge=1)
    num_heads: int = Field(6, ge=1)
    feedforward_dim: int = Field(1536, ge=1)
    convnext_layers: int = Field(2, ge=0)
    convnext_kernel: PositiveInt = 7
    dropout: float = Field(0.0, ge=0.0, le=1.0)
    istft_n_fft: PositiveInt = 640
    istft_hop_length: PositiveInt = 160
    istft_win_length: PositiveInt = 640
    istft_head: Literal["complex", "polar"] = "complex"

    @model_validator(mode="after")
    def validate_stack(self) -> "DecoderCfg":
        if self.decoder_type == "conv_film":
            if not self.up_strides or len(self.up_strides) != len(self.up_kernels):
                raise ValueError("up_strides and up_kernels must have the same non-zero length")
        else:
            if self.d_model % (2 * self.num_heads):
                raise ValueError("decoder d_model must be divisible by 2 * num_heads")
            if self.convnext_kernel % 2 == 0:
                raise ValueError("decoder convnext_kernel must be odd")
            if self.istft_win_length > self.istft_n_fft:
                raise ValueError("istft_win_length must be <= istft_n_fft")
            if self.istft_hop_length > self.istft_win_length // 2:
                raise ValueError("istft_hop_length must be <= istft_win_length // 2 for NOLA/COLA")
        return self


class ProjectorCfg(_Base):
    hidden_dim: int = 2048
    output_dim: int = 64
    n_hidden_layers: int = 2


class TargetProjectorCfg(_Base):
    enabled: bool = False
    output_dim: int | None = Field(default=None, ge=1)


class PredictorCfg(_Base):
    enabled: bool = False
    d_model: int = Field(256, ge=1)
    n_layers: int = Field(2, ge=1)
    num_heads: int = Field(4, ge=1)
    feedforward_dim: int = Field(1024, ge=1)
    dropout: float = Field(0.0, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_attention(self) -> "PredictorCfg":
        if self.d_model % (2 * self.num_heads):
            raise ValueError("predictor d_model must be divisible by 2 * num_heads")
        return self


class ModelCfg(_Base):
    frontend: FrontendCfg
    encoder: EncoderCfg = Field(default_factory=EncoderCfg)
    decoder: DecoderCfg = Field(default_factory=DecoderCfg)
    projector: ProjectorCfg = Field(default_factory=ProjectorCfg)
    target_projector: TargetProjectorCfg = Field(default_factory=TargetProjectorCfg)
    predictor: PredictorCfg = Field(default_factory=PredictorCfg)


class STFTCfg(_Base):
    fft_sizes: list[int] = Field(default_factory=lambda: [256, 512, 1024, 2048])
    hop_ratio: float = 0.25
    win_ratio: float = 1.0
    center: bool = True
    window: str = "hann"
    logmag_eps: float = 1.0e-3
    sc_weight: float = 0.1
    mag_weight: float = 1.0
    logmag_weight: float = 1.0
    complex_weight: float = Field(0.0, ge=0.0)


class MelCfg(_Base):
    n_mels: int = 80
    n_fft: int = 1024
    hop_length: int = 256
    win_length: int = 1024
    fmin: float = 0.0
    fmax: float | None = None
    window: str = "hann"
    logmag_eps: float = 1.0e-3
    sc_weight: float = 0.0
    mag_weight: float = 1.0
    logmag_weight: float = 1.0


class JEPACfg(_Base):
    weight: float = 1.0
    num_globals: int = Field(2, ge=1)
    num_locals: int = Field(4, ge=1)
    stop_grad_target: bool = False
    masked_only: bool = False
    loss_type: Literal["mse", "infonce"] = "mse"
    infonce_temp: float = Field(0.1, gt=0.0)
    infonce_min_neg_lag: int = Field(2, ge=0)
    infonce_masked_negatives_only: bool = True
    target_source: Literal["encoder", "frontend"] = "encoder"
    sum_over_dim: bool = False


class SIGRegCfg(_Base):
    weight: float = 0.05
    num_slices: int = Field(1024, ge=1)
    t_max: float = 5.0
    n_points: int = Field(17, ge=3)
    global_views_only: bool = False
    shuffled_marginal: bool = False
    group_size: int = Field(80, ge=8)

    @model_validator(mode="after")
    def validate_points(self) -> "SIGRegCfg":
        if self.n_points % 2 == 0:
            raise ValueError("n_points must be odd")
        return self


class VISRegCfg(_Base):
    weight: float = 0.05
    num_projections: int = Field(256, ge=1)
    mode: Literal["pooled", "per_timestep"] = "pooled"
    utt_weight: float = Field(0.0, ge=0.0)
    cross_utt_var_weight: float = Field(0.0, ge=0.0)
    temp_diff_weight: float = Field(0.0, ge=0.0)
    temp_diff_lag: int = Field(5, ge=1)
    temp_diff_shape_weight: float = Field(0.0, ge=0.0)
    global_views_only: bool = False


class OnlineProbeCfg(_Base):
    enabled: bool = False
    lr: float = Field(1.0e-3, gt=0.0)
    weight_decay: float = Field(1.0e-5, ge=0.0)
    val_samples: int = Field(128, ge=1)
    max_vocab_rows: int = Field(50000, ge=100)


class AdvCfg(_Base):
    enabled: bool = False
    adv_weight: float = 1.0
    fm_weight: float = 2.0
    adv_start_step: int = 0
    fm_start_step: int = 20000
    lr: float = 2.0e-4
    betas: list[float] = Field(default_factory=lambda: [0.8, 0.99])
    periods: list[int] = Field(default_factory=lambda: [2, 3, 5, 7, 11])
    disc_channels: list[int] = Field(default_factory=lambda: [16, 64, 128, 256])
    loss_type: Literal["lsgan", "hinge"] = "lsgan"
    adaptive: bool = False
    adaptive_max: float = 10


class LossCfg(_Base):
    recon_type: Literal["stft", "mel"] = "stft"
    recon_views: Literal["global", "local", "local_first", "global_local", "all"] = "global"
    recon_weight: float = 0.005
    wav_l1_weight: float = Field(0.0, ge=0.0)
    recon_log_start_step: int = 1000
    reg_type: Literal["sigreg", "visreg"] = "sigreg"
    stft: STFTCfg = Field(default_factory=STFTCfg)
    mel: MelCfg = Field(default_factory=MelCfg)
    jepa: JEPACfg = Field(default_factory=JEPACfg)
    sigreg: SIGRegCfg = Field(default_factory=SIGRegCfg)
    visreg: VISRegCfg = Field(default_factory=VISRegCfg)
    adv: AdvCfg = Field(default_factory=AdvCfg)


class SchedulerCfg(_Base):
    warmup_steps: int = Field(2000, ge=0)
    total_steps: int | None = Field(None, ge=1)
    min_lr_ratio: float = Field(0.0, ge=0.0, le=1.0)


class OptimCfg(_Base):
    lr: float = 5.0e-4
    betas: list[float] = Field(default_factory=lambda: [0.9, 0.999])
    eps: float = 1.0e-8
    weight_decay: float = 1.0e-2
    scheduler: SchedulerCfg = Field(default_factory=SchedulerCfg)
    grad_clip: float = 1.0
    separate_decoder_optim: bool = False
    decoder_lr: float | None = Field(default=None, gt=0.0)
    decoder_weight_decay: float = Field(1.0e-4, ge=0.0)
    decoder_grad_clip: float | None = Field(default=None, gt=0.0)


class TrainCfg(_Base):
    batch_size: int = Field(50, ge=1)
    grad_accum_steps: int = Field(1, ge=1)
    max_steps: int = Field(30000, ge=1)
    log_interval_steps: int = Field(10, ge=1)
    eval_interval_steps: int = Field(5000, ge=1)
    save_interval_steps: int = Field(10000, ge=1)
    probe_interval_steps: int = Field(1000, ge=1)
    val_batches: int | None = None
    online_probe: OnlineProbeCfg = Field(default_factory=OnlineProbeCfg)


class ClassificationProbeCfg(_Base):
    enabled: bool = False
    train_manifest: str | None = None
    dev_manifest: str | None = None
    label_key: str
    steps: int = Field(2000, ge=1)
    hidden: int = Field(256, ge=1)
    batch_size: int = Field(64, ge=1)
    lr: float = Field(3.0e-4, gt=0)
    seed: int = 0
    segment_seconds: float | None = Field(default=None, gt=0)


class EmotionCfg(ClassificationProbeCfg):
    label_key: str = "emotion"


class GenderCfg(ClassificationProbeCfg):
    label_key: str = "gender"
    steps: int = 1500
    hidden: int = 128


class AsrCfg(_Base):
    enabled: bool = True
    train_manifest: str | None = None
    dev_manifest: str | None = None
    text_key: str = "text"
    steps: int = Field(1000, ge=1)
    batch_size: int = Field(16, ge=1)
    segment_seconds: float = Field(15.0, gt=0)
    max_samples: int = Field(500, ge=0)
    seed: int = 0


class EvalCfg(_Base):
    enabled: bool = True
    emotion: EmotionCfg = Field(default_factory=EmotionCfg)
    gender: GenderCfg = Field(default_factory=GenderCfg)
    asr: AsrCfg = Field(default_factory=AsrCfg)


class Config(_Base):
    run: RunCfg = Field(default_factory=RunCfg)
    data: DataCfg
    aug: AugCfg = Field(default_factory=AugCfg)
    model: ModelCfg
    loss: LossCfg = Field(default_factory=LossCfg)
    optim: OptimCfg = Field(default_factory=OptimCfg)
    train: TrainCfg = Field(default_factory=TrainCfg)
    eval: EvalCfg = Field(default_factory=EvalCfg)

    @model_validator(mode="after")
    def validate_frame_rate(self) -> "Config":
        if (
            self.model.decoder.decoder_type == "conv_film"
            and math.prod(self.model.frontend.strides) != math.prod(self.model.decoder.up_strides)
        ):
            raise ValueError("frontend and decoder stride products must match")
        return self
