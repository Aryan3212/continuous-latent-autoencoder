# Issue log (repo-wide)

Date format: `YYYY-MM-DD`

## 2026-12-16 — PyTorch/XLA (`TPU v5e-8`) Stage-1 SSL Trainer (`train_tpu.py` & `kaggle_train_tpu.ipynb`)

- **XLA-Safe Frontend & Isotropic Regularizers (`models/frontend_conv.py`, `models/sigreg.py`, `models/visreg.py`, `tests/test_v2_components.py`):**
  - Added non-persistent (`persistent=False`, leaving `state_dict` keys unchanged) FP32 real cosine/sine DFT Conv1d basis buffers and `_conv_melspec` (slice-flip reflect padding + `F.conv1d` + mel filterbank `matmul`) in `LogMelFrontend`, dispatched automatically on `xla` devices to bypass complex `torch.stft` / `fft_r2c`, verified within `1e-4` of `torchaudio.transforms.MelSpectrogram`.
  - Updated `SIGReg` and `VISReg` to disable `"xla"` autocast explicitly, sample CPU-seeded `SIGReg` random slice matrices before `.to(device)` on XLA, and compute/cache `VISReg` quantile `torch.erfinv` targets in FP32 on CPU keyed by `(int(B), str(device))`.
- **Dedicated 8-Core `TPU v5e-8` Trainer & Kaggle Notebook (`train_tpu.py`, `kaggle_train_tpu.ipynb`, `CODEBASE.md`):**
  - Added `train_tpu.py`: pre-decodes the 50h subset once in 16 threads into a single `~1.6 GB` memory-mapped PCM16 cache on `/kaggle/tmp` before `xmp.spawn(..., start_method="spawn")`, runs 100% static-shape `bf16` MXU forward/backward steps with `torch_xla.core.functions.all_gather` + `reg_scale = world_size` and single-sync `xm.all_reduce`, runs a detached CPU `_TPUOnlineCTCProbe` evaluated on fixed `(16, 1, 64000)` validation batches, logs identical W&B diagnostics, and saves CUDA-compatible CPU checkpoints via `xm.save(..., master_only=True)` with background HF Hub auto-publish.
  - Added `kaggle_train_tpu.ipynb`: 6-cell Kaggle `TPU v5e-8` notebook (`10/core × 8 cores × 4.0s = 80` global batch = `320 s/step`, `25,000` steps) with automatic `torch_xla[tpu]` / `torchaudio` wheel bootstrap if absent on the host VM.

## 2026-12-16 — v3.6 Clean 50h Zero-Repeat SSL MVCT Fixes: Faithful GLaS-JEPA & Continuous wav2vec 2.0

- **Data, CMVN, and Span-Masking Fixes (`schema.py`, `data_loading.py`, `models/frontend_conv.py`):**
  - Added `data.min_duration_seconds` and `data.max_hours` to `DataCfg` / `AudioDataset` (with parallel 8-thread `sf.info` 50h subset construction in `kaggle_train_v2.ipynb`) so `repeat_short_clips: false` (`min_duration_seconds: 3.5, segment_seconds: 4.0`) eliminates periodic `_repeat_crop` copy-paste shortcuts and duplicate InfoNCE false negatives while keeping 3.5–4.0s uncropped clips active for `_OnlineCTCProbe`.
  - Added `SpanMaskCfg.min_gap_frames` (default `1`) in `make_span_masks` to prevent 160–200 ms spans from coalescing into 400–800 ms blind super-spans.
  - Updated `LogMelFrontend(mel_cmvn=True)` to combine per-bin mean subtraction with utterance-global scalar std normalization so quiet high-frequency MP3 noise bins are not amplified to unit variance.
- **Continuous wav2vec 2.0, GLaS-JEPA, and VISReg Fixes (`models/autoencoder.py`, `train.py`, `configs/v3_6_subset_mvct_50hz.yaml`, `tests/test_v2_components.py`):**
  - Added DDP-wrapped `TargetProjector` (`LayerNorm(C) + Linear(C, P)` on `Autoencoder`) for `loss.jepa.target_source: frontend`, removing the `model.encoder.module.in_proj` DDP bypass and decoupling frontend target projection from `projector(z_L8)`.
  - Upgraded `_global_local_jepa_loss` (`loss_type="infonce"`) to exclude overlapping-receptive-field neighbors (`|t_q - t_k| <= infonce_min_neg_lag`), restrict distractors to masked valid speech frames (`infonce_masked_negatives_only: true`), mask trailing padded frames via `valid_mask`, and eliminate `.item()` CUDA syncs.
  - Removed broken `within_clip` VISReg mode and obsolete `configs/v3_5_multiview_lejepa_50hz.yaml`; added `VISRegCfg.cross_utt_var_weight` (1D cross-utterance variance hinge blocking RoPE positional shortcuts in `pooled` mode) and `temp_diff_shape_weight` (default `0.0`), plus per-microbatch `SIGReg` slice seeding under `grad_accum > 1`.
  - Added `configs/v3_6_subset_mvct_50hz.yaml` (`50h`, `25k` steps = `2,222` exposure-hours = `~44.4` epochs, `mean_D` MSE + all-token `SIGReg` `weight=0.00008` with `0%` false grad-clipping), skipped untrained-decoder audio eval on `recon_weight=0.0` runs in `kaggle_train_v2.ipynb`, and tightened `extract_clae` `batch_size=4` in `kaggle_eval_v2.ipynb`.

## 2026-12-12 — v3.2 Pure Continuous SSL: Full Marginal Dynamic VISReg, lag-3 diagnostics, and Goldilocks SIGReg

- **Full Marginal VISReg + 60 ms Dynamic VISReg (`models/visreg.py`, `train.py`):**
  - Unified `pooled` (`Full Marginal`, `N = B_global * V * T' >> P`) and `per_timestep` VISReg in `train.py` so `pooled` now honors `global_views_only`, `utt_weight`, and `temp_diff_weight` / `temp_diff_lag` (fixing `B=64 < D=128` rank blindness in `per_timestep` while penalizing both white-noise `rho=0` and low-pass `rho->1` collapse via `Var(p_t)=1` + `Var(p_{t+60ms}-p_t)=1 <=> rho(60ms)=0.5`).
  - Replaced single-size `_cached_B` cache in `VISReg._get_target` with a per-`(B, device)` cache so alternating frame (`16,000`) and temporal-difference (`15,808`) populations avoid recomputing `erfinv` every step.
  - Added detached empirical 60 ms (`lag=3`) Pearson autocorrelation diagnostics (`latent/z/lag3_corr`, `projector/p/lag3_corr`) to training logs.
- **v3.2 Pure SSL config & Kaggle notebook (`configs/v3_2_pure_ssl_50hz.yaml`, `kaggle_train_v2.ipynb`, `tests/test_v2_components.py`):**
  - Added `configs/v3_2_pure_ssl_50hz.yaml` (`mel_cmvn: true`, 50% `80–200 ms` `[MASK]` spans, `lr=1.5e-4`, default Full Marginal Dynamic VISReg `weight=2.0, temp_diff=1.0, lag=3`, and pre-tuned Goldilocks `SIGReg` `weight=0.0008` selectable via `loss.reg_type=sigreg`), updated `kaggle_train_v2.ipynb` Cell 5/6 defaults, and added unit tests.

## 2026-12-12 — Add v3 checkpoints to `kaggle_eval_v2.ipynb` and v3.1 low-SIGReg presets

- Updated `kaggle_eval_v2.ipynb` to evaluate `v3-glasjepa-joint-25k` (`step-025000`), `v3-glasjepa-repr-25k` (`step-002500` pre-whitening sweet spot and `step-025000`), and `v2_3-linproj-mask-10k` alongside `mel_80` and `wavlm`, including L4 Linear/BiLSTM CER & WER and held-out MR-STFT/STOI/PESQ.
- Updated `kaggle_train_v2.ipynb` Cell 6 with v3.1 low-SIGReg (`loss.sigreg.weight=0.0002`) override presets matching GLaS-JEPA's `sum-MSE` to `SIGReg` gradient ratio.

## 2026-12-11 — v3 True GLaS-JEPA (`configs/v3_glasjepa_50hz.yaml`) & FP32 80-bin `LogMelFrontend`

- **FP32 80-bin Log-Mel 50 Hz frontend (`schema.py`, `models/frontend_conv.py`, `models/autoencoder.py`, `train.py`, eval loaders):**
  - Added `FrontendCfg.frontend_type: "logmel"` (`LogMelFrontend` + `build_frontend()` + `FrontendCfg.total_stride`): computes FP32 80-bin Log-Mel (`25 ms` win, `5 ms` hop → 200 Hz, exact `ceil(L / hop)` framing, fixed scaling preserving loudness when `mel_cmvn: false`) followed by a 2-stage exact-padded stride-2×2 Conv1d subsampler (`total_stride = 320` → exact 50 Hz). Wired across `Autoencoder`, `train.py`, `eval/eval_recon.py`, `eval/repr_bench.py`, `eval/common.py`, `scripts/reconstruct_audio.py`, and `kaggle_eval_v2.ipynb`.
- **Exact GLaS-JEPA SIGReg & config (`schema.py`, `train.py`, `configs/v3_glasjepa_50hz.yaml`, `kaggle_train_v2.ipynb`, `tests/test_v2_components.py`):**
  - Added `SIGRegCfg.global_views_only` (default `false`) so Full Marginal SIGReg regularizes only unmasked target tokens (`p_cat[:g]`) when `true`.
  - Added `configs/v3_glasjepa_50hz.yaml`: 80-bin Log-Mel 50 Hz frontend, 8-layer LayerNorm Conformer (`cnn_module_kernel=31`), shared token-wise linear `384 → 128` projector (no separate predictor), 5.0s crops (`250` frames, `1` clean global + `1` 50%-masked `160–280 ms` local view), masked-only stop-grad JEPA (`weight=1.0`) + `SIGReg` (`weight=0.01`, `num_slices=256`, `global_views_only=true`), and clean global-0 Vocos reconstruction (`recon_weight=0.0` base, `0.25` for unified codec).

## 2026-12-11 — Standalone Kaggle offline Bengali ASR & recon eval notebook (`kaggle_eval_v2.ipynb`)

- Added `kaggle_eval_v2.ipynb`: zero-secrets Kaggle GPU evaluation notebook that pre-decodes 3,400 unseen Bengali.AI Speech `val` clips once in parallel (avoiding repeated FUSE reads), fetches public checkpoints from `aryan3212/clae-checkpoints` and `aryan3212/clae-bengali-encoder`, and runs matched 3,000-step Linear + 2-layer BiLSTM CTC ASR probes (L8 + L4) plus held-out MR-STFT/STOI/ESTOI/PESQ against `mel_80`, `microsoft/wavlm-base-plus`, and `v2_random`.
- Updated `eval/eval_asr_baselines.py` `_load_wav` to decode via `soundfile` + `torchaudio.functional.resample` instead of `torchaudio.load` (preventing `torchcodec` failures on `torchaudio >= 2.9`).

## 2026-12-11 — v2.4 masked-position-only JEPA (`loss.jepa.masked_only`) & lightweight RoPE `LatentPredictor`

- **Masked-only JEPA & predictor head (`schema.py`, `models/predictor.py`, `models/autoencoder.py`, `train.py`):**
  - Added `loss.jepa.masked_only` (default `false` for backward compatibility): when `true`, `_global_local_jepa_loss` computes MSE strictly on masked local positions (`local_mask == 1`) instead of averaging across unmasked frames and globals, supporting both `stop_grad_target: true` and `false`.
  - Added optional `LatentPredictor` (`models/predictor.py`, `model.predictor.enabled: true`): a lightweight 2-layer Pre-LN RoPE Transformer (`d_model=256, num_heads=4, ff=1024`, ~1.7M params, zero BatchNorm) mapping masked local encoder outputs `z_l` into target projection space `P` while `projector` maps clean global views `z_g` for VISReg + target centers; fully wired into DDP, `repr_params`, and grad-norm/update logging.
- **Notebook & tests (`kaggle_train_v2.ipynb`, `tests/test_v2_components.py`):**
  - Added v2.4 pure masked-JEPA (`recon=0`) and joint masked-JEPA + Vocos (`recon=0.25`) override presets plus `metrics.jsonl` persistence in `/kaggle/working/eval_outputs/{RUN_ID}/` in Cell 7; added unit tests verifying masked-only gradient routing and zero-BatchNorm `LatentPredictor`.

## 2026-12-10 — v2.2 cleanups: unpadded + middle-layer online CTC probe, NaN-free grad-norm logging, calmer Conformer optimizer, and 5k ablation knobs

- **Online CTC probe & telemetry cleanup (`train.py`):**
  - Stored exact unpadded waveforms (`wav[:valid_samples]`) in `_OnlineCTCProbe` validation items and evaluated clips individually without trailing zeros, removing the zero-padding train/eval mismatch against `repeat_short_clips: true` that caused `probe/val_cer` / `val_nonempty_frac` oscillation.
  - Added a second detached linear CTC probe on the middle Conformer layer (`n_layers // 2`, captured via forward hook with zero DDP tuple overhead) logging `probe/mid_online_ctc_loss`, `probe/mid_val_cer`, and `probe/mid_val_nonempty_frac` alongside final layer `z` (backward-compatible with existing checkpoints).
  - Filtered non-finite FP16 `GradScaler` overflow checks out of `optim/*_grad_norm_preclip` averages/maxes (keeping overflow tracking in `optim/nonfinite_grad_total` and `amp/skipped_update_fraction`) and clamped denominators in `_reduce_metric_totals` to eliminate `Inf`/`NaN` dots on W&B charts.
- **Conformer stability & fast 5k ablation workflow (`configs/colab_10k_v2.yaml`, `kaggle_train_v2.ipynb`, `colab_train_v2.ipynb`, `tests/test_v2_components.py`):**
  - Tuned Conformer optimizer defaults (`optim.lr: 3.0e-4`, `optim.betas: [0.9, 0.98]`, `optim.grad_clip: 2.0`, keeping `decoder_lr: 5.0e-4`) and probe LR (`5.0e-4`) to smooth out the step `2k–6k` post-warmup oscillation observed in `v2_1-10k-kg`.
  - Added `MAX_STEPS` (default `5000`, auto-syncing cosine `total_steps` and `warmup_steps`) and `EXTRA_OVERRIDES` ablation knobs to both notebooks, persisted small eval summaries + 5 audio clips to `/kaggle/working/eval_outputs/{RUN_ID}/` in Kaggle Cell 7, and expanded unit tests in `tests/test_v2_components.py`.

## 2026-12-02 — Added standalone Kaggle v2 training notebook (`kaggle_train_v2.ipynb`)

- Copied `colab_train_v2.ipynb` into `kaggle_train_v2.ipynb` adapted directly for Kaggle Notebooks: `/kaggle/working` repo checkout, `kaggle_secrets.UserSecretsClient`, fast ~5-second `train.csv`-only manifest building (zero FUSE `stat()`/`scandir` over 963k MP3s on `/kaggle/input/bengaliai-speech`), temporary run storage under `/kaggle/tmp/runs` (avoiding the 20 GB `/kaggle/working` cap while keeping HF Hub auto-publish/resume), and `torch.distributed.run` DDP support for `GPU T4 x2` (`bs=32/gpu, accum=1, B_global=64`). Also replaced per-row `Path.resolve()` with `os.path.abspath()` in `scripts/housekeeping.py` `build_manifests_only` to eliminate millions of redundant `lstat()` syscalls.

## 2026-12-02 — v2.1 live-telemetry fixes: Vocos polar iSTFT head, clean+masked `global_local` reconstruction, and 100 ms temporal-difference VISReg

- **Phase-safe loudness & decoder stability (`models/decoder_generator.py`, `configs/colab_10k_v2.yaml`):**
  - Replaced `3 * n_bins` `(log_mag, cos_raw, sin_raw)` normalization in `TransformerVocosDecoder` (`istft_head="polar"`) with Vocos-style `2 * n_bins` `(log_mag, phase)` (`exp(log_mag) * (cos(phase) + i sin(phase))`), guaranteeing exact unit phase magnitude ($\cos^2 + \sin^2 = 1$), $1$-Lipschitz smooth phase derivatives without origin singularities, and bounded $\le 1$ `log_mag` gradients near silence.
  - Switched `configs/colab_10k_v2.yaml` to `istft_head: polar`, `wav_l1_weight: 0.0`, `stft.complex_weight: 0.0`, `stft.sc_weight: 0.5`, and `recon_weight: 1.0`, eliminating the phase-uncertainty amplitude shrinkage (`decoder_output_rms = 0.015` vs `input_rms = 0.106`) observed in the live step-2,700 run.
- **Within-utterance phonetic dynamics & clean view-0 routing (`schema.py`, `train.py`, `configs/colab_10k_v2.yaml`):**
  - Added `aug.clean_first_global_view` (`true` in `colab_10k_v2.yaml`) so global view 0 (`z_a`) uses the exact unaugmented waveform for both reconstruction and `_OnlineCTCProbe` while global view 1 retains additive noise for JEPA invariance.
  - Added `loss.recon_views="global_local"` to decode both clean global view 0 (`z_a`) and 25%-masked local view 0 (`z_mask`) against clean `wav_a`, requiring the Conformer to preserve frame-level formants and inpaint masked `40–100 ms` phoneme spans instead of pooling static clip averages.
  - Added `loss.visreg.temp_diff_weight` (`0.5`) and `temp_diff_lag` (`5` frames = `100 ms` at 50 Hz) to regularize `(p_{b,t+lag} - p_{b,t})` across independent utterances in `per_timestep` VISReg, mathematically forbidding both static speaker-only collapse (`p_rank_per_t == p_rank_utt`) and shared positional shortcuts; lowered encoder `optim.weight_decay` (`5e-2 -> 1e-4`) and `loss.jepa.weight` (`1.0 -> 0.25`) to prevent rank crushing (`z_rank = 7.8`).
  - Added live `p_rank_res`, `visreg/temp_diff_loss`, and `recon/rms_ratio` W&B diagnostics, set Colab L4/T4 auto-batching to `bs=32, accum=2` (safe ~11.5 GB peak VRAM with `global_local` decoding; `bs=64, accum=1` on A100) with fresh `RUN_ID = "v2_1-50hz-vocos-visreg-10k"` in `colab_train_v2.ipynb`, and added unit tests in `tests/test_v2_components.py`.

## 2026-12-02 — Non-overwriting HF checkpoint uploads & Colab notebook streaming/resume fixes

- **Non-overwriting Hugging Face checkpoint naming (`scripts/housekeeping.py`, `train.py`):**
  - Updated `publish_checkpoint()` and `_maybe_publish_hf()` to upload checkpoints to `<config_stem>/<run_id>/<config_stem>-<run_id>-step-<06d>-<YYYYMMDD_HHMMSS>.pt` (alongside `config.yaml` and `README.md` in that subdirectory), preventing newer steps or separate config experiments from overwriting previous checkpoints on HF Hub.
  - Added `--config-name`, `--run-id`, and `--prefix` latest-step resolution to `fetch_checkpoint()` / `fetch-checkpoint` so Colab auto-resume downloads the highest-step (then latest-timestamp) checkpoint for the active `(config, run_id)` while preserving explicit `--filename` and legacy `last.pt` fallback.
- **Colab notebook fixes (`colab_train_v2.ipynb`):**
  - Parameterized `CONFIG_PATH` in Cell 5 and wired it into Cells 5–7; replaced multiline `!` shell escapes in Cells 5 and 7 with `subprocess.Popen` (fixing literal `{RESUME_PATH}` / `{val_clean}` expansion on Colab) and enabled live unbuffered stdout/stderr streaming in Cell 6.

## 2026-12-01 — Adversarial v2 hardening: FP32 direct-complex Vocos head, P=64 global-only VISReg, repeat-tiling, and detached online CTC probe

- **Decoder & VISReg mathematical hardening:**
  - Moved `TransformerVocosDecoder.norm_out` and `head` inside the `FP32` (`autocast(enabled=False)`) boundary (`models/decoder_generator.py`) to prevent `CopyBackward0` FP16 `GradScaler` overflows on T4 GPUs, added `istft_head="complex"` (`2 * n_bins` direct `(real, imag)` complex STFT head with `0.01` init and smooth spike cap, eliminating polar origin $1/r$ singularities and antipodal phase traps) alongside hardened `"polar"`, and inferred `samples_per_frame` dynamically when `target_len=None`.
  - Un-bottlenecked `model.projector.output_dim` from `16` to `64` in `configs/colab_10k_v2.yaml`, added `loss.visreg.global_views_only=true` (`train.py`) so `[MASK]`-corrupted local views are excluded from `per_timestep` VISReg, normalized finite-batch `VISReg` quantile targets to unit RMS (`models/visreg.py`), shortened `frontend_frame_local_mask` to single-phoneme `40–100 ms` (`2–5` frame, `25%`) spans, and raised `wav_l1_weight=2.0` and `stft.complex_weight=1.0`.
  - Added `data.repeat_short_clips=true` (`data_loading.py`) to repeat-tile `< 3.0s` clips during training while preserving raw `orig_samples` and `valid_samples`, eliminating trailing zero-padding silence pileups at late timesteps in `per_timestep` VISReg.
- **In-loop detached online Bengali CTC probe & runtime polish:**
  - Added `_OnlineCTCProbe` (`train.py`, `schema.py`, `train.online_probe`): builds a character vocabulary from `train_manifest`, trains a detached `LayerNorm -> Linear` CTC head on `z_a.detach()` using uncropped microbatch items (`orig_samples <= segment_samples`, zero gradients into encoder), and logs live `probe/online_ctc_loss`, `probe/val_cer`, and `probe/val_nonempty_frac` on held-out `val_manifest` clips every `500` steps, plus `p_rank_per_t` and `optim/decoder_lr`.
  - Offloaded periodic HF checkpoint pushes to a single-worker background `ThreadPoolExecutor` (`train.py`) passing `step` and `cfg_dict` directly into `publish_checkpoint` (`scripts/housekeeping.py`) so `last.pt` is never reloaded via `torch.load` into CPU RAM, and subtracted `amp_skipped_updates_total` when reconstructing LR schedulers on resume.
- **Data prep, evaluation & Colab Pro improvements:**
  - Accelerated `BengaliAISpeechAdapter.iter_records` (`scripts/housekeeping.py`) from `df.iterrows()` to `os.scandir` (~963k clips in seconds, skipping tiny `< 1 KB` stubs) and added `KAGGLE_API_TOKEN` (`KGAT_...`) bearer-token support alongside `KAGGLE_USERNAME`/`KAGGLE_KEY`.
  - Added `_REPO_ROOT` `sys.path` bootstrap guards to `eval/eval_recon.py` and `scripts/reconstruct_audio.py`, propagated `valid_samples` fallbacks in `eval/common.py` (`iter_frame_features`, `iter_embeddings_masked`), and fixed dynamic `50.0 Hz` `ModelSpec` resolution + `> 2 * segment_seconds` RoPE chunking in `eval/repr_bench.py`.
  - Updated `colab_train_v2.ipynb` for branch-aware cloning/pulling (`v2-50hz-vocos-visreg`) and T4 High-RAM 16 GB FP16 (`bs=32, accum=2` with optional `BATCH_SIZE_OVERRIDE` fallback, plus `A100`/`L4` at `bs=64, accum=1, bf16`, `KAGGLE_API_TOKEN` secret support, automatic `SUBSET_CLIPS=250_000` cap when free disk `< 56 GB`, and `python -m eval.eval_recon` in Cell 7), cast `_global_local_jepa_loss` inputs to FP32 (`train.py`) to prevent FP16 MSE overflow on T4, and expanded `tests/test_v2_components.py`.

## 2026-12-01 — v2 50 Hz Hybrid Transformer + Vocos iSTFT architecture, VISReg/SSL fixes, Colab 10k setup, and Tier 1 cleanup

- **Model & architecture fixes (backward-compatible defaults preserved for v1 checkpoints):**
  - Added `exact_padding` to `ConvFrontend` (`models/frontend_conv.py`) so 50 Hz strided convolutions (`strides=[5,4,4,2,2]`, product `320`) produce exact `ceil(L / 320)` frames (`150` frames for 3.0s) with zero grid drift.
  - Added `conv_norm` (`layernorm` / `groupnorm` / legacy `batchnorm`) to Conformer `ConvModule` (`models/conformer.py`) to eliminate masked-train vs. clean-eval BatchNorm running-stat shift.
  - Added optional learnable `mask_token` and `return_all_layers` to `Encoder` (`models/encoder.py`).
  - Added `TransformerVocosDecoder` and `build_decoder()` (`models/decoder_generator.py`): 4 Pre-LN RoPE Transformer blocks at latent rate + linear interpolation to STFT grid + Vocos ConvNeXt blocks + FP32 polar complex `torch.istft`, eliminating unbounded multiplicative FiLM gradient explosions while providing native phase synthesis without a GAN.
  - Enforced FP32 precision inside `VISReg` (`models/visreg.py`) and `SIGReg` (`models/sigreg.py`).
- **Objective, optimization & checkpointing fixes:**
  - Added `visreg.mode="per_timestep"` (`(V*T', B_global, P)` across independent utterances) and scale-free `visreg.utt_weight` (`center + shape` only, set to `0.0` in v2 config to avoid Cauchy–Schwarz temporal smoothing) in `train.py` to prevent the time-axis positional shortcut that collapsed utterance rank in v1.
  - Added multi-resolution complex STFT L1 (`loss.stft.complex_weight`), waveform L1 (`loss.wav_l1_weight`), FP32 waveform view augmentation outside autocast, and live batch `recon/sisdr_db` logging.
  - Added `optim.separate_decoder_optim` so `decoder` uses an independent AdamW optimizer (with zero weight decay on `decoder.head`), schedule, atomic FP16 `GradScaler` backoff, and gradient clip (`decoder_grad_clip`), plus per-branch clip-fraction logging (`optim/repr_clip_fraction`, `optim/decoder_clip_fraction`).
  - Added `run.hf_auto_publish` / `run.hf_repo_id` (single-commit `upload_folder` in `scripts/housekeeping.py`), `.extract.done` completion guard + train-only member extraction in `BengaliAISpeechAdapter`, and `resume="allow"` in `wandb.init`.
- **Eval, data & Colab 10k workflow:**
  - Updated `eval/eval_recon.py` and `scripts/reconstruct_audio.py` to use `build_decoder()`, and propagated unpadded `valid_samples` from `AudioDataset` so `eval_recon.py` never scores trailing silence when `duration` is missing.
  - Fixed `eval/repr_bench.py` to trim trailing zero-padding frames before pooling, dynamically derive `frame_rate_hz`, and skip 3s chunking on LayerNorm/no-SE v2 encoders.
  - Optimized `AudioDataset` (`data_loading.py`) to deduplicate manifest root strings (saving `spawn` worker RAM on Colab), decode via `soundfile` with `torchaudio.load` fallback, and retry corrupt MP3s during training.
  - Added `configs/colab_10k_v2.yaml` (`P=16`, `B >= 2P`, un-gained global views, `save_interval_steps=1000`), `colab_train_v2.ipynb` (explicit `wandb.login`, Kaggle `bengaliai-speech` with `SUBSET_CLIPS` option, HF auto-resume/publish), and unit tests in `tests/test_v2_components.py`.
- **Tier 1 repo cleanup:** Removed duplicate `hf-space-clae-demo/`, loose `common-voice-bn-test.tsv`, superseded root draft reports (`RESEARCH_REPORT.md`, `SUPERVISOR_RESEARCH_REPORT*.md/.pdf`), obsolete early configs (`exp0.yaml`, `exp_3m*.yaml`, `kaggle_3m_gan.yaml`, `local_*.yaml`), and `.DS_Store` files.

## 2026-09-05 — Manuscript editorial consolidation

- Consolidated the four main evaluation tables into two protocol-specific,
  two-panel comparisons, including available ESTOI and Mimi metrics; moved the
  earlier incomplete ablation table to complementary results and merged the
  additional full-data tables. Standardized classification/EER tables to percent.
- Shortened the abstract, revised research-facing prose, and moved machine
  identifiers to replication notes outside the manuscript. Retained training
  budgets and the unresolved experimental limitations.
- Redrew the VISReg mechanism in the architecture figure's visual style and
  restyled the retained appendix training curves without changing plotted data.
- Corrected confidentiality-header placement to use explicit point dimensions,
  independent of the current LaTeX picture unit length.

## 2026-09-05

**Prepared the CLAE manuscript for TACL review**

- Adopted the official anonymous TACL style, corrected five numerical cells and
  the padding/class-weight descriptions, and separated compliant appendices.
- Kept the author's revised prose and removed historical material; moved the
  reduced reconstruction-only comparison and full-data baseline context into
  the main argument. Added ethics, release intent, and explicit evidence limits.
- Recovered demographic labels from saved predictions and added a verified
  majority-label reference with source provenance; revised age claims accordingly.
- Rebuilt and visually checked the PDF. No training or model evaluation was run.

## 2026-08-17

**Added an audited TACL experiment report**

- Added `TACL_EXPERIMENT_REPORT.md`, which consolidates the allowed
  `clae-full-evaluations3` artifacts into paper/thesis-ready tables, findings,
  and explicit evidence gaps; the accidentally uploaded
  `clae-full-evaluations2` is intentionally excluded.
- Recorded incomplete condition coverage, one-seed temporal probes, absent
  paired-bootstrap outputs, and unsupported subjective-quality claims so they
  are not overstated in future writing.

## 2026-08-13

**Unified the six-run 25k training and evaluation workflow**

- Added `large_2kh_packed_25k.yaml`, preserving the original packed model,
  objective, data backend, and 100k scheduler horizon while ending at 25k.
- Extended `run_ablation_suite.sh` to complete the five ablations and the
  packed-base reference serially, then evaluate all six checkpoints once.
- Kept reconstruction evaluation on an explicit normal validation JSONL
  manifest prepared from the downloaded datasets.
- Added six-condition evaluation consolidation and removed the redundant
  seven-run protocol; the duplicate matched-full run is not part of the suite.
- Expanded the post-training evaluator with fixed-source per-item MR-STFT,
  waveform L1, SI-SDR, STOI, ESTOI, and PESQ results plus metric coverage;
  condition-specific SUBESCO attentive-statistics/Transformer emotion probes;
  and MOS-colored t-SNE/UMAP plots.
- Pinned the UTMOSv2 package source, made the Mimi reconstruction baseline
  enforce exactly eight quantizers at the nominal 1.1 kbps point, and added
  reproducible blinded listening-stimulus generation after all reconstructions.
- Tightened reconstruction reporting to one shared CLAE/Mimi STFT contract and
  full metric-by-item coverage, cleared stale Mimi/listening artifacts before
  reruns, added stimulus SHA-256 manifests, made visualization sampling seed
  deterministic, and keyed UTMOS caches/metadata by the exact runtime weight
  hash because the upstream default weight URL is not revision-pinned.
- Added the TACL fixed-checkpoint statistics workflow: probe seeds 0/1/2 on one
  fixed data split, reusable frozen-feature caches, complete per-item/trial
  prediction artifacts, and paired bootstrap intervals by utterance, speaker,
  or predefined trial without bootstrap retraining.
- Separated data-selection, split, and probe seeds across downstream probes and
  made CPU/GPU probe initialization, minibatch order, and dropout follow the
  requested probe seed.
- Made listening-study stimulus generation opt-in, moved checkpoint validation
  before per-condition rerun cleanup, preserved partial Mimi artifacts for
  diagnosis, and limited cleanup to known generated paths.

**Made reconstruction evaluation numerically reliable**

- Run the CLAE reconstruction forward pass in FP32 rather than CUDA AMP. A
  finite no-decoder-corruption checkpoint produced BF16-overflowed decoder
  activations for clean held-out clips, while the same inputs were finite in
  FP32; metrics now score the stable FP32 reconstruction.

**Added a resume-aware full checkpoint evaluation launcher**

- Added `scripts/run_full_evaluation_suite.sh` for the six 25k ablations plus
  `large-2kh-packed-210k-tail-lr-1e4/checkpoints/last.pt`, with the actual
  reconstruction-only `-v2` run directory.
- It evaluates reconstruction, exact-8-quantizer Mimi reconstruction, ASR
  CER/WER, generic and temporal emotion, Common Voice age/gender, speaker ID,
  and verification. Successful task markers preserve completed outputs while
  missing or failed tasks retry on the next invocation.
- Added Common Voice `gender` support to the demographic probe. Age and gender
  labels use the same speaker-disjoint protocol; labels are taken directly from
  `validated.tsv` rather than inferred from file names.

**Made the default full-evaluation run practical on the remote host**

- The launcher now defaults to one fixed probe seed and skips temporal-emotion
  variants unless explicitly requested, while retaining the original full-data
  evaluation budgets. `FULL_EVAL_TASKS` selects task families for a larger or
  bespoke rerun; completed `.ok`-marked work is still reused.

## 2026-08-09

**Reduced matched ablation budget to 25k**

- Set all six packed TACL ablation configurations to 25,000 optimizer steps,
  retaining their historical `_50k` filenames/run IDs, 1,000-step checkpoint
  cadence, and shared 100,000-step learning-rate schedule horizon.
- Updated the sequential launcher and ablation documentation to use the
  `step_025000.pt` completion checkpoint.

## 2026-08-09

**Restored matched 50k ablation budget**

- Set all six packed TACL ablation configurations to 50,000 optimizer steps,
  retaining their 1,000-step checkpoint cadence and the shared 100,000-step
  learning-rate schedule horizon.
- Updated the sequential launcher to require `step_050000.pt` before marking
  one of its five non-reference conditions complete, and refreshed the ablation
  run/evaluation/logging documentation to match the 50k endpoint.

## 2026-08-04

**Reduced matched ablation budget**

- Reduced the six ablation conditions to 30,000 optimizer steps with checkpoints
  every 1,000 steps. Historical `_50k` config filenames and run IDs remain
  unchanged so existing completed runs can still be detected and skipped.
- Adjusted the ablation evaluation/documentation guidance for the 30k endpoint.

**Relaxed diagnostic plot step requirements**

- The ablation plotter now uses common available logged steps without requiring
  specific diagnostic milestones. Downstream evaluations can be run separately
  against each condition's step-30k checkpoint.

## 2026-08-04

**Implemented ablation observability and matched diagnostic plots**

- Added globally gathered, detached FP32 latent/projector distribution metrics,
  raw and weighted objective/VISReg decomposition, optimizer/AMP stability,
  layer-qualified mHC internals, throughput, exposure, CUDA memory, and hardware
  metadata while retaining the established loss/rank/decoder metric names.
- Added strict matched-run plotting for encoder-latent and VISReg-projector
  spaces with common steps/axes, required 10k/25k/50k milestones, optional
  separate 25 Hz panels, and machine-readable plot provenance.
- Added CPU unit coverage for covariance/collapse semantics, mHC schema, and the
  exposed VISReg-term sum. Per repository policy, tests and Python smoke runs
  were not executed as part of this change.

**Added resumable sequential ablation launcher**

- Added `scripts/run_ablation_suite.sh` to run the six matched packed-data
  ablations serially with stable run directories. Re-invocation skips intact
  step-50k conditions and resumes the current condition from the newest intact
  periodic or final checkpoint; failures and clean early exits stop the suite.
- Added `docs/ABLATION_RUNS.md` with single-/multi-GPU usage, output relocation,
  safe forwarded config overrides, resume invariants, failure behavior, and the
  matched-diagnostic plotting command. Suite-owned identity and schedule
  overrides are rejected because they would invalidate resume detection.

## 2026-08-03

**Added matched 50k TACL ablation configurations and experiment handoffs**

- Added six `large_2kh.yaml`-derived configs covering the full objective,
  reconstruction-only, representation-only, mHC-off, 25 Hz, and decoder-input-
  corruption-off conditions. Every run stops at 50k and saves every 2.5k steps
  while retaining the original 100k LR horizon for comparison with the
  historical step-50k checkpoint.
- Switched those six configs to inherit through `large_2kh_packed.yaml`, making
  the packed TAR dataset backend common to the complete ablation matrix while
  preserving the underlying model, objective defaults, optimizer, and schedule.
- Added `docs/ABLATION_LOGGING_REQUIREMENTS.md`, separating diagnostics already
  present in training from required VISReg, latent-distribution, optimizer,
  mHC, throughput, and resource-accounting additions. The handoff also requires
  reproducible cross-run representation plots with common steps/axes and
  separate projector-space and encoder-latent panels.
- Added `docs/EXTRA_EVALUATIONS.md` with the matched checkpoint matrix, external
  Bengali evaluation, ASR/frame-rate controls, reconstruction metrics,
  uncertainty protocols, reporting requirements, and compute terminology.

## 2026-08-02

**Updated supervisor research report for the 170k checkpoint**

- Added `SUPERVISOR_RESEARCH_REPORT_UPDATED.md`, preserving the earlier report
  while incorporating the full emotion, speaker-ID, speaker-verification, age,
  and attention-ASR results supplied for the 170,000-step checkpoint.
- Reconciled the 40,250-step exposure snapshot, 50,000-step packed-data resume,
  and 170,000-step evaluated model; added derived exposure accounting and an
  explicit reproducibility caveat for the undocumented continuation overrides.
- Added a publication-style CLAE training-architecture figure showing view
  augmentation, frontend masking, the JEPA/VISReg projector branch, decoder
  corruption, and clean-target mel reconstruction.

## 2026-07-27

**Disk-backed, validated attention-ASR evaluation for every model**

- **`eval/eval_asr_attn.py`**: removed the remaining CLAE-only path that
  concatenated all padded train/dev features in RAM and sampled tensors
  manually. CLAE now extracts in batches into the same resumable,
  variable-length per-utterance cache used by external adapters; all training
  and greedy decoding goes through cache-backed `DataLoader`s and only pads the
  current batch.
- **Cache integrity**: attention-ASR cache format v2 fingerprints the manifest,
  checkpoint, fully resolved inherited config/overrides, pinned adapter
  revision/layer, feature source,
  chunk/mel settings, and deterministic random-control seed. Every indexed
  feature/source path is checked before reuse, and changed source size/mtime,
  missing files, non-contiguous indexes, or incompatible settings fail before
  probe training.
- **Transcript alignment and reproducibility**: CTC and attention manifest
  filtering now verifies actual audio durations, writes stable filtered
  manifests with explicit durations, drops missing transcripts and overlong
  audio, and rejects `max_utt_seconds > segment_seconds`. This prevents cropped
  audio from being trained against full transcripts. The attention head and
  replacement sampler use a recorded `--seed`; CLI dimensions and budgets are
  validated before extraction.
- **Probe auditability**: emotion and age JSON now retain each speaker-disjoint
  fold's metrics, sample counts, and train/test speaker counts in addition to
  mean/std summaries. Closed-set speaker ID explicitly records its same-speaker
  held-out-utterance protocol, seed, and split size; speaker verification records
  its all-pairs cosine protocol and operating prior. Invalid/empty splits and
  one-class verification trials fail with clear errors.
- **Regression coverage**: added a hardware-free attention-ASR cache test that
  asserts valid-frame-only storage, cache reuse without re-extraction,
  source-audio invalidation, current-batch-only collation/padding, and
  cache-independent probe initialization. Added runner/status/stale-artifact
  and representation-cache relabeling coverage.

**Simpler and cheaper offline evaluation**

- **`eval/run_all.py` + `eval/run_probes.py`**: evaluation artifacts now share
  one predictable `step_<N>/` directory and one summary with explicit
  completion, skip, failure, and timing statuses. The runner honors
  `eval.enabled`, safely skips enabled probes with missing manifests, uses the
  active Python interpreter by default, streams child output, exposes
  reconstruction budgets, and makes latent visualization opt-in instead of
  paying for an extra checkpoint load and 200-clip pass on every run. Reruns
  clear stale task artifacts, apply explicit reconstruction/probe timeouts,
  require an explicit step for legacy step-less checkpoints, and exit nonzero
  after writing the summary when a requested task fails or times out.
- **`eval/eval_recon.py` + `eval/eval_cls_probe.py`**: reconstruction model
  inference now uses CUDA AMP while spectral metrics stay FP32, metrics are
  weighted by sample count rather than batch count, and output records the
  evaluated sample/batch counts; empty manifests fail instead of reporting
  zero loss. Classification probes keep frozen embeddings
  on CPU, transfer only the current training/evaluation batch, and reuse the
  checkpoint step already read with the encoder instead of loading the
  checkpoint twice. Their head initialization and sampling are seeded and all
  probe hyperparameters are recorded.
- **`eval/repr_bench.py` + representation probes**: the random CLAE baseline is
  fixed to a deterministic seed whose identity is included in its cache, and
  implicit local CLAE checkpoints are fingerprinted instead of sharing an empty
  cache identity. Embedding and UTMOS caches also fingerprint decoded audio
  content, so edited clips cannot silently reuse stale results; cache hits use
  current speaker labels. External model revisions are pinned to immutable Hub
  commits. Speaker verification now extracts each model once for both mean and
  mean+std pooling,
  roughly halving uncached model inference. Default comparisons use the smaller
  CLAE/random/WavLM/Mimi core set; heavyweight adapters remain explicitly
  selectable with `--models`.
- **ASR probes**: CTC and attention vocabularies are rebuilt from each run's
  exact filtered training transcripts. The operation is negligible and removes
  stale path-keyed charset caches whose contents could disagree with changed
  manifests or evaluation caps.
- **`schema.py`**: emotion and gender now share one classification-probe schema
  and expose their hidden width instead of relying on runner-only constants.

**Streaming external attention-ASR evaluation**

- **`eval/eval_asr_attn.py`**: external adapters now stream JSONL records into
  resumable, disk-backed per-utterance feature caches instead of loading the
  entire manifest or retaining all WavLM frames in RAM. Training keeps its
  fixed-step random-with-replacement behavior through a cache-backed
  `DataLoader`; greedy train/dev decoding likewise pads and transfers only the
  current batch. `--num_workers` defaults to `0`, and `--feature_cache_dir`
  optionally selects the persistent cache location.

**Bounded external ASR feature extraction**

- **`eval/eval_asr_attn.py`**: external adapters such as WavLM now limit audio
  decoding to `--segment_seconds` before resampling and feature extraction.
  This makes the probe's duration bound effective when evaluation manifests
  lack duration metadata, avoids unbounded WavLM inputs, and logs periodic and
  final extraction progress with the number of clipped utterances.
- **Compatibility**: when an installed `torchaudio` exposes `load` but not
  `info`, the evaluator now loads then crops the waveform before resampling and
  WavLM inference instead of failing during feature extraction.
- **WavLM lifecycle**: train and dev feature extraction now share one frozen
  adapter instance, which is released before probe training; the evaluator no
  longer reloads WavLM between splits.

## 2026-07-23

**Packed epoch resume state and decoder-collapse diagnostics**

- **Checkpoint/resume**: packed checkpoints now store the active `data_epoch`.
  Resume restarts at the beginning of that same deterministic epoch, preserving
  its shard assignment, selection, shuffle, and crop sequence without claiming
  exact in-epoch sample-position recovery. Older checkpoints remain compatible
  and use the previous global-step-seeded epoch fallback with a warning.
- **Training observability**: every normal log interval now includes the LR,
  input and decoder-output RMS/peak diagnostics, decoder tanh-saturation
  fractions, the unscaled pre-clip decoder gradient norm, and the actual
  log-boundary decoder parameter-update norm. Mean and worst-batch interval
  values are separated where a transient spike matters.
- **Packed assignment provenance**: packed log rows include `data_epoch` plus
  every global rank/worker's assigned shard IDs/count, total assigned samples,
  and selected-sample quota. Assignment reporting is parent-side and read-only,
  so it cannot perturb worker iteration.

## 2026-07-20

**Packed source-parity audit**

- **`scripts/prepare_audio_shards.py audit`**: added a read-only,
  deterministic reservoir-sampling audit for packed outputs whose original
  sources remain mounted. It decodes each selected FLAC exactly as the TAR
  loader does, restores the validated storage gain, re-applies the producer's
  source load → mono → resample path, and reports the exact sample ID, shard,
  and source path for waveforms over the configurable error threshold. The
  command now requires a new audit-log file and can stream the entire corpus
  with `--all`, persisting periodic progress and every mismatch.

**Reversible PCM16 shard storage scaling and packing progress**

- **`scripts/prepare_audio_shards.py`**: finite canonical waveforms that exceed
  PCM16 full scale now receive a reversible per-sample storage scale with
  explicit headroom, rather than aborting or clipping. Packed metadata and the
  index record `amplitude_restore_gain` plus canonical/storage peaks; measured
  quantization error is calculated after decoding and restoring that gain. The
  descriptor records per-shard and total scaling counts/maxima. The packed
  loader restores the gain before its existing preprocessing, which keeps this
  out of the training distribution.
- **Resume/verification**: `--resume` explicitly upgrades the original v1
  interrupted failure-on-peak state after removing only its active partial
  shard; finalized v1 shards/index parts remain valid with an implicit gain of
  one. Completed legacy descriptors continue to verify. Corrupt, non-finite,
  missing, decode, encode, and I/O failures remain fail-fast and are never
  silently skipped.
- **Observability**: packing now logs startup provenance, periodic throughput,
  ETA, audio hours, shard size, and scaling totals, plus a bounded number of
  scaled examples and detailed shard/completion summaries. Added
  `--progress-interval-seconds` (30 seconds by default).

**Optional packed TAR streaming training backend**

- **`data_loading.py` / `train.py`**: added `data.backend=tar` while retaining
  `files` as the default. The new loader validates producer format v1
  descriptors without opening `index.jsonl`, assigns whole shards uniquely over
  DDP rank/worker consumers each epoch, streams TARs sequentially, applies a
  byte-budgeted compressed shuffle, and emits equal complete-batch quotas so
  DDP ranks exhaust together. It verifies canonical 16 kHz mono PCM16 FLAC,
  then retains established crop/pad behavior and original manifest metadata.
  It restores optional validated per-sample storage scaling before crop/pad;
  legacy shards omit this metadata and imply gain 1, while `data.backend=files`
  remains unaffected.
- **Resume**: no packed-loader-specific checkpoint state is required. Model,
  optimizer, AMP scaler, global step, and optional discriminator state retain
  the established checkpoint format. The step-based scheduler is reconstructed
  from global step and the current config; packed resumes use that step as a
  fresh deterministic shuffle-epoch seed. No EMA state exists in this project.
- **Configuration**: added `configs/large_2kh_packed.yaml`, a data-only
  `large_2kh` variant using four persistent workers and a 512 MiB compressed
  shuffle buffer per worker.
- **Post-review simplification**: shuffle-buffer accounting now uses the exact
  buffered TAR payload bytes, each selected FLAC is opened once, and amplitude
  metadata is validated once before buffering. Removed redundant assignment
  assertions, scheduler/data-epoch checkpoint plumbing, and the helper-only
  packed-data test files; runtime validation that protects shard identity and
  waveform amplitude remains.

**Resumable canonical audio TAR-shard producer**

- **`scripts/prepare_audio_shards.py`**: added an opt-in, manifest-authoritative
  producer for a future packed streaming backend. It keeps the current
  torchaudio load → mono mean → default resample order, stores full utterances
  directly as 16 kHz mono PCM16 FLAC members in uncompressed TAR files, writes
  versioned descriptor/index metadata, records measured PCM16 quantization
  error, and rejects non-finite or would-clip audio instead of altering it.
  Packing is deterministically shuffled, bounded-worker, crash-resumable, and
  performs a final archive/member/FLAC structural verification.
- **Documentation**: documented the remote producer and verifier commands.
  Current file-backed training remains unchanged; shard consumption is a
  separate follow-up integration.

## 2026-07-18

**Supervisor-facing large_2kh research report**

- **`SUPERVISOR_RESEARCH_REPORT.md`**: added a concise, code/config-grounded
  report covering the configured 23.8M CLAE architecture, active mel + JEPA +
  VISReg objective, current data/training scale, pending representation
  evaluation plan, an ASCII architecture diagram, and a figure-generation prompt.

## 2026-07-18

**Preliminary supervisor report result**

- **`SUPERVISOR_RESEARCH_REPORT.md`**: recorded the 500-clip preliminary
  SUBESCO frozen-representation emotion probe and clarified the distinction
  between the 15.29M feature encoder and the 23.80M full autoencoder.

## 2026-07-18

**Authenticated representation-model downloads**

- **`eval/repr_bench.py`**: representation adapters now load the repo-local
  `.env` and pass `HF_TOKEN` (or legacy lowercase `hf_token`) to Hugging Face
  model and processor downloads, without recording credentials in outputs.
- **emotion2vec adapter**: replaced the invalid Transformers `AutoProcessor`
  path with the model's official FunASR frame-feature extraction path.
- **USAD2-Small**: removed from the benchmark after its custom model code
  proved incompatible with the pinned Transformers runtime.
- **Higgs Audio V2 adapter**: corrected the internal residual-quantizer code
  layout before continuous latent decoding, so pooling uses a fixed feature
  dimension rather than utterance length.
- **XCodec2 adapter**: explicitly request the documented continuous latents
  from `encode()` rather than relying on its default discrete-code path.

## 2026-07-18

**Reproducible SUBESCO acquisition**

- **`scripts/download_subesco.py`**: added an idempotent downloader for the
  processed Hugging Face SUBESCO release. It materializes its Parquet audio
  rows as WAV clips under `datasets/SUBESCO/audio/` and writes the supplied
  transcription, speaker, gender, sentence, repetition, and emotion labels to
  `datasets/SUBESCO/metadata.tsv`.

## 2026-07-18

**Script workflow cleanup**

- Removed obsolete Kaggle wrapper/notebook-export evaluation scripts and the
  unused staging-upload helper. The supported checkpoint workflow is now the
  `housekeeping.py publish-checkpoint` / `fetch-checkpoint` CLI.
- Moved the Mimi reconstruction baseline from `scripts/` to `eval/` and
  ignored local checkpoint, listening-output, and separate model-checkout
  artifacts.

## 2026-07-18

**Compact frozen-representation benchmark for `large_2kh`**

- **`eval/repr_bench.py`**: introduced model metadata/adapters for the compact
  benchmark (CLAE controls, WavLM, Whisper-tiny, ECAPA, emotion2vec,
  USAD2-Small, Mimi, Higgs Audio V2, and XCodec2) and versioned embedding
  cache keys by model revision, feature layer, checkpoint identity, pooling,
  preprocessing, and utterance IDs.
- **`eval/eval_age.py`**, **`eval/eval_repr_viz.py`**, and
  **`eval/render_compact_scorecard.py`**: added a speaker-disjoint Common
  Voice Bengali age probe, PCA+UMAP plots coloured by speaker/emotion, and the
  compact Markdown results table.
- **`eval/eval_asr_attn.py`**: the fixed 2-layer Transformer decoder now
  accepts frozen `repr_bench` adapters, avoiding CTC's token-rate constraint
  for the 12.5 Hz CLAE representation.
- **Dependencies**: added SpeechBrain for ECAPA-TDNN.

## 2026-07-17

**Uniform decoder-latent corruption across reconstruction-view ablations**

- **`schema.py`**: `loss.recon_views` now accepts `global`, `local`, and `all`.
- **`train.py`**: selects the requested global, local, or all latent views for
  reconstruction, then applies `aug.decoder_input_mask` and
  `aug.decoder_input_noise` to every selected decoder input. The augmentations
  no longer depend on the selected view type.

## 2026-07-16 (b)

**Parallel, self-cleaning data preparation and automatic local env loading**

- **`scripts/housekeeping.py`**: added bounded parallel downloads (including
  OpenSLR shards), parallel adapter record collection, and atomic parallel
  train/val manifest publication via `--workers` / `HOUSEKEEPING_WORKERS`.
  Successful archive extraction now removes ZIP/TAR inputs. HF parquet sources
  publish an atomic extracted-record cache before deleting shards, preserving
  safe retries and fast subsequent manifest builds.
- **`train.py`, housekeeping, dependencies**: direct commands automatically
  load the gitignored repo `.env` without overriding already-exported platform
  values. Added `python-dotenv` as a direct dependency and documented HF, W&B,
  MDC, Kaggle, and worker settings in `.env.example`.
- **`Makefile`, `setup.sh`, docs**: exposed the worker count and made the setup
  path use the current combined data preparation flow before training.

## 2026-07-16 (a)

**Wire `aug.frame_mask` into the training path (P1)**

- **`schema.py`**: `FrameMaskCfg` (`mask_ratio`, default `enabled=False`) already
  existed but was never read by `train.py`.
- **`data_loading.py`**: `make_frame_masks` produces a `(B, T')` binary mask that
  zero-masks ENTIRE latent frames (Bernoulli per frame) on the post-frontend grid.
- **`train.py`**: now imports `make_frame_masks`, reads `cfg.aug.frame_mask`, and
  applies it to the LOCAL slices of `h0_cat` (the last `num_locals*B` rows) before
  the encoder — globals stay clean as the anchor. Enabling `frame_mask` now drops
  whole feature vectors from local-view context as documented.

## 2026-07-15 (f)

**Use CPU-only TorchCodec for dataset audio decoding**

- **`pyproject.toml`**: Torch and TorchAudio remain on the CUDA 12.8 index for
  training, while TorchCodec is sourced from PyTorch's CPU index. This avoids
  the CUDA TorchCodec wheel's NPP/NVRTC runtime requirement for an operation
  that only decodes audio on the CPU. Removed the unused `nvidia-npp-cu12`
  dependency; `nvidia-nvjpeg-cu12` remains for its separate GPU JPEG use.
- **`data_loading.py`**: removed the `ctypes.RTLD_GLOBAL` NPP pre-loader. Audio
  loading now relies on normal package resolution rather than application-level
  dynamic-linker manipulation.

## 2026-07-15 (e)

**IndicVoices: skip parquet re-parse on repeated `iter_records` calls**

- **`scripts/housekeeping.py`**: `IndicVoicesAdapter.iter_records` now writes a
  `.metadata.jsonl` sidecar alongside the extracted audio directory on first run.
  On subsequent calls it walks the extracted `.wav`/`.flac` files directly and
  reads text/speaker metadata from the sidecar, avoiding a full re-read of all
  parquet files (which previously happened on every `make-manifests` call).

## 2026-07-15 (d)

**FastConformer as a configurable drop-in alternative to the Conformer encoder**

- **`models/fastconformer.py`** (new): `FastConformerLayer` (= macaron Conformer
  block + Squeeze-and-Excitation gate after the conv module) and `SqueezeExcitation`.
  Reuses `ConformerLayer`'s `MultiHeadSelfAttentionRotary` / `FeedForward` /
  `ConvModule` (RoPE + SDPA attention unchanged). Same `(B,T,D)` in/out and
  constructor shape as `ConformerLayer` (plus `use_se`), so it is a drop-in.
- **`schema.py`**: `EncoderCfg` gains `encoder_type` (`"conformer"` default |
  `"fastconformer"`), `use_se` (default `true`, FastConformer-only), and
  `xscaling` (scale input embeddings by `sqrt(d_model)`, NeMo FastConformer).
- **`models/encoder.py`**: `_build_encoder_layer(cfg)` selects the block by
  `encoder_type`; the stack + MHC wrappers are type-agnostic. `xscaling` is
  applied once after `in_proj`. All `Encoder(...)` call sites are unaffected.
- **`configs/large_2kh.yaml`**: commented example showing the swap
  (`encoder_type: fastconformer` + `cnn_module_kernel: 9`, optionally
  `xscaling: true`). SE adds a few params; `use_se: false` keeps param count
  closest to the standard Conformer.

## 2026-07-15 (c)

**VISReg as a selectable alternative to SIGReg for the Gaussianisation loss**

- **`models/visreg.py`** (new): `VISReg` (Vector-ISotropic Gaussianisation,
  https://haiyuwu.github.io/visreg/). Paper-faithful implementation: per-batch
  center / scale / shape losses driving the projector output toward N(0, I). No
  learnable params; the random projection `W` is resampled each forward pass.
  Input is `(N, B, D)`.
- **`schema.py`**: `LossCfg` gains `reg_type` (`"sigreg"` default | `"visreg"`)
  and a `VISRegCfg` (`weight`, `num_projections`). Selecting a `reg_type` keeps
  the other block's config inert.
- **`train.py`**: the Gaussianisation loss is now built/swapped by `reg_type`.
  Both SIGReg and VISReg are gathered across ranks (the same `_gather_with_grad`
  + `×world_size` trick restores the single-GPU full-batch gradient). VISReg's
  global frame pool is fed as `(1, N_total, D)`. The active term is logged under
  `l_sig` (sigreg) or `l_vis` (visreg) so W&B / jsonl reflect whichever is used.
- **`configs/*.yaml`**: each loss section now declares `reg_type: sigreg` and a
  `visreg:` block (kaggle inherits from exp_3m_gan via `_base_`). Flip
  `loss.reg_type=visreg` (or set `loss.visreg.weight`) to switch.

## 2026-07-15 (b)

**GAN stability: precision boundary + topology-independent adversarial loss (keep LSGAN, no defensive asserts)**

- **`losses.py`**: adversarial `discriminator_loss` / `generator_adv_loss` are now
  **mean-normalized across discriminator branches** (per-period sub-discriminator)
  instead of summed, so the objective/gradient magnitude no longer depends on how
  many MPD periods exist (duplicating a scale can't silently 5x the loss). Added a
  `loss_type` arg (`"lsgan"` | `"hinge"`); LSGAN remains the default. Hinge is
  available but not used by default (per preference). `feature_matching_loss` was
  already normalized by total feature-map count.
- **`losses.py`**: STFT / complex path (`_stft_mag`, `MelLoss._mel_mag`,
  `ReconSpectrogram._spec_mag`) now casts input + window to **FP32** before
  `torch.stft`, regardless of the surrounding AMP autocast dtype. This is the
  precision boundary: the most dynamically ranged op stays FP32 (BF16/FP16 never
  reach `torch.stft`), while model params / optimizer states stay FP32 and only
  conv activations are autocast.
- **`schema.py`**: `RunCfg` gains `amp_dtype` (`"fp16"` default, `"bf16"`
  supported). Recommended `"bf16"` on Ampere+ (4090/A100): FP32-like exponent range
  means LSGAN's squared logits can't overflow to `inf`/NaN under AMP the way they
  can in FP16 — a root cause of the earlier GAN-NaN-then-everything-NaN failure.
- **`train.py`**: autocast now uses `dtype=amp_dtype`. GAN loss calls pass
  `acfg.loss_type`. No finiteness assertions added (per request) — the NaN is
  prevented at the source (precision + normalization) rather than detected.
- **`configs/exp_3m_gan.yaml`**: now runs AMP with `run.amp_dtype=bf16` (was
  `amp:false` fp32 for the GTX 1660). BF16's FP32-like exponent range stops the
  LSGAN squared-logit overflow that caused the earlier FP16-AMP GAN NaN. 1660
  users override `run.amp=false` for fp32.

## 2026-07-15

**GAN discriminator operates in the recon domain (mel/STFT), not waveform**

- **`models/discriminator.py`**: `MultiPeriodDiscriminator` / `DiscriminatorP`
  now take `in_channels` (default 1, backward-compatible) so the discriminator
  consumes the **mel or STFT magnitude spectrogram** — the same representation as
  the active reconstruction loss — instead of the raw waveform. Docstrings
  updated accordingly.
- **`losses.py`**: added `ReconSpectrogram` — waveform `(B,1,T)` → magnitude
  spectrogram `(B, F, T_frames)` in the active recon domain (mel via MelLoss's
  STFT→mel recipe, STFT via the first `fft_sizes` entry). Exposes `n_bins` to
  size the discriminator's `in_channels`.
- **`train.py`**: builds `disc_spec = ReconSpectrogram(...)` and passes
  `in_channels=disc_spec.n_bins` to the MPD. Both discriminator calls feed
  `disc_spec(wav_a)` / `disc_spec(x_hat)` (and the detached fake), so the
  adversarial signal pushes the decoder toward realistic mel/STFT features.
  Startup log now reports the discriminator's input domain + bin count.
- **`train.py`**: the discriminator/generator spectrograms are now computed ONCE
  per microbatch (`spec_real`/`spec_fake`) and reused for both the discriminator
  update and the generator/feature-matching block, instead of calling `disc_spec`
  twice per step. No wasted STFT/mel compute when the GAN is inactive
  (`step < adv_start`).

**Mel reconstruction loss + STFT-vs-mel ablation switch**

- **`schema.py`**: added `MelCfg` (mel-spectrogram loss params: n_mels, n_fft,
  hop/win, sample_rate, fmin/fmax, window, logmag_eps, sc/mag/logmag weights).
  `LossCfg` gains `recon_type` (`stft`|`mel`), `recon_weight` (renamed from
  `stft_weight`, now weights whichever recon loss is active), and
  `recon_log_start_step` (STFT log-mag metric only logged after this many steps,
  in both recon modes). `STFTCfg.sc_weight` default lowered to 0.1 so mag/logmag
  dominate for speech.
- **`losses.py`**: added `MelLoss` (mel-scaled magnitude / log-magnitude
  comparison, stats prefixed `mel_*`) — interchangeable with `MultiResSTFTLoss`
  in the training loop for the ablation. Mel loss is weighted toward mag/logmag
  by construction (SC off by default).
- **`train.py`**: `recon_fn` is selected by `recon_type`; STFT loss is always
  built separately so `stft_log` (and the full stft_* breakdown) is logged in
  BOTH recon modes but only after `recon_log_start_step`. Active recon scalar
  logged as `l_stft`/`l_mel`; mel mode additionally logs `mel_*` every step.
- **Configs**: all `loss` blocks renamed `stft_weight`→`recon_weight`, added
  `recon_type`/`recon_log_start_step` and a `mel` block, and set `sc_weight: 0.1`.
  `kaggle_3m_gan.yaml` inherits the updated loss via `_base_`.

## 2026-07-12

**Makefile/README simplification, checkpoint publish/fetch subcommands**

- **Makefile**: removed `fetch-data`, `build-data`, `pack-and-push`, `publish`,
  `evaluate`, `all` targets. Kept: `prepare`, `download-data`, `make-manifests`,
  `train`, `clean-runs`. `train` no longer depends on `fetch-data`;
  `MANIFEST_DIR` variable controls manifest path (default `staging/manifests/`).
- **`scripts/housekeeping.py`**: added `--data-root`/`--datasets` support to
  `make-manifests` subcommand (auto-discovers adapter raw dirs under DATA_ROOT).
  Restored `publish-checkpoint` and `fetch-checkpoint` subcommands so the
  Kaggle multi-session workflow can push/pull checkpoints to/from HF Hub.
- **README.md**: cut cloud-GPU setup, dataset preparation, packed-format, and
  cloud-flow sections. Kept folder guide (updated paths), quick start,
  running-things (eval commands), and architecture overview. Added the
  two-step manifest → train workflow, checkpoint resume, and publish/fetch
- documentation.

## 2026-06-22

**Adversarial + feature-matching losses (optional GAN path)**

- **New `loss.adv` config block** (`schema.py`, `AdvCfg`, default `enabled:
  false` so all existing configs/runs are byte-for-byte unchanged): adversarial
  + feature-matching weights, start steps (`adv_start_step`, `fm_start_step`),
  discriminator lr/betas, MPD `periods`, and slim `disc_channels`.
- **`models/discriminator.py`**: HiFi-GAN Multi-Period Discriminator. The
  textbook channel widths (32/128/512/1024) give a ~41M-param disc that OOMs the
  6 GB card next to the ~3M generator, so `disc_channels` defaults to a slim
  `[16,64,128,256]` (~2.7M).
- **`losses.py`**: `discriminator_loss` / `generator_adv_loss` /
  `feature_matching_loss` (LSGAN + L1 feature matching).
- **`train.py`**: two-optimizer GAN loop, gated on `loss.adv.enabled`. The whole
  GAN path (D build/update + generator adv/FM) is skipped until `step >=
  adv_start_step`, so the pre-GAN phase stays fast / low-VRAM. When active, per
  microbatch: D update on real vs detached fake, then generator adv/FM with D
  params frozen (grad flows through D to the decoder, but D grads aren't
  corrupted by the generator backward under grad accumulation). Second
  AdamW + GradScaler; discriminator/optimizer state added to checkpoints
  (backward-compatible — old checkpoints lack the keys). Logs `l_adv` / `l_fm`
  / `l_disc`. Also dropped the per-dataset `loss_stft/<ds>` / `loss_wav/<ds>`
  logging breakdown.
- **`configs/exp_3m_gan.yaml`**: small + fast GAN variant. Slight recon
  (STFT 1.0→0.1, wav_l1→0), JEPA weight 3→6, SIGReg unchanged (0.05),
  adversarial + feature matching BOTH from step 20000. Smaller model — encoder
  ~1.45M (n_layers 7→5, ff 384→320), decoder ~0.79M (channels 160→256, film
  64→128), ~0.5M MPD (`disc_channels [24,48,64,96]`); ~2.78M generator total.
  Fast 30k-step run. fp32 (`run.amp=false`), `batch_size: 10` / `grad_accum: 20`
  → peak ~4.5 GB (incl. desktop). Earlier batch sweep: 8→3.7 GB, 12→5.2 GB
  (tight), 16→OOM.

## 2026-06-17

**Simplification turn 5: two housekeeping bug/cruft fixes**

- **openslr53 re-download bug**: `download()` re-fetched and re-extracted all 16
  multi-GB part zips on every run (zips deleted after extract, so their absence
  was read as "not done"). Now writes a per-part `.part_<p>.done` marker after a
  successful extract and skips marked parts. Also dropped the silent
  try/except around download/extract — failures now raise (and leave no marker,
  so the next run retries just that part).
- **pack/audit double pass collapsed**: the separate parallel `audit_records`
  pre-pass (header-probe every file) followed by a serial transcode (full-read
  every file) is now one pass. `_transcode_one` reads each file once, filters on
  duration inline, and returns a `(record, status)` so dropped rows are tallied
  (`transcode_status_counts` in `build_meta.yaml`) instead of silently returned
  as `None`. `audit_records` is retained for the standalone `audit` subcommand.

**Simplification turn 4: generalize `CLAE`/`clae`, prune scripts + scaffolding**

- Renamed env vars: `CLAE_DATA_ROOT`→`DATA_ROOT`, `CLAE_HF_REPO`→`HF_DATASET_REPO`,
  `CLAE_CKPT_REPO`→`HF_MODEL_REPO` (Makefile, setup.sh, housekeeping.py, docs,
  .env.example). Generalized remaining `CLAE`/`clae` branding (Makefile/setup
  headers, `run-` run-name prefix, `pack_` tmp prefix, dataset-card title). Kept
  the actual Hub slugs `aryanrahman/clae-bengali{,-encoder}`.
- Deleted folders: `.static-analysis/`, `.plans/`, `docs/`, `tests/`.
- Deleted scripts: `check_rank.py` (not imported anywhere), `get_param_count.py`
  (folded into `train.py`, which now prints a per-block trainable-parameter
  breakdown at startup), `smoke_encoder_mhc.py`, `test_mhc.py`,
  `verify_experiment.py`. Kept `reconstruct_audio.py`, `visualize_latents.py`,
  `fill_durations.py`.
- README: dropped the Unit-tests / Smoke-tests / Static-analysis sections (all
  referenced deleted paths); folder guide + CODEBASE.md updated.

**Simplification turn 3: `data/` package → `data_loading.py`; data root → `datasets/`**

- Consolidated `data/dataset.py` + `data/augment.py` into a single root module
  `data_loading.py` (no package). Updated the 6 import sites (`train.py`,
  `eval/common.py`, `eval/eval_asr.py`, `eval/eval_recon.py`,
  `scripts/check_rank.py`, `scripts/visualize_latents.py`) to
  `from data_loading import ...`. pyproject: dropped `data*` from packages.find,
  added `py-modules = ["data_loading"]`.
- Default `CLAE_DATA_ROOT` is now `<repo>/datasets` (gitignored, created by
  `scripts/housekeeping.py` on demand) instead of `$HOME/data/clae`. Updated
  Makefile (`$(CURDIR)/datasets`), setup.sh (`$PWD/datasets`),
  `housekeeping._data_root` (`_REPO_ROOT/datasets`), `.env.example`, `.gitignore`,
  README, CODEBASE.md.
- Removed the stale `data/bengaliai_speech` symlink (left over from the
  swapped-out Kaggle dataset). The `data/bengaliai-speech/` dir + the root
  `bengaliai-speech.zip` are left in place for the user to delete.

**Simplification turn 2: `clae_data/` package collapsed into one script**

- Replaced the whole `clae_data/` package with a single self-contained file,
  `scripts/housekeeping.py`. The adapter pattern is preserved (one
  `DatasetAdapter` subclass per source + a `REGISTRY` dict, all in-file);
  schema, audit, pack, push, fetch, and publish-checkpoint are sections of the
  same file. Heavy deps stay lazily imported inside the functions that use them.
- Invocation changed: `python -m clae_data <cmd>` → `python scripts/housekeeping.py <cmd>`.
  Makefile targets (download-data, build-data, fetch-data, pack-and-push,
  publish) rewired. A `sys.path` bootstrap at the top lets it run by path from
  any cwd while still resolving `from utils.checkpoint import ...`.
- `publish-checkpoint` stays as a subcommand (model upload is housekeeping too).
- Docs updated: README "Adding a new dataset source" + folder guide, CODEBASE.md
  "Data prep + HF I/O" section + Scripts list, `configs/exp0.yaml` comment,
  `data/dataset.py` + `scripts/fill_durations.py` docstrings.

**Simplification turn 1: credentials are pure env vars**

- Deleted the credentials indirection: removed `clae_data/_creds.py`
  generation from `setup.sh`, the `_CREDS` dict + `_load_creds()` +
  `_ensure_kaggle_env()` shim in `cli.py`, and `clae_data/_creds.example.py`.
  All secrets are now read straight from the environment at point of use
  (`os.environ["HF_TOKEN"]`, `MDC_API_KEY`, `KAGGLE_*`) — a missing key is a
  hard `KeyError`, not a silent fallback to blanks. `setup.sh` sources `.env`;
  standalone `make` calls need `set -a && . ./.env && set +a` first.
- Repo IDs / data root: `cli.py` reads `CLAE_HF_REPO`, `CLAE_CKPT_REPO`,
  `CLAE_DATA_ROOT` from the env with literal defaults (these aren't secrets).
- Fixed latent bug: `MDC_API_KEY` (needed by `common_voice_bn`) was never
  written by `setup.sh`'s `_creds.py` heredoc nor listed in `.env.example`, so
  the Common Voice download crashed on import. Now in `.env.example`.
- Removed the dead `requires_credentials` adapter field — declared on every
  adapter but never read anywhere.
- `.gitignore`, `.env.example`, `README.md`, `CODEBASE.md` updated.

## 2026-06-16

**Data prep: Common Voice swap, HF subdir fixes, local pipeline make targets**

- Replaced the Kaggle `bengaliai_speech` adapter with `common_voice_bn`
  (Mozilla Common Voice Bengali via the `datacollective` SDK + `MDC_API_KEY`).
  CC0-licensed and needs no per-competition rules acceptance, which the Kaggle
  competition download kept 401-ing on. Registry, Makefile `DATASETS`, README,
  CODEBASE.md, and `_creds.example.py` updated; `kagglehub` dep dropped,
  `datacollective` added (`kaggle` kept for `regspeech12`).
- Fixed `shrutilipi` and `kathbath` adapters: their HF repos key the Bengali
  subset under `bengali/` (not `bn/`), so `allow_patterns` matched 0 files.
  Kathbath has no `test` split, so `valid-*` shards are used as the eval set.
- Added Makefile targets `download-data` (raw download), `build-data` (full
  local pipeline: download → transcode → manifests under `STAGING_DIR`, with a
  `LIMIT` knob for smoke tests).

## 2026-06-15

**Attention seq2seq ASR diagnostic probe (`eval/eval_asr_attn.py`)**

- New `eval/eval_asr_attn.py`: autoregressive Transformer decoder probe over
  the same frozen encoder features as `eval_asr.py`, but with **no CTC T>=L
  constraint**. Lets us attribute poor ASR CER to either (a) CTC's frame-rate
  alignment limit or (b) the encoder representation itself.
- Reuses `_filter_manifest_by_duration` and `_load_feats_and_text` from
  `eval_asr.py` verbatim for a fair feature comparison. Writes filtered
  manifests with an `.attn.` infix so they never clobber the CTC probe's
  outputs. Caches vocabulary to `<train_manifest>.charset_attn.json`
  (distinct from `.charset.json`).
- `AttnDecoderHead`: `Linear` in-proj + `SinusoidalPE` on both memory and
  target embeddings + `nn.TransformerDecoder` + output projection. Greedy
  autoregressive decode respects per-sample valid frame lengths via
  `memory_key_padding_mask`.
- Output JSON matches `eval_asr.py` schema where applicable; omits
  `upsample_factor`/`infeasible` keys (not relevant); adds `decoder` config
  block and `"ctc_free": true`.
- `CODEBASE.md` Evaluation section updated.

## 2026-06-12

**Fresh-VM bootstrap + packed-manifest path fix**

- **`setup.sh` (new)**: one-shot GPU-VM bootstrap — loads `.env` (template
  rewritten in `.env.example`), generates `clae_data/_creds.py`, then `make
  prepare` → `make fetch-data` → `make train`. Falls back to
  `WANDB_MODE=offline` when no W&B key is set; `--no-train` stops after the
  fetch. Only `HF_TOKEN` is required for training (Kaggle keys are
  prep-instance only).
- **Bug fix — packed-manifest path resolution**: `clae_data.pack` writes rows
  relative to the dataset root (`audio/<ds>/<id>.flac`) but manifests live in
  `<root>/manifests/`, while `AudioDataset` and `eval_asr` resolved relative
  paths against the manifest's own dir — so `make fetch-data && make train`
  failed on the first batch. New `resolve_manifest_root` in `data/dataset.py`
  probes the first relative row against both candidate roots and fails fast
  at construction; both consumers use it.
- **Repro pins**: dead `uv.lock` line removed from `.gitignore` (the lockfile
  is tracked; the rule would silently swallow it if ever untracked) and
  `.python-version` (3.11) added so `uv sync` picks the same interpreter
  everywhere.

## 2026-06-11

**Simplification pass: dead-code removal, config unification, doc consolidation**
(`simplification` branch). No model/loss math changed — external module
interfaces are unchanged.

- **Config unification**: deleted all mirror `@dataclass` configs (Frontend,
  Encoder, MHC, Decoder, Projector, SIGReg, MultiResSTFT, WaveAug,
  WaveChunkMask); modules now take the pydantic `*Cfg` classes from
  `utils/schema.py` directly — single source of truth. `DatasetConfig` in
  `data/dataset.py` kept (runtime object, not YAML-mirrored).
- **Encoder stack**: removed dead `key_padding_mask` plumbing and the
  Zipformer-era compat args (`pos_emb`/`chunk_size`/`attn_mask`); internal
  layout standardized to `(B, T, D)` (mHC residuals `(S, B, T, D)`). mHC kept
  for an upcoming on/off ablation.
- **`models/sigreg.py`**: removed DDP helpers (single-GPU project);
  `SIGReg.forward` now returns a bare scalar (the stats dict was always
  discarded).
- **`losses/multires_stft.py`**: removed unused `mask` / `target_mags` params.
- **`train.py`**: validation computes `val_stft` only (`val_sig` removed —
  not train-comparable, redundant with training-side gauges); val
  dataset/dataloader built once at startup; one-line guard noting
  `l_global ≡ 0` when `num_globals == 1`.
- **Removed the dead `use_latent` thread** end-to-end (`eval_asr`,
  `eval/common`, `run_probes`, `AsrCfg`, both configs).
- **`eval/run_probes.py`**: stale getattr-defensive block replaced with
  direct schema attribute access.
- **Deleted dead code**: `optim/` (empty package), `clae_data/wandb_setup.py`,
  `validate_record` in `clae_data/schema.py`, `sweep.yaml` + `sweep_fast.yaml`,
  `scripts/{memory_test,reconstruct_sample,count_params}.py`,
  `eval/extract_embeddings.py` + `iter_embeddings` in `eval/common.py`, the
  tracked `wandb/` dir and generated `.static-analysis` reports (configs kept).
  `.gitignore` additions: `wandb/`, `.cache_ggshield`, `.ruff_cache/`.
- **`reference-implementations/` slimmed**: full vendored repos (`vjepa2`,
  `RAE-main`, `le-wm`) moved out of the repo to
  `../reference-implementations-archive`; single-file refs +
  `*-REIMPLEMENTATION_NOTES` + a new README remain in-tree.
- **Doc consolidation**: deleted `COMMANDS.md` (folded into README's "Running
  things"), `SIMPLIFICATION_PLAN.md` (open decisions → `LAB_NOTEBOOK.md`),
  `DATASET_PIPELINE_PLAN.md` (key-purge procedure inlined into README's
  credentials notice; how-to already in README), and `HISTORICAL_CHANGES.md` +
  `RESEARCH_SUMMARY_2026_04_21.md` (superseded history, kept in git). Rewrote
  `CODEBASE.md` to match the current tree; surgical README fixes (folder guide,
  removed `calm_like_exp0.yaml` refs, corrected the "Notes" claim that removed
  experimental paths were still config toggles).
- **Probe / eval / logging cleanups**: merged the ~95%-identical
  `eval/eval_emotion.py` + `eval/eval_gender.py` into one
  `eval/eval_cls_probe.py` (required `--label_key`, `--hidden` arg, always
  reports accuracy + macro-F1; `run_probes.py` passes `--hidden 256/128` to
  preserve per-probe capacity). Root `Config` drops `extra="allow"` so
  root-level typos fail loudly (inherits `extra="forbid"`). Eval checkpoint
  loading is now filter-then-`strict=True` (`eval/common.py`,
  `eval/eval_recon.py`, `scripts/check_rank.py`, `scripts/visualize_latents.py`)
  — train checkpoints hold the full ModuleDict, so keys are filtered to the
  built submodules before a strict load. `.gitignore` `data/` narrowed to
  `data/manifests/` (the broad pattern was shadowing tracked `data/*.py`).
  `RotaryEmbedding._maybe_build` cache check now includes `dtype` (an
  autocast-fp16 cache was being served to later fp32 calls). `train.py`
  per-dataset log averaging switched to sum+count pairs so intermittent
  `loss_stft/<ds>`/`loss_wav/<ds>` keys report a true mean instead of being
  divided by the full microbatch/log-interval denominator.
- **UTF-8 pinned on text I/O**: `data/dataset.py` manifest reads,
  `utils/config.py` YAML loads, and `utils/checkpoint.py` run-metadata writes
  now pass `encoding="utf-8"` explicitly. Under a C/POSIX locale (WSL2/SSH)
  Python's default open() encoding is ASCII, which crashed a run at its first
  eval when the val manifest's Bengali text hit `_read_manifest`
  (UnicodeDecodeError on byte 0xe0). The configs' non-ASCII comment characters
  would have tripped the same way on config load.

## 2026-06-10

**Anti-collapse change set after the 8,280-step local_6gb run rank-collapsed**
(z_rank 3.62/64, z_rank_utt 0.54 — see `LAB_NOTEBOOK.md` for the diagnosis and
`docs/EXPERIMENT_PLAN_2026_06_10.md` for the next-run plan). Root cause:
SIGReg and JEPA both act on the 32-dim projector output, recon is weighted
30× below JEPA, and AdamW wd 0.01 deletes the unconstrained encoder dims —
"the projector absorbs the regularization". Edits land across several files in
parallel; exact details are authoritative in the code:

- **`train.py` / `utils/schema.py`**: two new SIGReg branches sharing the
  existing `SIGReg` instance — frame-level on encoder z
  (`loss.sigreg.z_weight`, logged as `l_sig_z`) and utterance-level on
  time-pooled projector output (`loss.sigreg.utt_weight`, logged as
  `l_sig_utt`). Eigenvalue clamp for the three `z_rank*` participation-ratio
  metrics (near-zero covariance let `eigvalsh` return negative eigenvalues,
  producing the impossible `z_rank_utt` 0.54).
- **`configs/local_6gb.yaml` (new) + `configs/exp0.yaml`**: projector
  `output_dim` raised to ≥ `d_model` (32→64 local, 64→192 exp0) with wider
  hidden; `weight_decay` 1e-2→1e-5; chunk-mask `target_ratio` 0.15→0.25;
  local config moves to 2.5 s segments at batch 64 (was 1.5 s × 96);
  `lowpass_min_freq` raised to 2700 Hz (stop training invariance to the
  timbre band gender/emotion probes need); gender/emotion probes enabled in
  `local_6gb.yaml`; ASR probe `steps` 1000→8000.
- **`eval/eval_asr.py`**: ×4 time-upsampling of 12.5 Hz features before the
  char-CTC head (12.5 Hz vs ~8–15 Bengali chars/sec made most samples
  CTC-infeasible; `zero_infinity=True` silently zeroed them — the probe
  measured its own handicap), duration filtering (start-crop vs
  full-transcript mismatch), infeasibility accounting, optional BiLSTM head.
- **`eval/common.py` + gender/emotion probes**: utterance-level probes
  hardened; pooled-embedding effective-rank gauge added to their output JSON.

Old checkpoints are incompatible (projector shape changed) — restart from
scratch. Note `docs/LOG_INTERPRETATION.md` healthy ranges were written for
the d_model-192 setup and the old `l_sig = 0.5×(utt+frm)` definition; they
are stale relative to this change set.

## 2026-02-01

- Created this file because repo instructions reference `agents.md` as the issue log, but it did not exist yet.
- Research-note audit: current codebase does not yet implement Zipformer+mHC encoder, LeJEPA Algorithm 2 wiring, LeJEPA SIGReg (Algorithm 1), RAE-inspired decoder mechanics, or GAN training; these gaps are now captured in `.plans/*` and `UNCERTAINTIES.md`.
- Ported Zipformer2 encoder layers + scaling into `models/zipformer.py`/`models/zipformer_scaling.py`, integrated mHC streams into `models/encoder.py`, and added a smoke test (`scripts/smoke_encoder_mhc.py`).

## 2026-04-30

- Created `COMMANDS.md` as a quick reference for training, evaluation, and data preparation commands.
- Updated `CODEBASE.md` to include `COMMANDS.md` in core documentation.

## 2026-06-02

- **Param redistribution in `configs/exp0.yaml`** (Exp0 shrunk from ~14.6M → ~6.0M trainable). Targets encoder > decoder > projector > frontend, all four blocks within ~5% of (3M, 1.5M, 1M, 0.5M):
  - Frontend channels `[64,128,192,256,256]` → `[64,128,160,192,192]` (~724K → ~503K). Frontend output still 192, so encoder d_model matches.
  - Encoder `d_model` 256 → 192, `feedforward_dim` 768 → 576 (keeps 3× ratio). mHC config unchanged. (~5.1M → ~2.88M)
  - Decoder `channels` 512 → 320, `film_hidden` 128 → 64. Ups/ResBlock/dilation layout unchanged. (~3.95M → ~1.55M)
  - Projector `hidden_dim` 2048 → 896; `n_hidden_layers` and `output_dim` unchanged. (~4.86M → ~1.04M)
- **`scripts/get_param_count.py`**: now also counts and prints the projector line, so the full four-block breakdown is visible.
- No model-code changes — the four `*Config` dataclasses default to the new values only if the config is silent; `configs/exp0.yaml` sets them explicitly. Frontend stride product (1280 → 12.5 Hz) and mHC wiring unaffected.

## 2026-02-02

- Added `REUSE.md` to document vendored repos and clarify that code is currently referenced (not yet ported) into core modules.
- Noted a design mismatch for downstream evaluation: current emotion/gender probes use pooled embeddings, but the desired direction is sequence heads over frame-level tokens.
- Ported Zipformer2 encoder layers + scaling into `models/zipformer.py`/`models/zipformer_scaling.py`, integrated mHC streams into `models/encoder.py`, and added a smoke test (`scripts/smoke_encoder_mhc.py`).
- Ported Zipformer ScaledAdam into `optim/scaled_adam.py` and added a parity test (`tests/test_scaled_adam_parity.py`).
- Rewired LeJEPA objective (center-matching) and SIGReg Algorithm 1, with tests (`tests/test_sigreg.py`).
- SIGReg now uses Epps–Pulley + sliced univariate test per vendored LeJEPA references.
- Added Eden/Eden2 LR schedulers and a CALM-like config preset (`configs/calm_like_exp0.yaml`).
- Added RAE-style latent normalization support in the decoder and a latent-stats script (`scripts/compute_latent_stats.py`).
- Added MPD/MSD discriminators and GAN losses, wired into `train.py` behind `gan.enabled`.
- Added spectral convergence term and configurability to multi-res STFT loss, with tests.
- Updated ASR probe to support end-to-end encoder features with a dry-run mode.
- Added reconstruction evaluation and a run-all benchmark entrypoint with optional baselines.

## 2026-04-17

-   **Stabilized STFT Spectral Convergence (SC) Loss**: Modified `MultiResSTFTLoss` to use the unmasked ground truth magnitude in the denominator when calculating SC on masked regions. This prevents the loss from exploding (previously reaching ~56) when the masked segment of the audio is quiet.
-   **Normalized Masked Losses**: Updated `train.py` to divide masked STFT and L1 losses by `mask_frac`, ensuring the loss scale remains consistent with unmasked validation reconstruction (~3-4).
-   **Fixed Primary Loss Stagnation**: Added a temperature scale (default 0.07-0.1) to the cosine similarity logits in `_primary_logits`. This sharpens the distribution, allowing the `l_primary` classification loss to decrease from its random-chance plateau (~0.69).
-   **Updated Config**: Added `loss.primary.temp` to `configs/exp0.yaml` for easier tuning of the primary component similarity task.

## 2026-05-22 (later)

**`simplification` branch — train.py audit pass (DDP/torch.compile prep)**

- **Removed GAN training path entirely** (`models/discriminators.py`,
  `scripts/smoke_gan_step.py`, `scripts/check_gan_params.py`,
  `gan:` block in `configs/exp0.yaml`, `GANCfg` in `utils/schema.py`,
  all GAN forward/backward/adaptive-weight logic in `train.py`). The two
  `torch.autograd.grad` calls were also DDP/compile-hostile. Recoverable from
  git history if revisited.
- **Removed inline CTC probe** (`eval/inline_probe.py`, `InlineProbeCfg`,
  `loss.inline_probe:` block, all call sites in `train.py`). Offline sanity
  check still available via `eval/eval_asr.py` (run as separate process).
- **Removed eval-on-save block** (subprocess probe orchestration, GPU shuffle
  to CPU and back, profiler pause/resume, `best_asr.pt`/`best_composite.pt`
  checkpoints, `run_eval_on_save` config, `--run_eval_on_save` CLI flag).
  Only `last.pt` is saved now.
- **Removed CodeCarbon emissions tracker** (`track_emissions` config,
  start/stop calls).
- **Simplified microbatch grad-accum**: dropped the list-of-microbatches
  pre-fetch pattern and the two-tier `mb_stats`/`accum_stats` accumulator.
  Now inline: pull → forward → backward → accumulate, single stats dict.
  Behaviour identical; ~80 fewer lines.
- **Diagnostics moved to log-step boundary**: three `torch.linalg.eigvalsh`
  calls + RMS detectors now compute only on the final microbatch of a log
  step, not every microbatch.
- **Dropped per-dataset loss breakdowns** (`meta["dataset"]` plumbing in the
  training step).
- **Tightened profiler block** into a single init + auto handler selection
  (no more eval-pause-resume since eval-on-save is gone).
- **ASR charset caching**: `eval/eval_asr.py` now writes/reads
  `<train_manifest>.charset.json` so the charset isn't rebuilt every run.
- **Deleted dead helpers**: `_pool_utt`, `_pool` (vulture-flagged).

Net: `train.py` 994 → ~470 lines. No model/loss math changed; only control
flow, removed features, and diagnostics placement.

## 2026-05-22 (dataset pipeline pass)

**`simplification` branch — `clae_data/` package replaces the prep scripts**

- **Introduced `clae_data/`** as a single unified surface for dataset prep.
  Replaces twelve scattered scripts (`prepare_*`, `create_*`,
  `audit_datasets`, `datasets_download`, `finalize_manifests`,
  `prepare_asr_manifest`). One CLI (`python -m clae_data`) with seven
  subcommands: `download`, `audit`, `build`, `push`, `fetch`,
  `publish-checkpoint`, `pack-and-push`.
- **Seven adapters** under `clae_data/adapters/`: `openslr53`,
  `bengaliai_speech`, `regspeech12`, `indicvoices`, `subak_ko`,
  `shrutilipi`, `kathbath`. Each is a `DatasetAdapter` subclass with
  `download()` + `iter_records()`. HF parquet handling is shared via
  `clae_data/adapters/_hf_parquet.py`. Adapters are registered in
  `clae_data/registry.py`.
- **`clae_data/pack.py`** is the one transform that turns adapter outputs
  into the canonical packed layout: 16 kHz mono FLAC files under
  `audio/<dataset>/`, plus four JSONL manifests (`train`, `val`,
  `asr_probe_train`, `asr_probe_val`) with paths relative to the staging
  root. Audit (drop <1s, >30s, unreadable) runs internally. Loudness norm
  is a TODO.
- **HF Hub as raw-file blob storage** (`upload_folder`), not parquet
  datasets. Rationale: lets the dataset grow incrementally — a new source
  is `upload_folder` more audio plus a versioned `train_v2.jsonl` — with
  no schema migrations. See `DATASET_PIPELINE_PLAN.md`.
- **`data/dataset.py`** now resolves relative `audio_filepath` paths
  against the manifest's parent directory, so the same JSONL works on a
  prep box and on a cloud GPU after `huggingface-cli download`.
  Standardized on the `audio_filepath` key; dropped `path` / `audio`
  fallbacks.
- **`clae_data/wandb_setup.py`** reads `WANDB_API_KEY` from
  `clae_data/_creds.py` when the env var is unset. Called from the top of
  `train.py`'s `main()` before `wandb.init`.
- **Credentials**: one gitignored file, `clae_data/_creds.py`.
  `_creds.example.py` is the committed template. Migration to env vars is
  documented in `.env.example` and in the README rotation banner.
- **`Makefile`** targets: `prepare`, `fetch-data`, `pack-and-push`,
  `train`, `evaluate`, `publish`, `all`. `make all` is the one-command
  cloud-GPU path (fetch -> train -> evaluate -> publish).
- **Deleted scripts** (all superseded by `clae_data/`):
  `scripts/datasets_download.py`, `scripts/prepare_openslr53.py`,
  `scripts/prepare_bengaliai.py`,
  `scripts/create_bengaliai_manifests.py`,
  `scripts/prepare_regspeech12.py`, `scripts/prepare_hf_parquet.py`,
  `scripts/prepare_remaining_datasets.py`, `scripts/audit_datasets.py`,
  `scripts/create_clean_manifest.py`,
  `scripts/create_dataset_splits.py`, `scripts/finalize_manifests.py`,
  `scripts/prepare_asr_manifest.py`, `scripts/create_sweep_subset.py`
  (stale 5%-subset generator for the old `combined_*.jsonl` layout), and
  `create_test_config.py` (root-level helper for the already-deleted
  `configs/exp0_test.yaml`).
- **README rewrite**: three new sections after the credentials banner —
  "One-command training on a cloud GPU", "Dataset preparation (one-time,
  on a prep instance)", and "Adding a new dataset source". The legacy
  "Data Preparation Workflow" subsection (which referenced the deleted
  scripts) was removed; the `uv` quick start now points at
  `$CLAE_DATA_ROOT/manifests/{train,val}.jsonl`. Removed a dangling smoke
  test reference to the long-deleted `scripts/smoke_gan_step.py`.
- **Stale comments** updated: `configs/exp0.yaml` data block and
  `clae_data/adapters/bengaliai_speech.py` no longer reference removed
  scripts.

## 2026-05-22

- **Encoder rewrite**: replaced Zipformer2 (`models/zipformer.py`, `models/zipformer_scaling.py`) with a clean Conformer implementation (`models/conformer.py`). `ConformerLayer` uses macaron-Conformer structure (FFN₁ → MHSA+RoPE → Conv → FFN₂ → LayerNorm) with `F.scaled_dot_product_attention` and rotary embeddings; compatible call signature preserves MHC wrapper plumbing in `models/encoder.py`. Old checkpoints are incompatible — restart from scratch.
- **Optimizer simplification**: ScaledAdam + Eden/Eden2 schedulers removed; replaced with AdamW + cosine schedule with linear warmup (`optim/lr_schedule.py`).
- **Pydantic config schema**: `utils/schema.py` added with `extra="forbid"` on all nested models; validated at startup in `utils/config.py`. `configs/exp0.yaml` is the canonical config.
- **Data pipeline**: WebDataset shard loading removed; JSONL manifest pipeline (`data/`) is now the only path. `scripts/pack_webdataset.py` deleted (orphan producer).
- **Projection head**: added `models/projector.py` MLP projection head applied before JEPA loss to stabilize training.
- **Loss rebalancing**: STFT/JEPA/SIGReg weights tuned; `loss.stft_weight` scalar added.
- **Dead code removed**: `models/zipformer.py`, `models/zipformer_scaling.py`, `optim/scaled_adam.py`, Eden scheduler, WebDataset helpers deleted. `configs/exp0_20pct_merged.yaml` and `configs/exp0_test.yaml` deleted (failed pydantic schema, legacy predictor block).
- Remaining deferred items: §3.8 cfg attribute-access migration, §3.3 MHC ablation, §3.6 eval entrypoints, §3.7 GAN path — see `SIMPLIFICATION_PLAN.md`.

## 2026-04-21

-   **Historical Commit Analysis & Documentation**: Conducted a comprehensive audit of all 23 repository commits. For each commit, analyzed changes, expected outcomes, and underlying research hypotheses.
-   **Created HISTORICAL_CHANGES.md**: Compiled the audit findings into a structured historical reference document.
-   **Git History Rewrite**: Systematically updated all commit messages and descriptions in the repository's history to reflect the refined technical understanding, outcomes, and hypotheses.
-   **Improved Repository Observability**: Standardized commit nomenclature (feat/fix/perf/refactor) and provided detailed context in the commit bodies to improve future maintainability.

## 2026-08-28

- Added a read-only, resumable W&B scalar-history exporter for the ten
  manuscript runs. It writes exact per-metric CSV provenance and unsmoothed
  vector PDF curves under the local ACL-template checkout without modifying
  W&B runs or the CUDA training environment.

## 2026-08-29

- Integrated the reduced fixed-subset FP32 evaluation into the TACL appendix
  without mixing it with the primary 210k full-data protocol. Added all seven
  CLAE conditions, external representation baselines, exact sample budgets,
  one-seed limitations, and explicit ASR absence.
- Added an unsmoothed four-panel appendix figure from the six matched 25k W&B
  histories. Corrected Mimi to a separately pretrained common-evaluation
  reference, corrected Common Voice/OpenSLR evaluations to in-domain, recorded
  deliberate stopping at 210k, and withheld SI-SDR values pending alignment
  audit.

## 2026-09-05 — Manuscript editorial cleanup

- Removed run IDs, commit hashes, W&B tracking narrative, local paths, artifact
  inventories, launcher details, and historical supervisor-report results from
  the ACL manuscript.
- Tightened scientific prose and condition labels while preserving reported
  scores, training settings, distinct evaluation protocols, and limitations.

## 2026-09-05

Redesigned journal Figure 1 as editable vector TikZ artwork with aligned waveform views, frontend and encoder stage glyphs, highlighted mHC layers, continuous latent tiles, separate projector losses, reconstruction, and frozen-feature evaluation. Updated the caption and regenerated the figure PDF, PNG, and manuscript PDF. Verified native LaTeX compilation and manually inspected the figure at manuscript width on page 3; no training or Python scripts were run.
