# Codebase map

Agent-facing reference for the current implementation. Treat the code and this
file as authoritative. `CHANGELOG.md` is a human-only historical record; agents
should not consult it for implementation decisions.

## Purpose

A continuous-latent speech autoencoder for 16 kHz audio:

`waveform → convolutional frontend → Conformer encoder → continuous z → waveform decoder`

Training combines reconstruction, JEPA view consistency, and configurable
Gaussianisation, with an optional spectrogram-domain GAN.

## Model

`models/autoencoder.py` owns the checkpointed components and preserves their
top-level state-dict prefixes:

- `frontend` — built via `build_frontend()` in `models/frontend_conv.py`,
  `(B, 1, T) → (B, C, T')`:
  - `frontend_type: conv` (`ConvFrontend`): raw-waveform strided Conv1d,
    GroupNorm, and GELU; `exact_padding: true` uses centered `ceil(L / stride)`
    padding with zero frame-grid drift.
  - `frontend_type: logmel` (`LogMelFrontend`, v3 GLaS-JEPA): FP32 80-bin
    Log-Mel (`25 ms` win, `5 ms` hop → 200 Hz, fixed scaling preserving loudness
    for Vocos when `mel_cmvn: false`; per-bin mean subtraction + utterance-global
    scalar std when `mel_cmvn: true` so quiet high-frequency bins are not amplified)
    + exact-padded strided Conv1d subsampler
    (`mel_hop_length * prod(strides) = total_stride`, e.g., `80 * 4 = 320` →
    exact 50 Hz; uses non-persistent FP32 real DFT Conv1d basis buffers
    `_conv_melspec` automatically on `xla` devices to avoid complex `torch.stft`).
  `FrontendCfg.total_stride` gives exact samples per encoder frame for both.
- `encoder` — `Encoder`, `(B, C, T') → (B, D, T')`; macaron FFNs, rotary
  attention, and convolution. `encoder_type` selects Conformer or FastConformer;
  FastConformer adds squeeze-excitation to the convolution branch.
  `conv_norm` selects `batchnorm` (legacy v1), `layernorm` (per-frame, v2), or
  `groupnorm`; `use_mask_token: true` replaces masked frames with a learnable
  `mask_token` parameter before the Conformer stack.
- `projector` — `Projector`, `(B, D, T') → (B, P, T')`; per-frame MLP (or pure
  linear projection when `n_hidden_layers: 0`) for JEPA/Gaussianisation. The
  decoder and probes consume `z`.
- `target_projector` *(optional, `model.target_projector.enabled: true`)* —
  `TargetProjector` (`models/autoencoder.py`), `(B, C, T') → (B, P, T')`;
  per-frame `LayerNorm(C) + Linear(C, P)` mapping uncontextualized frontend `h0`
  into target loss space when `loss.jepa.target_source: frontend` (DDP-wrapped
  independently of `projector`).
- `predictor` *(optional, `model.predictor.enabled: true`)* — `LatentPredictor`
  (`models/predictor.py`), `(B, D, T') → (B, P, T')`; lightweight Pre-LN RoPE
  Transformer predictor mapping masked local encoder latents to target
  projection space (used with `loss.jepa.masked_only: true` to compute JEPA
  MSE strictly on masked frames without distorting `z`).
- `decoder` — built via `build_decoder()` in `models/decoder_generator.py`:
  `decoder_type: conv_film` (`WaveformDecoder`, legacy v1 interpolation +
  FiLM residual blocks) or `decoder_type: transformer_istft`
  (`TransformerVocosDecoder`, v2 Pre-LN RoPE Transformer blocks at latent rate
  + linear interpolation to STFT grid + Vocos ConvNeXt blocks + FP32 `norm_out`
  and `head` with direct `(real, imag)` `istft_head: complex` or Vocos-style
  `(log_mag, phase)` `istft_head: polar` `exp(log_mag) * (cos(phase) + i sin(phase))`
  `torch.istft`, inferring `samples_per_frame` dynamically when `target_len=None`).

Supporting modules:

- `models/conformer.py` contains the shared encoder primitives.
- `models/mhc.py` optionally adds Manifold Hyper-Connections. The reference
  retains widened `(S, B, T, D)` streams; this encoder uses a project-specific
  uniform mean readout to return `(B, T, D)` while preserving average scale.
- `models/sigreg.py` and `models/visreg.py` are alternative parameter-free
  regularizers selected by `loss.reg_type`.
- `models/discriminator.py` is the optional spectrogram-domain MPD.

Encoder internals use `(B, T, D)`; model boundaries are channels-first.

## Training and losses

`losses.py` provides STFT/mel reconstruction (including optional multi-resolution
complex STFT L1 via `loss.stft.complex_weight`), the discriminator spectrogram,
and adversarial/feature-matching losses. STFT, complex math, and VISReg/SIGReg
Gaussianisation run in FP32 even under FP16/BF16 network autocast.

View construction:

- Globals use `aug.waveform_aug_global` (with optional `aug.clean_first_global_view=true`
  keeping global view 0 exact clean `wav_a` for reconstruction and the online CTC
  probe) and optional `aug.frontend_frame_global_mask`;
  locals may override it with `aug.waveform_aug_local` and add a waveform-aligned
  span mask.
- Local frontend frames can receive an independent span mask (zeroed or replaced
  by the encoder's learnable `mask_token` when `model.encoder.use_mask_token=true`)
  and Gaussian noise before the encoder.
- Decoder inputs receive their configured independent span mask and Gaussian
  noise regardless of whether global, local, global+local, or all views are selected.
- `loss.recon_views` selects `global` (view 0), `local` (all local views),
  `global_local` (clean global view 0 + masked local view 0), or `all` reconstruction
  against the clean waveform; when multiple views are selected, their losses are
  averaged. The GAN uses the first selected reconstruction view.

Conceptual generator objective:

`recon_weight·L_recon + wav_l1_weight·L_wav + jepa_weight·L_jepa + reg_weight·L_reg + adv_weight·λ·L_adv + fm_weight·L_fm`

`loss.visreg.mode` selects Full Marginal `pooled` (`N=1`, `(1, B_global*V_vis*T', P)`
with `N_pop >> P` avoiding finite-batch rank blindness) or Time-conditional
`per_timestep` (`(V_vis*T', B_global, P)` across independent utterances), both
with unit-RMS-normalized cached quantile targets, `global_views_only: true` to
regularize unmasked global views only, optional 1D coordinate-wise
`cross_utt_var_weight` hinge across independent utterances at each `(view, t, d)`
(blocking RoPE positional shortcuts in `pooled` mode without `B < P` rank blindness),
optional `temp_diff_weight` / `temp_diff_lag` / `temp_diff_shape_weight` VISReg
on `(p_{b,t+lag} - p_{b,t})` (enforcing `rho(lag) = 0.5` via `scale + center`
by default without Gaussian-smoothing heavy-tailed consonant jumps), plus
optional scale-free `utt_weight`-weighted center+shape utterance-mean VISReg
on `(V_vis, B_global, P)` (default `0.0` in v2/v3 to avoid temporal smoothing).
`loss.jepa.loss_type: infonce` supports continuous in-utterance Frame InfoNCE
with `infonce_min_neg_lag` (excluding overlapping-receptive-field neighbor frames
from distractors), `infonce_masked_negatives_only` (wav2vec 2.0 masked-position
distractors), and valid-frame padding exclusion.
Logging also records empirical 60 ms (`lag=3`) autocorrelations
(`latent/z/lag3_corr`, `projector/p/lag3_corr`) alongside effective rank.
`optim.separate_decoder_optim: true` gives `decoder` its own AdamW optimizer
(zero weight decay on `decoder.head`), cosine schedule, atomic FP16
`GradScaler` backoff, and gradient clip (`decoder_grad_clip`) independent of
`(frontend, encoder, projector)`. `train.online_probe.enabled: true` attaches
detached in-loop linear CTC probes on both the final latent (`z_a.detach()`)
and middle encoder layer (`n_layers // 2`, when `n_layers >= 4` and mHC is off),
trained on uncropped batch items (`orig_samples <= segment_samples`) and
evaluated on exact unpadded held-out clips (`probe/val_cer`, `probe/mid_val_cer`,
`probe/online_ctc_loss`, `probe/mid_online_ctc_loss`) without sending gradients
into the encoder. Non-finite FP16 `GradScaler` overflow checks are excluded
from pre-clip grad-norm averages/maxes while remaining tracked in
`optim/nonfinite_grad_total` and `amp/skipped_update_fraction`. `run.hf_auto_publish: true` uploads non-overwriting step- and UTC-timestamp-tagged
checkpoints to `<config_stem>/<run_id>/<config_stem>-<run_id>-step-<N>-<UTC>.pt`
(alongside `config.yaml` and `README.md`) on Hugging Face Hub in one atomic commit
via a non-blocking background worker without reloading the checkpoint into RAM;
`scripts/housekeeping.py fetch-checkpoint --config-name ... --run-id ...` resumes
from the highest-step checkpoint under that prefix. Adversarial terms exist only when `loss.adv.enabled`;
adaptive weighting can derive `λ` from reconstruction/adversarial gradients at
the decoder output. Under DDP, regularizer inputs and metrics are global while
reported loss remains world-size invariant.

## Runtime invariants

`train.py` is a CUDA entrypoint supporting one process or NCCL DDP via
`torchrun`. It owns checkpointing, W&B/JSONL logging, accumulation, AMP, the
optional discriminator optimizer, and profiling. `train_tpu.py` is the companion
dedicated PyTorch/XLA (`TPU v5e-8`, 8-core `xmp.spawn` + native `bf16` MXU)
Stage-1 SSL entrypoint sharing the exact `Config` schema, W&B metric keys,
detached CPU `_OnlineCTCProbe` (evaluated on static `(16, 1, seg_samples)` XLA
batches), memory-mapped PCM16 corpus preloading, and byte-identical CPU
checkpoints (`xm.save(..., master_only=True)` + HF Hub auto-publish) so
`kaggle_eval_v2.ipynb` and `train.py` consume TPU checkpoints without changes.

- Frontend and decoder stride products must match; the schema validates this.
- cuDNN benchmarking is enabled for fixed-shape training throughput; this is
  not a deterministic or reproducible runtime mode.
- LR is closed-form warmup plus cosine. Resume uses the completed step and the
  current schedule; changed LR inputs produce a warning instead of replaying
  or restoring scheduler state.
- Checkpoints restore model, optimizer, AMP scaler, global step, and optional
  discriminator state. The step-based scheduler is reconstructed from global
  step and the current config; it has no separately restored state. Packed
  checkpoints also store the active `data_epoch`. Resume restarts at the
  beginning of that deterministic packed epoch (same whole-shard worker
  assignment, selection, shuffle, and crops), not at an exact in-epoch sample
  position. Older checkpoints without this field retain the legacy global-step
  seed fallback. There is no EMA state in this codebase.
- AMP-overflow-skipped updates still advance the attempted-step counter.
- Every training log interval writes the same reduced row to JSONL and W&B. It
  includes objective/VISReg decomposition; globally gathered FP32 covariance
  diagnostics for clean encoder latents and the all-view projector population;
  pre-clip total/per-module gradient mean and maxima; boundary-step per-module
  update norms; clipping, AMP-skip, and non-finite counters; mHC layer internals;
  input/decoder health; throughput, source-audio exposure, and CUDA memory.
  Existing rank, decoder, and loss keys remain aliases. Packed runs additionally
  record `data_epoch` and each global rank/worker's shard IDs, shard count,
  assigned samples, and equal selected-sample quota. Static runtime metadata
  records effective batch construction, representation-view count, GPU models,
  and the fixed collapse/isotropy thresholds.
- External downstream probes (`train.eval_interval_steps`, `train.val_batches`,
  `eval.enabled`) are run out-of-loop via `eval/`; when
  `train.online_probe.enabled` is true, `data.val_manifest` also supplies up to
  `train.online_probe.val_samples` uncropped held-out clips for live in-loop
  CTC `probe/val_cer` monitoring.

## Configuration

`schema.py` is the Pydantic source of truth and rejects unknown keys. `config.py`
loads YAML and dotted overrides. Closed choices use `Literal` fields.
`DatasetConfig` in `data_loading.py` is a runtime dataclass, not YAML schema.

Full configs: `large_2kh.yaml`, `large_2kh_packed.yaml`,
`large_2kh_packed_25k.yaml`, `colab_10k_v2.yaml` (50 Hz LayerNorm Conformer
+ `TransformerVocosDecoder` + per-timestep FP32 VISReg + separate decoder
optimizer), `v3_glasjepa_50hz.yaml` (50 Hz Log-Mel GLaS-JEPA / unified Vocos),
`v3_2_pure_ssl_50hz.yaml`, `v3_3_clean_2loss_50hz.yaml`, and
`v3_6_subset_mvct_50hz.yaml` (clean 50h zero-repeat `min_duration_seconds: 3.5`,
`segment_seconds: 4.0` MVCT Stage-1 SSL benchmark for faithful GLaS-JEPA and
continuous wav2vec 2.0 reproductions; paired with `kaggle_train_v2.ipynb` for
GPU DDP and `kaggle_train_tpu.ipynb` for 8-core `TPU v5e-8`).
`large_2kh_packed.yaml` inherits from `large_2kh.yaml` with only
packed-data loader overrides.
`large_2kh_packed_25k.yaml` is the packed base configuration with only the
training endpoint reduced to 25k, retaining the original 100k LR horizon.

The six-run TACL workflow uses `large_2kh_packed_25k.yaml` as its full-objective
reference plus reconstruction-only, representation-only, mHC-off, 25 Hz, and
decoder-corruption-off configs inherited from `large_2kh_packed.yaml`. The five
ablations retain their historical `large_2kh_ablation_*_50k.yaml` names and run
IDs for resume compatibility. Every run shares the packed TAR backend, stops at
25k, and retains the underlying base config's 100k LR horizon.

## Data

`data_loading.py` contains the datasets, fixed collator, waveform augmentation,
shared span-mask construction, and waveform/feature mask application. The
default `data.backend=files` path is the existing map-style JSONL loader: rows
require `audio_filepath`, paths resolve per manifest against its directory or
its parent for `<root>/manifests/`, audio is loaded via `soundfile` (with
`torchaudio.load` fallback) and resampled with torchaudio, mixed to mono, then
cropped and padded to fixed length (or repeat-tiled when
`data.repeat_short_clips=true` and `random_crop=True`, with optional
`data.min_duration_seconds` and `data.max_hours` subset/duration filtering, while preserving raw
`orig_samples` and `valid_samples` metadata; `make_span_masks` enforces
`min_gap_frames` to prevent coalesced super-spans). `data.backend=tar`
uses `PackedTarDataset`: it validates producer format v1 descriptors without
loading `index.jsonl`, deterministically assigns whole uncompressed TAR shards
uniquely to global `(rank, worker)` consumers, streams adjacent FLAC/JSON pairs,
selects an equal full-batch quota with an exact TAR-payload-byte shuffle buffer
(plus at most one oversized selected member), decodes each PCM16 FLAC through
one libFLAC handle, and applies the same crop/pad semantics. Its shared epoch
counter is visible to spawned persistent workers.

`scripts/prepare_audio_shards.py` is the optional CPU-side producer for the
packed streaming backend. It treats an existing combined training JSONL as
the sole inventory, performs the current load → channel-mean → default
torchaudio resample sequence on each complete utterance, and writes mono 16 kHz
PCM16 FLAC members into uncompressed TAR shards. It records a versioned
`shard_manifest.json` plus `index.jsonl`, records actual encode/decode
quantization error, supports safe resume, and verifies finished archives.
Its read-only `audit` subcommand either samples index rows from a bounded
number of random shards or streams the complete corpus with `--all`, compares
the loader-equivalent decoded TAR waveform against the still-mounted original
source after identical mono/resample canonicalization, and requires a new
log-file path for progress and exact sample/shard mismatch reporting.
Finite canonical peaks outside PCM16's range are held in a reversible
per-sample storage scale (recorded as `amplitude_restore_gain` alongside
canonical/storage peaks); `PackedTarDataset` restores it before normal
training preprocessing, so no loudness normalization or training-distribution
change is introduced. Legacy shards omit those optional fields and use gain 1;
the default file backend is unaffected. Non-finite/corrupt/missing sources still
fail rather than being silently dropped. `--resume` is safe start-or-resume for
an empty or matching interrupted output only; it migrates the original v1
interrupted failure-on-peak state without redoing finalized shards. The optional
`data.backend=tar` training path consumes its `shard_manifest.json`;
`data.backend=files` remains unchanged.

`scripts/housekeeping.py make-manifests` is also the combined data-preparation
path. It uses bounded thread pools for dataset downloads, OpenSLR shards,
adapter record collection, and manifest writes. ZIP/TAR files are deleted only
after verified extraction. HF parquet adapters atomically cache extracted row
metadata in `extracted/.records.jsonl` before deleting their source shards;
that cache is the idempotence boundary for later manifest rebuilds.

Both housekeeping and `train.py` load the repo-local `.env` with
`override=False`, so shell/platform environment variables win. Worker count is
controlled by `--workers`, `HOUSEKEEPING_WORKERS`, or the Make variable of the
same name.

## Entrypoints

- `scripts/housekeeping.py` — download data, make manifests, and publish/fetch checkpoints.
- `scripts/prepare_audio_shards.py` — optional manifest-to-uncompressed-TAR
  canonical audio producer and standalone structural verifier; paired with
  `data.backend=tar` for optional training, not dataset discovery.
- `scripts/plot_ablation_diagnostics.py` — strict JSONL post-processor for the
  five matched representation conditions. It merges rows by step, uses the
  common available steps and every plotted metric, keeps encoder-latent and
  projector panels separate, and writes provenance metadata.
- `scripts/run_ablation_suite.sh` — the single six-run workflow. It serially
  completes the five 25k ablations and packed-base reference, skips intact 25k
  checkpoints, resumes an interrupted run from its newest intact checkpoint,
  and invokes the evaluator once after all training is complete.
- `scripts/run_ablation_evals.sh` — serial evaluator for the same six step-25k
  checkpoints. It runs `eval.run_all` per intact checkpoint, then pinned Mimi
  at exactly 8 quantizers / nominal 1.1 kbps, optionally prepares a blinded
  fixed-source listening bundle when `ABLATION_EVAL_LISTENING=1`, and
  consolidates raw summaries plus a compact Markdown comparison. Failures are
  isolated so later conditions still run. The
  reconstruction source is the explicit normal validation JSONL manifest, and
  its `audio_filepath` entries must be accessible during evaluation.
- `scripts/run_tacl_statistics.sh` — fixed-checkpoint TACL evidence launcher.
  It validates all six step-25k checkpoints before writing outputs, keeps the
  data/split seed fixed, repeats stochastic probes at seeds 0/1/2, reuses
  frozen ASR and temporal-emotion features across seeds, and publishes paired
  bootstrap statistics only after every configured evaluation succeeds.
- `scripts/run_full_evaluation_suite.sh` — resume-aware seven-checkpoint
  evaluation launcher for the six 25k conditions plus the packed 210k
  `last.pt`. Its compact default uses one fixed seed and the original full-data
  evaluation budgets, and evaluates FP32 reconstruction, exact-8-
  quantizer Mimi reconstruction, ASR, generic emotion, age, gender, speaker
  ID, and verification. Temporal-emotion variants are opt-in through
  `FULL_EVAL_TASKS`. A successful task writes a neighbouring `.ok` marker, so
  interrupted or failed tasks retry without repeating completed work. Shared
  external baseline tables are evaluated once against the packed 210k run;
  their Mimi representation features remain continuous pre-quantization
  latents, separate from the bitrate-controlled reconstruction baseline.
- `eval/bootstrap_statistics.py` — result-only paired bootstrap analyzer. It
  aligns the same item IDs across systems, reports probe-seed mean/sample SD
  separately from sampling uncertainty, bootstraps utterances for
  reconstruction/ASR, speakers for classification, and speakers or predefined
  trials for verification, and never retrains a probe.
- `scripts/build_listening_study.py` — verifies that every condition saved the
  same originals, samples a deterministic shared set, copies anonymized
  stimuli and a ratings template into a public directory, and preserves the
  condition/source key separately. It prepares stimuli only; it does not
  collect or analyze human ratings.
- `scripts/summarize_ablation_evals.py` — result-only companion used by the
  ablation evaluator to combine per-condition summaries without rerunning them.
- `scripts/download_subesco.py` — materializes the processed
  `sajid73/SUBESCO-audio-dataset` Parquet release into local WAV files plus a
  label-preserving TSV at `datasets/SUBESCO/` for emotion evaluation.
- `Makefile` — setup, data preparation, training, and run cleanup.
- `eval/run_all.py` — reconstruction evaluation plus configured probes. Each
  checkpoint writes one self-contained `step_<N>/` directory and summary;
  `eval.enabled` and child probe flags are honored, missing manifests are
  reported as skips, and latent visualization is opt-in with `--visualize`.
  Reconstruction runs the CLAE forward pass and metrics in FP32; this avoids
  BF16 decoder-activation overflow on otherwise finite held-out inputs. It
  reports fixed-source per-item MR-STFT components, waveform L1,
  SI-SDR, STOI, ESTOI, and wide-band PESQ with coverage/failure records and
  optional paired audio. Report mode additionally runs both SUBESCO temporal
  emotion heads and a t-SNE/UMAP figure colored by UTMOSv2 MOS; an
  explicit SUBESCO root is required or these tasks are recorded as skipped.
  Reruns remove stale per-task artifacts, apply bounded timeouts, and return a
  failing status after writing the summary if a requested task is incomplete.
  Step-less legacy checkpoints require `--step`.
  CLAE and Mimi share the explicit evaluation STFT config from
  `eval/recon_metrics.py`; strict completeness requires every metric on every
  item. This runner does not orchestrate the standalone speaker, age,
  attention-ASR, or Kathbath evaluations.
- `eval/repr_bench.py` — shared frozen-feature adapter registry and versioned
  embedding cache. Supports CLAE, WavLM, Whisper-tiny, ECAPA, emotion2vec,
  Mimi, Higgs Audio V2, and XCodec2; codec adapters use continuous
  latent/quantizer-decoded vectors and never substitute discrete code IDs.
  emotion2vec is extracted through its official FunASR 50 Hz frame-feature API.
  The default comparison set is the smaller CLAE/random/WavLM/Mimi core; heavier
  adapters remain available through `--models`. The random CLAE control is
  deterministically seeded and checkpoint-identified in the cache; decoded
  audio is fingerprinted so changed clips invalidate embedding and UTMOS
  results. Multi-pool callers extract frame features once, then derive mean and
  mean+std embeddings. Remote adapter revisions are immutable Hub commits, and
  cache hits pair embeddings with the current dataset labels.
- `eval/eval_emotion.py`, `eval/eval_speaker_id.py`, `eval/eval_speaker_verif.py`,
  and `eval/eval_age.py` — downstream representation probes. Emotion, age,
  and Common Voice gender use speaker-disjoint group folds; closed-set speaker
  ID holds out utterances from the same enrolled speakers; speaker verification
  scores all utterance pairs. The demographic probe reads a selected `age` or
  `gender` column from local Common Voice Bengali `validated.tsv`.
  Probe outputs separate data selection, split, and probe seeds and retain
  item/speaker predictions for paired resampling. Verification stores compact
  predefined trial identities and scores in a compressed NPZ artifact.
- `eval/eval_asr_attn.py` — fixed-budget 2-layer Transformer-decoder ASR probe;
  it accepts the shared adapters and is the content metric for low-rate CLAE.
- `eval/eval_asr_baselines.py` / `kaggle_eval_v2.ipynb` — frozen-feature CTC
  ASR comparison (Linear + 2-layer BiLSTM) on CUDA GPUs using `soundfile`
  decoding; `kaggle_eval_v2.ipynb` pre-decodes 3,400 unseen Bengali.AI Speech
  clips once in parallel into RAM and evaluates public HF checkpoints
  (`v1`, `v2.1`, `v2.3`, `v2.4` L8 + L4) against `mel_80`, `wavlm`, and
  `v2_random` alongside held-out MR-STFT/STOI/ESTOI/PESQ with zero secrets.
  CLAE and external adapters both use versioned, resumable per-utterance frame
  caches; checkpoint/config/adapter settings and source-audio identities are
  validated before reuse. CLAE cache identity hashes the fully resolved config,
  including inherited bases and overrides. Actual audio durations are verified
  before extraction so a cropped waveform is never paired with a full transcript.
  Feature extraction is batched for CLAE and reuses one frozen external adapter
  across train/dev. Training and greedy evaluation load/pad only the current
  `DataLoader` batch (`--num_workers 0` by default), keeping RAM proportional to
  batch size for every model. The head and replacement sampler use a recorded
  deterministic seed; head initialization is reset after extraction so cache
  hits and misses are identical.
- `eval/eval_emotion_temporal.py` / `eval/eval_emotion_transformer.py` —
  condition-safe attentive-statistics and Transformer temporal emotion probes;
  both accept explicit checkpoint, SUBESCO root, data/split/probe seeds, and
  output paths. Their validated frame cache excludes the probe seed so frozen
  extraction is shared across repeated probe runs.
- `eval/eval_repr_cluster.py` — condition-safe t-SNE/UMAP plots colored by
  UTMOSv2 predicted MOS of the source audio. UTMOSv2 package code is locked to
  commit `cc2700db57bb83ee13dc31ebe1b868c254e15d09`; the upstream default weight
  URL is not revisioned, so runtime metadata and cache identity include the
  exact loaded state-dictionary SHA-256, config, fold, and seed. An explicit
  local weight path can be supplied with `UTMOSV2_CHECKPOINT`.
- `eval/eval_repr_viz.py` / `eval/render_compact_scorecard.py` — PCA+UMAP
  attribute plots and Markdown scorecard aggregation.
- `eval/eval_mimi_recon.py` — pinned Mimi reconstruction baseline using the
  same fixed-source per-item metric pipeline as CLAE. It enforces exactly eight
  quantizers and fails rather than silently evaluating all codebooks.
- `eval/recon_metrics.py` — shared reconstruction metric and coverage layer.
  SI-SDR is internal; STOI/ESTOI and PESQ use the pinned
  `reconstruction-metrics` project extra (`pesq` is Linux-only) and expose
  dependency/per-item failures instead of hiding missing metrics.
- `scripts/reconstruct_audio.py` / `reconstruct_live.py` — reconstruction tools.
- `scripts/visualize_latents.py` — standalone latent visualization.

## Documentation roles

- `README.md` — human-facing setup and workflows.
- `TACL_EXPERIMENT_REPORT.md` — audited paper/thesis-ready synthesis of the
  published 25k/210k evaluation artifacts, including explicit coverage gaps
  and claims that the current evidence can support.
- `CODEBASE.md` — current agent-facing map.
- `CHANGELOG.md` — human-only change history.
- `docs/ABLATION_LOGGING_REQUIREMENTS.md` — implemented logging and plotting contract
  for the matched ablations; its hardware smoke-run acceptance check remains to
  be performed in the target CUDA environment.
- `docs/EXTRA_EVALUATIONS.md` — matched-checkpoint evaluation and reporting checklist
  for the TACL evidence package.
- `docs/ABLATION_RUNS.md` — user-facing serial launch, resume, output-path, and
  multi-GPU instructions for the matched ablation suite.
- `docs/WANDB_CURVE_EXPORTS.md` / `scripts/export_wandb_raw_curves.py` —
  read-only, resumable W&B export of exact scalar histories and unsmoothed
  single-series PDF plots for the ten manuscript runs. The script is run in an
  isolated W&B environment so it does not resolve the project's CUDA stack.
- `journal-latex-acl-template/acl_latex.tex` — TACL manuscript source. Two
  main comparison tables separate the main pretraining run's full-data protocol
  from the reduced fixed-subset ablations. Each has reconstruction and
  representation panels including external references. Classification and EER
  are percentages throughout tables; CER/WER/minDCF remain ratios. The complete
  reduced comparison includes ESTOI and all available Mimi reconstruction
  proxies. The earlier incomplete 400-clip matched evaluation is complementary
  evidence, never filled from reduced results. SI-SDR remains explicitly
  withheld pending waveform investigation.
- `journal-latex-acl-template/figures/tikz/ablation_training_curves.tex` —
  compact unsmoothed appendix comparison of the six matched 25k W&B histories,
  generated directly from the raw CSV exports.

The manuscript uses the unmodified official TACL submission style and separates
replication details from complementary tables/figures after references. It omits
full internal tracking histories, local machine paths, and the historical 170k
appendix. External adapter revisions, run names, and split fingerprints are
retained in the manuscript directory's README and canonical evaluation artifacts,
not the paper. Use “main pretraining run” as the reader-facing name; preserve the
210,000-step endpoint and 25,000-step matched budget in the methods. The
author's release intent is code, recipes, and
checkpoints, without manifests. The main text discloses unresolved SI-SDR and
provenance limits and keeps the 210k and two 25k evaluation protocols distinct.

`reports/demographic_label_audit.json` records gold-label inventories and a
training-fold majority reference derived from saved full/reduced predictions,
with source hashes and fold scores. It contains no new model evaluation. Full
age has five classes (only two fifties clips), while reduced age has four. The
selected full-data and every reduced CLAE age macro-F1 are below that reference.
Do not restore claims of useful age prediction without new supporting evidence.

Figure 1 publication artwork (2026-09-05): `journal-latex-acl-template/figures/tikz/clae_architecture.tex` is the standalone TikZ source; its vector PDF is included by `acl_latex.tex`. The inspected preview is `clae_architecture_v06.png`. Four panels distinguish shared feature extraction, projector objectives, auxiliary reconstruction, and frozen-feature evaluation. Build the figure with XeLaTeX; build the manuscript with pdfLaTeX. Figure QA is recorded in `figures/tikz/QA.md`.

Figure 2 retains the frame-level VISReg mechanism, with explicit center, scale,
and shape terms matched to `models/visreg.py`; `visreg_adaptation_editorial.png`
is the revised preview. Figure 3 retains the six matched training histories in
the complementary appendix; `ablation_training_curves_editorial.png` uses the
same raw CSV mappings, with no smoothing. Its step axis counts attempted
training steps; dashed components have zero objective weight. Neither figure
is evidence of generalization. The abstract is concise and citation-free;
attribution remains in the introduction and methods.
