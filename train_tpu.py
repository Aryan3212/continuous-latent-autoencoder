from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import pathlib
import random
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
import yaml
from dotenv import load_dotenv

load_dotenv(pathlib.Path(__file__).resolve().parent / ".env", override=False)

from config import apply_overrides, load_config
from data_loading import (
    AudioDataset,
    DatasetConfig,
    apply_frame_mask,
    apply_waveform_augment,
    apply_waveform_chunk_mask,
    make_span_masks,
)
from losses import MelLoss, MultiResSTFTLoss
from models.autoencoder import Autoencoder
from models.mhc import MHCWrapper, sinkhorn_log
from models.sigreg import SIGReg
from models.visreg import VISReg
from schema import Config
from train import (
    JsonlLogger,
    _OnlineCTCProbe,
    _ScheduleInputs,
    _TANH_SATURATION_ABS,
    _build_scheduler,
    _char_edit_distance,
    _checkpoint_schedule_inputs,
    _clean_state_dict,
    _ctc_greedy_decode,
    _global_local_jepa_loss,
    _lag_autocorr,
    _maybe_publish_hf,
    _now_run_id,
    _participation_ratio,
    _schedule_inputs,
    _warn_schedule_change,
    maybe_init_wandb,
)
from training_diagnostics import (
    COLLAPSED_DIM_STD_THRESHOLD,
    ISOTROPY_EPS,
    module_grad_norm,
    module_update_norm,
    representation_distribution_stats,
    snapshot_trainable_parameters,
)

_VAL_STATIC_BATCH_SIZE = 16


@dataclass(frozen=True)
class _PreloadedTrainCorpus:
    """Contiguous PCM16 buffer shared zero-copy across forked TPU workers via Linux CoW."""

    pcm16_flat: torch.Tensor
    offsets: torch.Tensor
    texts: tuple[str, ...]
    total_hours: float


@dataclass(frozen=True)
class _StaticValCorpus:
    """Fixed-shape (B_val, 1, seg_samples) batches so XLA compiles probe eval once."""

    id2ch: tuple[str, ...]
    padded_batches: tuple[torch.Tensor, ...]
    valid_samples: tuple[int, ...]
    ref_texts: tuple[str, ...]


# Pre-decoded audio is written once by main() into a memory-mapped PCM16 cache file on
# /kaggle/tmp (or system tmpdir) and mapped read-only/CoW via torch.from_file(..., shared=False)
# inside each spawned PJRT worker so xmp.spawn(..., start_method="spawn") stays 100% fork-safe
# while all 8 TPU processes share the exact same OS page-cache RAM pages without /dev/shm limits.


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Dedicated PyTorch/XLA multi-core TPU v5e-8 Stage-1 SSL trainer."
    )
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    parser.add_argument("--resume", default=None, help="Path to checkpoint (.pt) to resume.")
    parser.add_argument(
        "--max_hours",
        type=float,
        default=None,
        help="Stop cleanly after this many wall-clock hours and save last.pt.",
    )
    parser.add_argument(
        "--no_preload_ram",
        action="store_true",
        help="Disable parent-process in-RAM CoW PCM16 audio preloading.",
    )
    parser.add_argument(
        "--nprocs",
        type=int,
        default=None,
        help="Number of XLA processes to spawn (default: None -> all 8 TPU v5e-8 chips).",
    )
    parser.add_argument("overrides", nargs="*")
    return parser.parse_args()


def _seed_all_tpu(seed: int, *, xm: Any | None = None, device: torch.device | None = None) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if xm is not None and hasattr(xm, "set_rng_state"):
        try:
            xm.set_rng_state(seed, device=device)
        except TypeError:
            xm.set_rng_state(seed)


def _xla_world_size(xm: Any, xr: Any) -> int:
    if xr is not None and hasattr(xr, "world_size"):
        return int(xr.world_size())
    return int(xm.xrt_world_size())


def _xla_ordinal(xm: Any, xr: Any, fallback_rank: int) -> int:
    if xr is not None and hasattr(xr, "global_ordinal"):
        return int(xr.global_ordinal())
    if hasattr(xm, "get_ordinal"):
        return int(xm.get_ordinal())
    return int(fallback_rank)


def _xla_is_master(xm: Any, rank: int) -> bool:
    if hasattr(xm, "is_master_ordinal"):
        return bool(xm.is_master_ordinal())
    return rank == 0


def _xla_sync(torch_xla_mod: Any, xm: Any) -> None:
    if hasattr(torch_xla_mod, "sync"):
        torch_xla_mod.sync()
    else:
        xm.mark_step()


def _xla_gather_with_grad(x: torch.Tensor, world_size: int, xf: Any) -> torch.Tensor:
    """Autograd-enabled cross-core all_gather along dim=0.

    ``torch_xla.core.functions.all_gather`` narrows ``grad_output`` to each
    core's local slice in backward (matching ``_gather_with_grad`` in ``train.py``),
    so multiplying the regularizer loss by ``reg_scale = float(world_size)``
    cancels the ``1 / world_size`` gradient average in ``xm.all_reduce``.
    """
    if world_size <= 1:
        return x
    return xf.all_gather(x.contiguous(), dim=0)


def _xla_all_gather_no_grad(x: torch.Tensor, world_size: int, xm: Any) -> torch.Tensor:
    if world_size <= 1:
        return x
    return xm.all_gather(x.contiguous(), dim=0)


def _preload_train_corpus_in_ram(
    train_ds: AudioDataset,
    *,
    sample_rate: int,
    min_duration_seconds: float,
    mmap_dir: pathlib.Path,
    max_workers: int = 16,
) -> None:
    """Pre-decode all valid clips in parallel into one contiguous memory-mapped PCM16 cache."""
    t0 = time.perf_counter()
    n_candidates = len(train_ds.items)
    min_samples = (
        int(round(min_duration_seconds * sample_rate)) if min_duration_seconds > 0.0 else 1
    )
    tls = threading.local()

    def _decode_one(idx: int) -> tuple[np.ndarray, str] | None:
        item = train_ds.items[idx]
        raw_path = item.get("audio_filepath")
        if not isinstance(raw_path, str) or not raw_path:
            return None
        path = train_ds._resolve_path(idx, raw_path)
        try:
            data, sr = sf.read(path, dtype="float32", always_2d=True)
            if data.shape[0] == 0:
                return None
            mono = data.mean(axis=1) if data.shape[1] > 1 else data[:, 0]
            wav = torch.from_numpy(np.ascontiguousarray(mono, dtype=np.float32))
        except Exception:
            try:
                wav, sr = torchaudio.load(path)
                wav = wav.mean(dim=0) if wav.ndim > 1 else wav.flatten()
                wav = wav.to(torch.float32)
            except Exception:
                return None
        sr_int = int(sr)
        if wav.numel() == 0:
            return None
        if sr_int != sample_rate:
            resamplers: dict[int, torchaudio.transforms.Resample] | None = getattr(
                tls, "resamplers", None
            )
            if resamplers is None:
                resamplers = {}
                tls.resamplers = resamplers
            resampler = resamplers.get(sr_int)
            if resampler is None:
                resampler = torchaudio.transforms.Resample(sr_int, sample_rate)
                resamplers[sr_int] = resampler
            wav = resampler(wav)
        n_samp = int(wav.numel())
        if n_samp < min_samples or not bool(torch.isfinite(wav).all().item()):
            return None
        pcm16 = (
            wav.clamp(-1.0, 1.0)
            .mul(32767.0)
            .round()
            .to(torch.int16)
            .numpy()
            .copy()
        )
        raw_text = item.get("text") if isinstance(item, dict) else None
        text = raw_text.strip() if isinstance(raw_text, str) else ""
        return pcm16, text

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    decoded_clips: list[np.ndarray | None] = []
    texts_list: list[str] = []
    total_samples = 0
    skipped = 0
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
            for result in ex.map(_decode_one, range(n_candidates), chunksize=64):
                if result is None:
                    skipped += 1
                    continue
                pcm16_arr, txt = result
                decoded_clips.append(pcm16_arr)
                texts_list.append(txt)
                total_samples += int(pcm16_arr.shape[0])
    finally:
        torch.set_num_threads(prev_threads)

    n_valid = len(decoded_clips)
    if n_valid == 0 or total_samples == 0:
        raise RuntimeError(
            f"RAM preload found 0 valid clips out of {n_candidates} manifest rows."
        )

    mmap_path = mmap_dir / "pcm16_flat.bin"
    pcm16_flat = torch.from_file(
        str(mmap_path), shared=True, size=total_samples, dtype=torch.int16
    )
    offsets = torch.empty(n_valid + 1, dtype=torch.int64)
    offsets[0] = 0
    cursor = 0
    for i in range(n_valid):
        arr = decoded_clips[i]
        assert arr is not None
        n = int(arr.shape[0])
        pcm16_flat[cursor : cursor + n].copy_(torch.from_numpy(arr))
        cursor += n
        offsets[i + 1] = cursor
        decoded_clips[i] = None
    del decoded_clips
    del pcm16_flat

    total_hours = float(total_samples) / float(sample_rate * 3600.0)
    ram_gb = (total_samples * 2 + offsets.numel() * 8) / float(1024**3)
    torch.save(
        {
            "total_samples": total_samples,
            "offsets": offsets,
            "texts": tuple(texts_list),
            "total_hours": total_hours,
        },
        mmap_dir / "train_meta.pt",
    )
    elapsed = time.perf_counter() - t0
    print(
        f"[tpu-preload] preloaded {n_valid:,}/{n_candidates:,} clips "
        f"({total_hours:.2f}h @ {sample_rate} Hz, skipped={skipped}) into "
        f"{ram_gb:.2f} GB shared mmap PCM16 cache in {elapsed:.1f}s.",
        flush=True,
    )


def _prepare_static_val_corpus(cfg: Config) -> _StaticValCorpus | None:
    """Pre-build static (16, 1, seg_samples) validation batches in parent RAM."""
    pcfg = cfg.train.online_probe
    if not pcfg.enabled:
        return None
    dcfg = cfg.data
    if dcfg.backend != "files" or not pathlib.Path(dcfg.train_manifest).is_file():
        return None

    texts: list[str] = []
    scanned = 0
    with open(dcfg.train_manifest, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if scanned >= pcfg.max_vocab_rows:
                break
            scanned += 1
            row = json.loads(line)
            t = row.get("text") if isinstance(row, dict) else None
            if isinstance(t, str) and t.strip():
                texts.append(t)
    chars = sorted({c for t in texts for c in t.lower() if c != "\n"})
    if len(chars) < 2:
        return None
    id2ch = ["<blank>"] + chars
    ch2id = {c: i + 1 for i, c in enumerate(chars)}

    if not dcfg.val_manifest or not pathlib.Path(dcfg.val_manifest).is_file():
        return _StaticValCorpus(
            id2ch=tuple(id2ch),
            padded_batches=(),
            valid_samples=(),
            ref_texts=(),
        )

    seg_samples = int(math.ceil(dcfg.segment_seconds * dcfg.sample_rate))
    samples_per_frame = cfg.model.frontend.total_stride
    val_ds = AudioDataset(
        DatasetConfig(
            manifest=dcfg.val_manifest,
            sample_rate=dcfg.sample_rate,
            segment_seconds=dcfg.segment_seconds,
            random_crop=False,
            repeat_short_clips=False,
        )
    )
    min_orig = 0.5 * dcfg.sample_rate
    unpadded_wavs: list[torch.Tensor] = []
    valid_samples: list[int] = []
    ref_texts: list[str] = []

    for idx in range(len(val_ds)):
        if len(unpadded_wavs) >= pcfg.val_samples:
            break
        meta_row = val_ds.items[idx]
        raw_text = meta_row.get("text") if isinstance(meta_row, dict) else None
        if not isinstance(raw_text, str) or not raw_text.strip():
            continue
        encoded_text = [ch2id[c] for c in raw_text.lower() if c in ch2id]
        if not encoded_text:
            continue
        try:
            sample = val_ds[idx]
        except Exception:
            continue
        orig_s = int(sample["orig_samples"])
        valid_s = int(sample["valid_samples"])
        if not (min_orig <= orig_s <= seg_samples):
            continue
        if len(encoded_text) > max(1, math.ceil(orig_s / samples_per_frame)):
            continue
        ref_text = "".join(c for c in raw_text.lower() if c != "\n")
        if not ref_text.strip():
            continue
        unpadded_wavs.append(sample["wav"][:valid_s].detach().cpu().to(torch.float32).contiguous())
        valid_samples.append(valid_s)
        ref_texts.append(ref_text)

    padded_batches: list[torch.Tensor] = []
    n_val = len(unpadded_wavs)
    for start in range(0, n_val, _VAL_STATIC_BATCH_SIZE):
        chunk = unpadded_wavs[start : start + _VAL_STATIC_BATCH_SIZE]
        xb = torch.zeros((_VAL_STATIC_BATCH_SIZE, 1, seg_samples), dtype=torch.float32)
        for bi, w in enumerate(chunk):
            xb[bi, 0, : w.numel()].copy_(w)
        padded_batches.append(xb)

    print(
        f"[tpu-preload] prepared {n_val} held-out CTC probe clips across "
        f"{len(padded_batches)} static ({_VAL_STATIC_BATCH_SIZE}, 1, {seg_samples}) batches "
        f"(vocab_size={len(id2ch)}).",
        flush=True,
    )
    return _StaticValCorpus(
        id2ch=tuple(id2ch),
        padded_batches=tuple(padded_batches),
        valid_samples=tuple(valid_samples),
        ref_texts=tuple(ref_texts),
    )


class _TPUOnlineCTCProbe(_OnlineCTCProbe):
    """CPU-resident online CTC probe avoiding CUDA autocast warnings & dynamic XLA shapes."""

    @classmethod
    def from_static_corpus(
        cls,
        cfg: Config,
        val_corpus: _StaticValCorpus | None,
        *,
        is_main: bool,
    ) -> "_TPUOnlineCTCProbe | None":
        if not is_main or not cfg.train.online_probe.enabled or val_corpus is None:
            return None
        pcfg = cfg.train.online_probe
        cpu_dev = torch.device("cpu")
        id2ch = list(val_corpus.id2ch)
        ch2id = {c: i for i, c in enumerate(id2ch) if i > 0}
        d_model = cfg.model.encoder.d_model
        head = torch.nn.Sequential(
            torch.nn.LayerNorm(d_model),
            torch.nn.Linear(d_model, len(id2ch)),
        ).to(cpu_dev)
        opt = torch.optim.AdamW(
            head.parameters(),
            lr=pcfg.lr,
            weight_decay=pcfg.weight_decay,
        )
        mid_layer_idx: int | None = None
        mid_head: torch.nn.Sequential | None = None
        mid_opt: torch.optim.AdamW | None = None
        if cfg.model.encoder.n_layers >= 4 and not cfg.model.encoder.mhc.enabled:
            mid_layer_idx = cfg.model.encoder.n_layers // 2 - 1
            mid_head = torch.nn.Sequential(
                torch.nn.LayerNorm(d_model),
                torch.nn.Linear(d_model, len(id2ch)),
            ).to(cpu_dev)
            mid_opt = torch.optim.AdamW(
                mid_head.parameters(),
                lr=pcfg.lr,
                weight_decay=pcfg.weight_decay,
            )
        mid_desc = (
            f", mid_layer={mid_layer_idx + 1}/{cfg.model.encoder.n_layers}"
            if mid_layer_idx is not None
            else ""
        )
        print(
            f"[probe] CPU-resident online CTC probe enabled: vocab_size={len(id2ch)}, "
            f"val_samples={len(val_corpus.valid_samples)}{mid_desc}",
            flush=True,
        )
        return cls(
            id2ch=id2ch,
            ch2id=ch2id,
            head=head,
            opt=opt,
            device=cpu_dev,
            val_items=[],
            mid_layer_idx=mid_layer_idx,
            mid_head=mid_head,
            mid_opt=mid_opt,
        )

    def _backward_head(
        self,
        head: torch.nn.Sequential,
        z_src: torch.Tensor,
        *,
        idx_t: torch.Tensor,
        targets_1d: torch.Tensor,
        input_lengths: torch.Tensor,
        target_lengths: torch.Tensor,
        grad_accum: int,
    ) -> torch.Tensor | None:
        head.train()
        z_probe = z_src.detach().to(device=self.device, dtype=torch.float32)
        x_sub = z_probe.index_select(0, idx_t).transpose(1, 2).contiguous()
        logits = head(x_sub)
        log_probs = F.log_softmax(logits, dim=-1).transpose(0, 1).contiguous()
        ctc_loss = F.ctc_loss(
            log_probs,
            targets_1d,
            input_lengths,
            target_lengths,
            blank=0,
            zero_infinity=True,
        )
        if bool(torch.isfinite(ctc_loss).item()):
            (ctc_loss / grad_accum).backward()
            return ctc_loss.detach()
        return None

    @torch.no_grad()
    def evaluate_precomputed_cpu(
        self,
        *,
        z_batches_cpu: list[tuple[torch.Tensor, torch.Tensor | None]],
        val_corpus: _StaticValCorpus,
        samples_per_frame: int,
    ) -> dict[str, float]:
        n_val = len(val_corpus.valid_samples)
        if n_val == 0 or not z_batches_cpu:
            return {}
        was_head_train = self.head.training
        self.head.eval()
        want_mid = self.mid_head is not None and self.mid_layer_idx is not None
        was_mid_train = self.mid_head.training if self.mid_head is not None else False
        if self.mid_head is not None:
            self.mid_head.eval()

        total_char_edits = 0
        total_ref_chars = 0
        nonempty_count = 0
        mid_char_edits = 0
        mid_nonempty_count = 0
        cursor = 0
        try:
            for z_b, z_mid_b in z_batches_cpu:
                if cursor >= n_val:
                    break
                take = min(_VAL_STATIC_BATCH_SIZE, n_val - cursor)
                z_sub = z_b[:take].float().transpose(1, 2).contiguous()
                logits = self.head(z_sub)
                pred_all = logits.argmax(dim=-1)
                mid_pred_all = None
                if want_mid and self.mid_head is not None and z_mid_b is not None:
                    z_mid_sub = z_mid_b[:take].float().transpose(1, 2).contiguous()
                    mid_pred_all = self.mid_head(z_mid_sub).argmax(dim=-1)

                t_max = z_b.size(-1)
                for bi in range(take):
                    valid_s = val_corpus.valid_samples[cursor + bi]
                    ref_text = val_corpus.ref_texts[cursor + bi]
                    t_valid = min(t_max, max(1, math.ceil(valid_s / samples_per_frame)))
                    pred_ids = pred_all[bi, :t_valid].tolist()
                    hyp = _ctc_greedy_decode(pred_ids, self.id2ch)
                    if hyp.strip():
                        nonempty_count += 1
                    total_char_edits += _char_edit_distance(ref_text, hyp)
                    total_ref_chars += len(ref_text)
                    if mid_pred_all is not None:
                        mid_ids = mid_pred_all[bi, :t_valid].tolist()
                        mid_hyp = _ctc_greedy_decode(mid_ids, self.id2ch)
                        if mid_hyp.strip():
                            mid_nonempty_count += 1
                        mid_char_edits += _char_edit_distance(ref_text, mid_hyp)
                cursor += take
        finally:
            self.head.train(was_head_train)
            if self.mid_head is not None:
                self.mid_head.train(was_mid_train)

        metrics = {
            "probe/val_cer": float(total_char_edits) / max(1, total_ref_chars),
            "probe/val_nonempty_frac": float(nonempty_count) / max(1, n_val),
        }
        if want_mid:
            metrics["probe/mid_val_cer"] = float(mid_char_edits) / max(1, total_ref_chars)
            metrics["probe/mid_val_nonempty_frac"] = float(mid_nonempty_count) / max(1, n_val)
        return metrics


def _build_epoch_rank_indices(
    *,
    n_items: int,
    seed: int,
    epoch: int,
    rank: int,
    world_size: int,
    batch_size: int,
) -> list[int]:
    """Deterministic cross-rank epoch permutation with exact equal batch count per rank."""
    epoch_rng = random.Random((int(seed) * 1_000_003) ^ (int(epoch) * 0x9E3779B1))
    perm = list(range(n_items))
    epoch_rng.shuffle(perm)
    global_batch = world_size * batch_size
    usable = (n_items // global_batch) * global_batch
    if usable == 0:
        repeats = math.ceil(global_batch / max(1, n_items))
        perm = (perm * repeats)[:global_batch]
        usable = global_batch
    return perm[rank:usable:world_size]


def _sample_batch_cpu(
    indices: list[int],
    *,
    corpus: _PreloadedTrainCorpus | None,
    disk_ds: AudioDataset | None,
    seg_samples: int,
    n_frames: int,
    samples_per_frame: int,
    repeat_short_clips: bool,
    crop_rng: random.Random,
) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, Any]]:
    """Slice B fixed-length crops on CPU with zero worker processes or dynamic shapes."""
    bsz = len(indices)
    wav_batch = torch.zeros((bsz, 1, seg_samples), dtype=torch.float32)
    valid_samples_list: list[int] = []
    orig_samples_list: list[int] = []
    metas: list[dict[str, Any]] = []

    if corpus is not None:
        pcm16 = corpus.pcm16_flat
        offsets = corpus.offsets
        texts = corpus.texts
        inv_scale = 1.0 / 32768.0
        for b, idx in enumerate(indices):
            start_off = int(offsets[idx].item())
            end_off = int(offsets[idx + 1].item())
            orig_s = end_off - start_off
            valid_s = min(orig_s, seg_samples)
            if orig_s >= seg_samples:
                crop_start = crop_rng.randint(0, orig_s - seg_samples)
                seg_i16 = pcm16[start_off + crop_start : start_off + crop_start + seg_samples]
                wav_batch[b, 0].copy_(seg_i16).mul_(inv_scale)
            elif repeat_short_clips:
                clip_f = pcm16[start_off:end_off].to(torch.float32).mul_(inv_scale)
                repeats = math.ceil(seg_samples / max(1, orig_s))
                wav_batch[b, 0].copy_(clip_f.repeat(repeats)[:seg_samples])
            else:
                wav_batch[b, 0, :orig_s].copy_(pcm16[start_off:end_off]).mul_(inv_scale)
            valid_samples_list.append(valid_s)
            orig_samples_list.append(orig_s)
            metas.append({"text": texts[idx]})
    else:
        assert disk_ds is not None
        for b, idx in enumerate(indices):
            sample = disk_ds[idx]
            wav_batch[b, 0].copy_(sample["wav"])
            valid_samples_list.append(int(sample["valid_samples"]))
            orig_samples_list.append(int(sample["orig_samples"]))
            metas.append(sample["meta"])

    valid_frame_mask_b: torch.Tensor | None = None
    if not repeat_short_clips:
        valid_frame_mask_b = torch.zeros((bsz, n_frames), dtype=torch.float32)
        for b, vs in enumerate(valid_samples_list):
            t_valid = min(n_frames, max(1, math.ceil(vs / samples_per_frame)))
            valid_frame_mask_b[b, :t_valid] = 1.0

    batch_meta = {
        "valid_samples": valid_samples_list,
        "orig_samples": orig_samples_list,
        "meta": metas,
    }
    return wav_batch, valid_frame_mask_b, batch_meta


def _snapshot_mhc_tensors(encoder: torch.nn.Module) -> list[tuple[str, MHCWrapper, dict[str, torch.Tensor], dict[str, torch.Tensor | None]]]:
    """Snapshot small mHC parameters and pre-clip grads on XLA without calling .item()."""
    snaps = []
    for name, module in encoder.named_modules():
        if isinstance(module, MHCWrapper):
            params_snap: dict[str, torch.Tensor] = {}
            grads_snap: dict[str, torch.Tensor | None] = {}
            for pname in (
                "H_res_logits",
                "H_pre_logits",
                "H_post_logits",
                "H_res_alpha_logit",
                "branch_scale",
            ):
                p = getattr(module, pname, None)
                if p is not None:
                    params_snap[pname] = p.detach().float().clone()
                    grads_snap[pname] = (
                        p.grad.detach().float().clone() if p.grad is not None else None
                    )
            snaps.append((name, module, params_snap, grads_snap))
    return snaps


def _compute_mhc_diagnostics_from_cpu_snap(
    snaps: list[tuple[str, MHCWrapper, dict[str, torch.Tensor], dict[str, torch.Tensor | None]]],
) -> dict[str, float]:
    stats: dict[str, float] = {
        "mhc/enabled": float(bool(snaps)),
        "mhc/wrapper_count": float(len(snaps)),
    }
    if not snaps:
        return stats
    with torch.no_grad():
        for name, wrapper, p_xla, g_xla in snaps:
            p_cpu = {k: v.cpu() for k, v in p_xla.items()}
            g_cpu = {k: (v.cpu() if v is not None else None) for k, v in g_xla.items()}
            layer_name = name.replace("mhc_wrappers.", "layer_").replace(".", "_")
            prefix = f"mhc/{layer_name}"
            projected = sinkhorn_log(
                p_cpu["H_res_logits"],
                num_iters=wrapper.mhc_num_iters,
                tau=wrapper.mhc_tau,
            )
            if wrapper.identity_mix:
                alpha = torch.sigmoid(p_cpu["H_res_alpha_logit"])
                identity = torch.eye(wrapper.num_streams)
                effective = (1.0 - alpha) * identity + alpha * projected
                stats[f"{prefix}/residual_alpha"] = alpha.item()
            else:
                effective = projected

            diagonal = effective.diagonal()
            offdiag = effective - torch.diag_embed(diagonal)
            offdiag_count = max(effective.numel() - effective.size(0), 1)
            identity = torch.eye(wrapper.num_streams)
            h_pre = p_cpu["H_pre_logits"].softmax(dim=-1)
            ent_pre = -(h_pre * h_pre.clamp_min(torch.finfo(h_pre.dtype).tiny).log()).sum(dim=-1).mean()
            stats[f"{prefix}/h_pre_entropy"] = ent_pre.item()
            stats[f"{prefix}/effective_diag_mean"] = diagonal.mean().item()
            stats[f"{prefix}/effective_offdiag_abs_mean"] = (offdiag.abs().sum() / offdiag_count).item()
            stats[f"{prefix}/effective_identity_frobenius"] = (effective - identity).norm().item()
            stats[f"{prefix}/sinkhorn_max_row_sum_error"] = (projected.sum(dim=-1) - 1.0).abs().max().item()
            stats[f"{prefix}/sinkhorn_max_col_sum_error"] = (projected.sum(dim=-2) - 1.0).abs().max().item()

            if wrapper.add_branch_out_to_residual:
                h_post = p_cpu["H_post_logits"].softmax(dim=-1)
                ent_post = -(h_post * h_post.clamp_min(torch.finfo(h_post.dtype).tiny).log()).sum(dim=-1).mean()
                stats[f"{prefix}/h_post_entropy"] = ent_post.item()
                stats[f"{prefix}/branch_scale"] = torch.tanh(p_cpu["branch_scale"]).item()

            for pname, grad_t in g_cpu.items():
                stats[f"{prefix}/grad_norm/{pname}"] = (
                    0.0 if grad_t is None else grad_t.norm().item()
                )
    return stats


def _save_checkpoint_tpu(
    path: pathlib.Path,
    *,
    xm: Any,
    is_main: bool,
    step: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    optimizer_dec: torch.optim.Optimizer | None,
    cfg: Config,
    online_probe: _OnlineCTCProbe | None,
    diagnostic_counters: dict[str, int],
) -> None:
    """Save 100% byte-compatible CPU PyTorch checkpoint synchronized across all XLA cores."""
    if is_main:
        path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "step": step,
        "model": _clean_state_dict(model),
        "optimizer": optimizer.state_dict(),
        "scaler": None,
        "cfg": cfg.model_dump(),
        "diagnostic_counters": dict(diagnostic_counters),
    }
    if optimizer_dec is not None:
        payload["optimizer_dec"] = optimizer_dec.state_dict()
    if is_main and online_probe is not None:
        payload["online_probe"] = online_probe.state_dict()

    tmp = path.with_suffix(".tmp")
    # xm.save executes a collective rendezvous and batch-fetches all XLA tensors in
    # model & optimizer state_dicts onto standard CPU PyTorch storages on master_only.
    xm.save(payload, str(tmp), master_only=True)
    if is_main:
        tmp.rename(path)
    xm.rendezvous(f"ckpt_rename_{step}")


def _restore_checkpoint_tpu(
    path: str,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    optimizer_dec: torch.optim.Optimizer | None,
    online_probe: _OnlineCTCProbe | None,
    is_main: bool,
) -> tuple[int, _ScheduleInputs | None, dict[str, int]]:
    state = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    if optimizer_dec is not None and state.get("optimizer_dec") is not None:
        optimizer_dec.load_state_dict(state["optimizer_dec"])
    if is_main and online_probe is not None:
        probe_state = state.get("online_probe")
        if probe_state is None:
            print(
                "[probe] WARNING: checkpoint has no online_probe state; starting fresh.",
                flush=True,
            )
        elif probe_state.get("id2ch") != online_probe.id2ch:
            print(
                "[probe] WARNING: checkpoint online_probe vocab differs; skipping probe restore.",
                flush=True,
            )
        else:
            online_probe.load_state_dict(probe_state)
    counters = state.get("diagnostic_counters", {})
    if not isinstance(counters, dict):
        counters = {}
    clean_counters = {
        str(k): int(v)
        for k, v in counters.items()
        if isinstance(v, int) and not isinstance(v, bool) and v >= 0
    }
    return int(state.get("step", 0)), _checkpoint_schedule_inputs(state), clean_counters


def _tpu_worker(local_index: int, flags: dict[str, Any]) -> None:
    sys.stdout.reconfigure(line_buffering=True)  # type: ignore[attr-defined]

    import torch_xla
    import torch_xla.core.functions as xf
    import torch_xla.core.xla_model as xm

    try:
        import torch_xla.runtime as xr
    except ImportError:
        xr = None  # type: ignore[assignment]
    try:
        import torch_xla.debug.metrics as met
    except ImportError:
        met = None  # type: ignore[assignment]

    _shutdown = False

    def _stop_handler(sig: int, frame: object) -> None:
        nonlocal _shutdown
        print(
            f"\n[tpu-rank{local_index}] {signal.Signals(sig).name} received — "
            "stopping at next collective boundary.",
            flush=True,
        )
        _shutdown = True

    try:
        signal.signal(signal.SIGINT, _stop_handler)
        signal.signal(signal.SIGTERM, _stop_handler)
    except ValueError:
        pass  # 1-chip PJRT xmp.spawn runs worker in a non-main thread

    device = xm.xla_device()
    world_size = _xla_world_size(xm, xr)
    rank = _xla_ordinal(xm, xr, local_index)
    is_main = _xla_is_master(xm, rank)

    cfg = Config.model_validate(flags["cfg_dict"])
    config_arg: str = flags["config_arg"]
    resume_path: str | None = flags["resume_path"]
    max_hours: float | None = flags["max_hours"]
    preload_dir = pathlib.Path(flags["preload_dir"])
    no_preload_ram = bool(flags["no_preload_ram"])

    train_corpus: _PreloadedTrainCorpus | None = None
    disk_ds: AudioDataset | None = None
    if no_preload_ram:
        disk_ds = AudioDataset(
            DatasetConfig(
                manifest=cfg.data.train_manifest,
                sample_rate=cfg.data.sample_rate,
                segment_seconds=cfg.data.segment_seconds,
                random_crop=True,
                repeat_short_clips=cfg.data.repeat_short_clips,
                min_duration_seconds=cfg.data.min_duration_seconds,
                max_hours=cfg.data.max_hours,
            )
        )
    else:
        t_meta = torch.load(preload_dir / "train_meta.pt", map_location="cpu", weights_only=False)
        pcm16_mapped = torch.from_file(
            str(preload_dir / "pcm16_flat.bin"),
            shared=False,
            size=int(t_meta["total_samples"]),
            dtype=torch.int16,
        )
        train_corpus = _PreloadedTrainCorpus(
            pcm16_flat=pcm16_mapped,
            offsets=t_meta["offsets"],
            texts=t_meta["texts"],
            total_hours=float(t_meta["total_hours"]),
        )

    val_corpus_path = preload_dir / "val_corpus.pt"
    val_corpus: _StaticValCorpus | None = (
        torch.load(val_corpus_path, map_location="cpu", weights_only=False)
        if val_corpus_path.is_file()
        else None
    )

    use_amp = bool(cfg.run.amp)
    if use_amp and cfg.run.amp_dtype == "fp16":
        if is_main:
            print(
                "[tpu] NOTE: coercing run.amp_dtype='fp16' -> 'bf16' on TPU/XLA "
                "(native MXU bfloat16; no GradScaler needed).",
                flush=True,
            )
    amp_dtype = torch.bfloat16

    # 1. Identical seed across all 8 cores BEFORE model init + master param broadcast.
    _seed_all_tpu(cfg.run.seed, xm=xm, device=device)

    mcfg = cfg.model
    dcfg = cfg.data
    model = Autoencoder(mcfg)
    reg_type = cfg.loss.reg_type
    if reg_type == "sigreg":
        reg: torch.nn.Module = SIGReg(cfg.loss.sigreg)
    else:
        reg = VISReg(cfg.loss.visreg)
    model.add_module(reg_type, reg)

    recon_w = float(cfg.loss.recon_weight)
    wav_l1_w = float(cfg.loss.wav_l1_weight)
    run_decoder = (recon_w > 0.0) or (wav_l1_w > 0.0)
    if not run_decoder:
        for p in model.decoder.parameters():
            p.requires_grad_(False)

    model.to(device)
    if world_size > 1:
        xm.broadcast_master_param(model)
    _xla_sync(torch_xla, xm)

    # 2. Diversify per-rank RNGs AFTER identical parameter initialization.
    _seed_all_tpu(cfg.run.seed + rank, xm=xm, device=device)
    crop_rng = random.Random(cfg.run.seed * 10007 + rank)

    if cfg.loss.jepa.target_source == "frontend" and model.target_projector is None:
        raise ValueError(
            "model.target_projector.enabled must be True when loss.jepa.target_source='frontend'"
        )

    repr_module_names = (
        ("frontend", "encoder", "projector")
        + (("target_projector",) if model.target_projector is not None else ())
        + (("predictor",) if model.predictor is not None else ())
    )
    if is_main:
        block_params = {
            name: sum(
                p.numel() for p in getattr(model, name).parameters() if p.requires_grad
            )
            for name in (*repr_module_names, "decoder", reg_type)
        }
        print(f"[tpu] world_size={world_size} | device={device} | run_decoder={run_decoder}")
        print("[tpu] trainable parameters:")
        for _name, _n in block_params.items():
            print(f"  {_name:<16} {_n:>12,}")
        print(f"  {'total':<16} {sum(block_params.values()):>12,}", flush=True)

    recon_type = cfg.loss.recon_type
    recon_fn: torch.nn.Module | None = None
    stft_fn: torch.nn.Module | None = None
    if run_decoder:
        if recon_type == "mel":
            recon_fn = MelLoss(cfg.loss.mel, sample_rate=dcfg.sample_rate).to(device)
            stft_fn = MultiResSTFTLoss(cfg.loss.stft).to(device)
        else:
            recon_fn = MultiResSTFTLoss(cfg.loss.stft).to(device)
            stft_fn = recon_fn

    samples_per_frame = mcfg.frontend.total_stride
    seg_samples = int(math.ceil(dcfg.segment_seconds * dcfg.sample_rate))
    with torch.no_grad():
        _dummy = torch.zeros(1, 1, seg_samples, device=device)
        n_frames_per_segment = int(model.frontend(_dummy).size(-1))
    _xla_sync(torch_xla, xm)

    ocfg = cfg.optim
    repr_params = [
        p for _name in repr_module_names for p in getattr(model, _name).parameters() if p.requires_grad
    ]
    dec_params = [p for p in model.decoder.parameters() if p.requires_grad]
    dec_base_lr = ocfg.decoder_lr if ocfg.decoder_lr is not None else ocfg.lr

    if ocfg.separate_decoder_optim or not run_decoder:
        optimizer = torch.optim.AdamW(
            repr_params,
            lr=ocfg.lr,
            betas=tuple(ocfg.betas),
            eps=ocfg.eps,
            weight_decay=ocfg.weight_decay,
        )
        if run_decoder and ocfg.separate_decoder_optim:
            dec_head_params = [
                p
                for n, p in model.decoder.named_parameters()
                if n.startswith("head.") and p.requires_grad
            ]
            dec_head_ids = {id(p) for p in dec_head_params}
            dec_body_params = [p for p in dec_params if id(p) not in dec_head_ids]
            dec_groups = [{"params": dec_body_params, "weight_decay": ocfg.decoder_weight_decay}]
            if dec_head_params:
                dec_groups.append({"params": dec_head_params, "weight_decay": 0.0})
            optimizer_dec: torch.optim.Optimizer | None = torch.optim.AdamW(
                dec_groups,
                lr=dec_base_lr,
                betas=tuple(ocfg.betas),
                eps=ocfg.eps,
            )
        else:
            optimizer_dec = None
    else:
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=ocfg.lr,
            betas=tuple(ocfg.betas),
            eps=ocfg.eps,
            weight_decay=ocfg.weight_decay,
        )
        optimizer_dec = None

    active_params = repr_params + (dec_params if run_decoder else [])

    run_id: str = flags["run_id"]
    out_root = pathlib.Path(cfg.run.out_dir) / run_id
    ckpt_dir = out_root / "checkpoints"
    log_dir = out_root / "logs"

    jsonl: JsonlLogger | None = None
    wb = None
    if is_main:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        log_dir.mkdir(parents=True, exist_ok=True)
        jsonl = JsonlLogger(str(log_dir / "train.jsonl"))
        wb = maybe_init_wandb(cfg, run_id, str(out_root), resume=bool(resume_path))
        effective_batch_size = cfg.train.batch_size * cfg.train.grad_accum_steps * world_size
        try:
            git_hash = (
                subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL)
                .decode()
                .strip()
            )
        except Exception:
            git_hash = "unknown"
        meta_extra = {
            "git_hash": git_hash,
            "accelerator": "TPU-XLA",
            "data_backend": dcfg.backend,
            "preloaded_ram": train_corpus is not None,
            "train_manifest": str(dcfg.train_manifest),
            "shard_manifest": str(dcfg.shard_manifest or ""),
            "val_manifest": str(dcfg.val_manifest or ""),
            "world_size": world_size,
            "per_device_batch_size": cfg.train.batch_size,
            "gradient_accumulation_steps": cfg.train.grad_accum_steps,
            "effective_batch_size": effective_batch_size,
            "segment_seconds": dcfg.segment_seconds,
            "sample_rate": dcfg.sample_rate,
            "representation_views": cfg.loss.jepa.num_globals + cfg.loss.jepa.num_locals,
            "collapsed_dim_std_threshold": COLLAPSED_DIM_STD_THRESHOLD,
            "isotropy_epsilon": ISOTROPY_EPS,
        }
        (out_root / "config.yaml").write_text(
            yaml.safe_dump(cfg.model_dump(), sort_keys=False), encoding="utf-8"
        )
        (out_root / "run_meta.yaml").write_text(
            yaml.safe_dump(meta_extra, sort_keys=False), encoding="utf-8"
        )
        if wb is not None:
            wb.config.update({"runtime_metadata": meta_extra}, allow_val_change=True)

    online_probe = _TPUOnlineCTCProbe.from_static_corpus(
        cfg, val_corpus, is_main=is_main
    )
    # Determine probe active status identically across all 8 cores so HLO graphs match 100%.
    probe_enabled_global = (
        cfg.train.online_probe.enabled and val_corpus is not None
    )
    want_mid_probe = (
        probe_enabled_global
        and cfg.model.encoder.n_layers >= 4
        and not cfg.model.encoder.mhc.enabled
    )
    mid_layer_idx = (cfg.model.encoder.n_layers // 2 - 1) if want_mid_probe else None

    schedule_inputs = _schedule_inputs(cfg)
    step = 0
    saved_diagnostic_counters: dict[str, int] = {}
    if resume_path:
        step, saved_sched, saved_diagnostic_counters = _restore_checkpoint_tpu(
            resume_path,
            model=model,
            optimizer=optimizer,
            optimizer_dec=optimizer_dec,
            online_probe=online_probe,
            is_main=is_main,
        )
        if is_main and saved_sched is not None:
            _warn_schedule_change(saved_sched, schedule_inputs)
        if world_size > 1:
            xm.broadcast_master_param(model)
        _xla_sync(torch_xla, xm)

    completed_steps = max(
        0, step - saved_diagnostic_counters.get("amp_skipped_updates_total", 0)
    )
    lr_cpu = torch.tensor(float(schedule_inputs.lr), dtype=torch.float32)
    dec_lr_cpu = torch.tensor(float(dec_base_lr), dtype=torch.float32)
    lr_tensor = lr_cpu.to(device)
    dec_lr_tensor = dec_lr_cpu.to(device)

    def _cosine_lr(base: float, step_idx: int) -> float:
        ws = int(schedule_inputs.warmup_steps)
        ts = max(1, int(schedule_inputs.total_steps))
        mr = float(schedule_inputs.min_lr_ratio)
        if ws > 0 and step_idx < ws:
            return base * float(step_idx + 1) / float(ws)
        prog = min(1.0, max(0.0, float(step_idx - ws) / float(max(1, ts - ws))))
        return base * (mr + (1.0 - mr) * 0.5 * (1.0 + math.cos(math.pi * prog)))

    lr_cpu.fill_(_cosine_lr(schedule_inputs.lr, completed_steps))
    dec_lr_cpu.fill_(_cosine_lr(dec_base_lr, completed_steps))
    lr_tensor.copy_(lr_cpu)
    dec_lr_tensor.copy_(dec_lr_cpu)
    for pg in optimizer.param_groups:
        pg["lr"] = lr_tensor
    if optimizer_dec is not None:
        for pg in optimizer_dec.param_groups:
            pg["lr"] = dec_lr_tensor

    captured_mid: list[torch.Tensor] = []
    if want_mid_probe and mid_layer_idx is not None:
        def _capture_mid_hook(
            _mod: torch.nn.Module, _inp: Any, out: torch.Tensor
        ) -> None:
            if torch.is_grad_enabled():
                t = out.mean(dim=0) if out.dim() == 4 else out
                captured_mid[:] = [t.detach()]

        model.encoder.layers[mid_layer_idx].register_forward_hook(_capture_mid_hook)

    clean_first_global = cfg.aug.clean_first_global_view
    aug_global_cfg = cfg.aug.waveform_aug_global
    aug_local_cfg = cfg.aug.waveform_aug_local or aug_global_cfg
    wave_mask_cfg = cfg.aug.waveform_aug_local_mask
    frontend_global_mask_cfg = cfg.aug.frontend_frame_global_mask
    frontend_mask_cfg = cfg.aug.frontend_frame_local_mask
    frontend_noise_cfg = cfg.aug.frontend_frame_noise
    decoder_mask_cfg = cfg.aug.decoder_input_mask
    decoder_noise_cfg = cfg.aug.decoder_input_noise

    max_steps = cfg.train.max_steps
    grad_accum = cfg.train.grad_accum_steps
    batch_size = cfg.train.batch_size
    grad_clip = cfg.optim.grad_clip
    dec_grad_clip = (
        cfg.optim.decoder_grad_clip
        if cfg.optim.decoder_grad_clip is not None
        else grad_clip
    )

    jcfg = cfg.loss.jepa
    jepa_w = float(jcfg.weight)
    jepa_stop_grad = bool(jcfg.stop_grad_target)
    jepa_masked_only = bool(jcfg.masked_only)
    num_globals = int(jcfg.num_globals)
    num_locals = int(jcfg.num_locals)
    num_views = num_globals + num_locals
    reg_w = float(
        cfg.loss.sigreg.weight if reg_type == "sigreg" else cfg.loss.visreg.weight
    )
    sigreg_global_only = bool(cfg.loss.sigreg.global_views_only)
    visreg_mode = cfg.loss.visreg.mode
    visreg_utt_w = float(cfg.loss.visreg.utt_weight)
    visreg_cross_utt_var_w = float(cfg.loss.visreg.cross_utt_var_weight)
    visreg_temp_diff_w = float(cfg.loss.visreg.temp_diff_weight)
    visreg_temp_diff_lag = int(cfg.loss.visreg.temp_diff_lag)
    visreg_temp_diff_shape_w = float(cfg.loss.visreg.temp_diff_shape_weight)
    visreg_global_only = bool(cfg.loss.visreg.global_views_only)
    reg_scale = float(world_size)
    recon_views = cfg.loss.recon_views
    recon_log_start = cfg.loss.recon_log_start_step
    log_interval = cfg.train.log_interval_steps
    stop_check_interval = min(log_interval, 25)

    n_corpus_items = (
        len(train_corpus.texts)
        if train_corpus is not None
        else len(disk_ds)  # type: ignore[arg-type]
    )
    batches_per_epoch = max(1, n_corpus_items // (world_size * batch_size))
    total_microbatches_done = step * grad_accum
    epoch = total_microbatches_done // batches_per_epoch
    batch_cursor = (total_microbatches_done % batches_per_epoch) * batch_size
    rank_indices = _build_epoch_rank_indices(
        n_items=n_corpus_items,
        seed=cfg.run.seed,
        epoch=epoch,
        rank=rank,
        world_size=world_size,
        batch_size=batch_size,
    )

    accum_sums: dict[str, torch.Tensor] = {}
    accum_counts: dict[str, torch.Tensor] = {}
    interval_maxes: dict[str, torch.Tensor] = {}
    probe_cpu_sums: dict[str, float] = {}
    probe_cpu_counts: dict[str, int] = {}

    zero_scalar = torch.zeros((), device=device, dtype=torch.float32)
    one_scalar = torch.ones((), device=device, dtype=torch.float32)
    nonfinite_steps_interval = torch.zeros((), device=device, dtype=torch.float32)

    amp_skipped_updates_total = saved_diagnostic_counters.get(
        "amp_skipped_updates_total", 0
    )
    nonfinite_grad_total = saved_diagnostic_counters.get("nonfinite_grad_total", 0)
    max_seconds = max_hours * 3600.0 if max_hours else None

    hf_upload_executor = (
        concurrent.futures.ThreadPoolExecutor(max_workers=1)
        if (is_main and cfg.run.hf_auto_publish)
        else None
    )

    tracked_repr_modules = {name: getattr(model, name) for name in repr_module_names}
    has_mhc = any(isinstance(m, MHCWrapper) for m in model.encoder.modules())

    model.train()
    start_time = time.monotonic()
    interval_start_time = start_time
    interval_optimizer_steps = 0
    saved_this_session_at_step = -1
    stop = False

    while step < max_steps:
        if step > 0 and step % stop_check_interval == 0:
            local_stop = _shutdown or (
                max_seconds is not None and (time.monotonic() - start_time) >= max_seconds
            )
            if world_size > 1:
                stop_t = torch.tensor(
                    [1.0 if local_stop else 0.0], device=device, dtype=torch.float32
                )
                xm.all_reduce(xm.REDUCE_MAX, stop_t)
                _xla_sync(torch_xla, xm)
                stop = float(stop_t.cpu().item()) > 0.0
            else:
                stop = local_stop
            if stop:
                if is_main:
                    print(
                        f"[tpu] stopping at step {step} (shutdown or wall-clock budget) "
                        "— saving last.pt.",
                        flush=True,
                    )
                break

        will_log = (step + 1) % log_interval == 0
        run_probe_train = probe_enabled_global and (((step + 1) % 10 == 0) or will_log)

        optimizer.zero_grad(set_to_none=True)
        if optimizer_dec is not None:
            optimizer_dec.zero_grad(set_to_none=True)

        total_loss = torch.zeros((), device=device, dtype=torch.float32)
        pending_probe_microbatches: list[
            tuple[torch.Tensor, torch.Tensor | None, dict[str, Any]]
        ] = []

        for micro_idx in range(grad_accum):
            if batch_cursor + batch_size > len(rank_indices):
                epoch += 1
                batch_cursor = 0
                rank_indices = _build_epoch_rank_indices(
                    n_items=n_corpus_items,
                    seed=cfg.run.seed,
                    epoch=epoch,
                    rank=rank,
                    world_size=world_size,
                    batch_size=batch_size,
                )
            mb_indices = rank_indices[batch_cursor : batch_cursor + batch_size]
            batch_cursor += batch_size

            wav_cpu, valid_mask_cpu, batch_meta = _sample_batch_cpu(
                mb_indices,
                corpus=train_corpus,
                disk_ds=disk_ds,
                seg_samples=seg_samples,
                n_frames=n_frames_per_segment,
                samples_per_frame=samples_per_frame,
                repeat_short_clips=dcfg.repeat_short_clips,
                crop_rng=crop_rng,
            )
            wav_a = wav_cpu.to(device)
            valid_frame_mask_b = (
                valid_mask_cpu.to(device) if valid_mask_cpu is not None else None
            )
            B = batch_size
            sr = dcfg.sample_rate

            # Build waveform views in FP32 outside autocast.
            view_wavs = [
                wav_a
                if (gi == 0 and clean_first_global)
                else apply_waveform_augment(wav_a, sr, aug_global_cfg)
                for gi in range(num_globals)
            ]
            wave_masks = (
                make_span_masks(num_locals * B, n_frames_per_segment, wave_mask_cfg).to(device)
                if wave_mask_cfg.enabled
                else None
            )
            for li in range(num_locals):
                aug = apply_waveform_augment(wav_a, sr, aug_local_cfg)
                if wave_masks is not None:
                    chunk_mask = wave_masks[li * B : (li + 1) * B]
                    aug = apply_waveform_chunk_mask(aug, chunk_mask, samples_per_frame)
                view_wavs.append(aug)
            wav_cat = torch.cat(view_wavs, dim=0)

            with torch.autocast(device_type="xla", dtype=amp_dtype, enabled=use_amp):
                h0_cat = model.frontend(wav_cat)
                g = num_globals * B
                n_local = num_locals * B
                t_frames = h0_cat.size(-1)
                use_mask_token = cfg.model.encoder.use_mask_token
                enc_frame_mask: torch.Tensor | None = None
                local_masks: torch.Tensor | None = None

                if (
                    frontend_global_mask_cfg.enabled
                    or frontend_mask_cfg.enabled
                    or frontend_noise_cfg.enabled
                ):
                    global_masks = (
                        make_span_masks(g, t_frames, frontend_global_mask_cfg)
                        if frontend_global_mask_cfg.enabled
                        else None
                    )
                    local_masks = (
                        make_span_masks(n_local, t_frames, frontend_mask_cfg)
                        if frontend_mask_cfg.enabled
                        else None
                    )
                    if use_mask_token and (global_masks is not None or local_masks is not None):
                        g_m = (
                            global_masks
                            if global_masks is not None
                            else torch.zeros((g, t_frames), dtype=torch.float32)
                        )
                        l_m = (
                            local_masks
                            if local_masks is not None
                            else torch.zeros((n_local, t_frames), dtype=torch.float32)
                        )
                        enc_frame_mask = torch.cat((g_m, l_m), dim=0).to(device=device)
                    else:
                        global_h0 = h0_cat[:g]
                        local_h0 = h0_cat[g:]
                        if global_masks is not None:
                            global_h0 = apply_frame_mask(global_h0, global_masks)
                        if local_masks is not None:
                            local_h0 = apply_frame_mask(local_h0, local_masks)
                        h0_cat = torch.cat((global_h0, local_h0), dim=0)

                    if frontend_noise_cfg.enabled:
                        local_h0 = h0_cat[g:] + frontend_noise_cfg.std * torch.randn_like(
                            h0_cat[g:]
                        )
                        h0_cat = torch.cat((h0_cat[:g], local_h0), dim=0)

                if enc_frame_mask is not None:
                    z_cat = model.encoder(h0_cat, frame_mask=enc_frame_mask)
                else:
                    z_cat = model.encoder(h0_cat)

                z_mid_a = (
                    captured_mid.pop()[:B].transpose(1, 2).contiguous()
                    if captured_mid
                    else None
                )

                if model.predictor is not None:
                    if cfg.loss.jepa.target_source == "frontend":
                        p_l_cat = model.predictor(z_cat[g:])
                        p_cat = torch.cat(
                            (p_l_cat.new_zeros((g, p_l_cat.size(1), p_l_cat.size(2))), p_l_cat),
                            dim=0,
                        )
                    else:
                        p_g_cat = model.projector(z_cat[:g])
                        p_l_cat = model.predictor(z_cat[g:])
                        p_cat = torch.cat((p_g_cat, p_l_cat), dim=0)
                elif cfg.loss.jepa.target_source == "frontend":
                    p_l_cat = model.projector(z_cat[g:])
                    p_cat = torch.cat(
                        (p_l_cat.new_zeros((g, p_l_cat.size(1), p_l_cat.size(2))), p_l_cat),
                        dim=0,
                    )
                else:
                    p_cat = model.projector(z_cat)

                if cfg.loss.jepa.target_source == "frontend":
                    assert model.target_projector is not None
                    p_target = model.target_projector(h0_cat[:g])
                    p_jepa_cat = torch.cat((p_target, p_cat[g:]), dim=0)
                else:
                    p_jepa_cat = p_cat

                z_a = z_cat[:B]
                z_mask = z_cat[num_globals * B : (num_globals + 1) * B]

                if run_decoder:
                    if recon_views == "global":
                        z_dec = z_a
                        clean_targets = wav_a
                    elif recon_views == "local_first":
                        z_dec = z_mask
                        clean_targets = wav_a
                    elif recon_views == "local":
                        z_dec = z_cat[g:]
                        clean_targets = wav_a.repeat(num_locals, 1, 1)
                    elif recon_views == "global_local":
                        z_dec = torch.cat((z_a, z_mask), dim=0)
                        clean_targets = wav_a.repeat(2, 1, 1)
                    else:
                        z_dec = z_cat
                        clean_targets = wav_a.repeat(num_views, 1, 1)

                    if decoder_mask_cfg.enabled:
                        decoder_masks = make_span_masks(
                            z_dec.size(0), z_dec.size(-1), decoder_mask_cfg
                        )
                        z_dec = apply_frame_mask(z_dec, decoder_masks)
                    if decoder_noise_cfg.enabled:
                        z_dec = z_dec + decoder_noise_cfg.std * torch.randn_like(z_dec)

                    x_hat_all = model.decoder(z_dec, target_len=wav_a.size(-1))
                    x_hat = x_hat_all[:B]
                else:
                    x_hat_all = wav_a
                    x_hat = wav_a
                    clean_targets = wav_a

            # True FP32 precision boundary for JEPA/InfoNCE, SIGReg/VISReg, and recon losses.
            with torch.autocast(device_type="xla", enabled=False):
                jepa_local_mask: torch.Tensor | None = None
                if jepa_masked_only:
                    if local_masks is not None and wave_masks is not None:
                        wm = wave_masks[..., :t_frames].to(device=device, dtype=torch.float32)
                        jepa_local_mask = torch.maximum(
                            local_masks.to(device=device, dtype=torch.float32), wm
                        )
                    elif local_masks is not None:
                        jepa_local_mask = local_masks.to(device=device, dtype=torch.float32)
                    elif wave_masks is not None:
                        jepa_local_mask = wave_masks[..., :t_frames].to(
                            device=device, dtype=torch.float32
                        )
                    if jepa_local_mask is not None and valid_frame_mask_b is not None:
                        jepa_local_mask = (
                            jepa_local_mask.view(num_locals, B, t_frames)
                            * valid_frame_mask_b.unsqueeze(0)
                        ).view(n_local, t_frames)

                p_jepa_fp32 = p_jepa_cat.float()
                l_jepa = _global_local_jepa_loss(
                    p_jepa_fp32,
                    num_globals=num_globals,
                    num_locals=num_locals,
                    stop_grad_target=jepa_stop_grad,
                    masked_only=jepa_masked_only,
                    local_mask=jepa_local_mask,
                    valid_mask=valid_frame_mask_b,
                    loss_type=cfg.loss.jepa.loss_type,
                    infonce_temp=cfg.loss.jepa.infonce_temp,
                    infonce_min_neg_lag=cfg.loss.jepa.infonce_min_neg_lag,
                    infonce_masked_negatives_only=cfg.loss.jepa.infonce_masked_negatives_only,
                    sum_over_dim=cfg.loss.jepa.sum_over_dim,
                )

                p_reg_all = p_jepa_fp32
                D_lat = p_reg_all.size(1)
                if reg_type == "sigreg":
                    p_sig_src = p_reg_all[:g] if sigreg_global_only else p_reg_all
                    sig_flat = p_sig_src.permute(2, 0, 1).reshape(-1, D_lat)
                    sig_global = _xla_gather_with_grad(sig_flat, world_size, xf)
                    l_reg = reg(sig_global, step=step * grad_accum + micro_idx)
                    reg_stats: dict[str, torch.Tensor] = {"l_sig": l_reg.detach()}
                else:
                    p_vis_src = p_reg_all[:g] if visreg_global_only else p_reg_all
                    n_vis_views = num_globals if visreg_global_only else num_views
                    sig_flat = p_vis_src.permute(2, 0, 1).reshape(-1, D_lat)
                    p_bvtp = (
                        p_vis_src.view(n_vis_views, B, D_lat, -1)
                        .permute(1, 0, 3, 2)
                        .contiguous()
                    )
                    p_global_bvtp = _xla_gather_with_grad(p_bvtp, world_size, xf)
                    b_global = p_global_bvtp.size(0)
                    t_steps = p_global_bvtp.size(2)
                    if visreg_mode == "per_timestep":
                        vis_frame_pop = p_global_bvtp.permute(1, 2, 0, 3).reshape(
                            n_vis_views * t_steps, b_global, D_lat
                        )
                    else:
                        vis_frame_pop = p_global_bvtp.reshape(1, -1, D_lat)
                    assert isinstance(reg, VISReg)
                    l_reg_frame, visreg_stats = reg.forward_with_terms(vis_frame_pop)
                    l_reg = l_reg_frame
                    reg_stats = {
                        "l_vis": l_reg_frame.detach(),
                        "visreg/frame_loss": l_reg_frame.detach(),
                        **visreg_stats,
                    }
                    if visreg_cross_utt_var_w > 0.0 and b_global >= 2:
                        std_b = (
                            p_global_bvtp.float().var(dim=0, unbiased=False) + 1.0e-6
                        ).sqrt()
                        l_cross_utt_var = F.relu(1.0 - std_b).pow(2).mean()
                        l_reg = l_reg + visreg_cross_utt_var_w * l_cross_utt_var
                        reg_stats["visreg/cross_utt_var_loss"] = l_cross_utt_var.detach()
                        reg_stats["l_vis"] = l_reg.detach()
                    if visreg_utt_w > 0.0:
                        vis_utt_pop = p_global_bvtp.mean(dim=2).permute(1, 0, 2).contiguous()
                        utt_center, _, utt_shape = reg.terms(vis_utt_pop)
                        l_reg_utt = utt_center + utt_shape
                        l_reg = l_reg + visreg_utt_w * l_reg_utt
                        reg_stats["visreg/utt_loss"] = l_reg_utt.detach()
                        reg_stats["l_vis"] = l_reg.detach()
                    if visreg_temp_diff_w > 0.0 and t_steps > 1:
                        lag = min(visreg_temp_diff_lag, t_steps - 1)
                        p_diff = p_global_bvtp[:, :, lag:, :] - p_global_bvtp[:, :, :-lag, :]
                        if visreg_mode == "per_timestep":
                            vis_diff_pop = p_diff.permute(1, 2, 0, 3).reshape(
                                n_vis_views * (t_steps - lag), b_global, D_lat
                            )
                        else:
                            vis_diff_pop = p_diff.reshape(1, -1, D_lat)
                        diff_center, diff_scale, diff_shape = reg.terms(vis_diff_pop)
                        l_reg_diff = (
                            diff_scale
                            + visreg_temp_diff_shape_w * diff_shape
                            + diff_center
                        )
                        l_reg = l_reg + visreg_temp_diff_w * l_reg_diff
                        reg_stats["visreg/temp_diff_loss"] = l_reg_diff.detach()
                        reg_stats["l_vis"] = l_reg.detach()

                if run_decoder and recon_fn is not None:
                    l_recon_ps, recon_stats_ps = recon_fn(
                        x_hat_all.float(), clean_targets.float(), return_per_sample=True
                    )
                    l_recon = l_recon_ps.mean()
                    recon_stats = {k: v.mean().detach() for k, v in recon_stats_ps.items()}
                    l_wav = (x_hat_all.float() - clean_targets.float()).abs().mean()
                else:
                    l_recon = zero_scalar
                    l_wav = zero_scalar
                    recon_stats = {}

                loss = (
                    recon_w * l_recon
                    + wav_l1_w * l_wav
                    + jepa_w * l_jepa
                    + reg_w * reg_scale * l_reg
                    + 0.0 * p_jepa_fp32.sum()
                ) / float(grad_accum)

                reported_loss = (
                    recon_w * l_recon.detach()
                    + wav_l1_w * l_wav.detach()
                    + jepa_w * l_jepa.detach()
                    + reg_w * l_reg.detach()
                ) / float(grad_accum)

            loss.backward()
            total_loss = total_loss + reported_loss

            if run_probe_train:
                pending_probe_microbatches.append(
                    (
                        z_a.detach(),
                        z_mid_a.detach() if z_mid_a is not None else None,
                        batch_meta,
                    )
                )

            with torch.no_grad():
                z_a32 = z_a.detach().float()
                z_m32 = z_mask.detach().float()
                z_a_rms = z_a32.square().mean().sqrt()
                z_diff_rms = (z_a32 - z_m32).square().mean().sqrt()
                z_to_norm_ratio = z_diff_rms / z_a_rms.clamp_min(1.0e-6)
                wav32 = wav_a.detach().float()
                output32 = x_hat_all.detach().float()
                xhat32 = x_hat.detach().float()
                input_rms = wav32.square().mean().sqrt()
                decoder_output_rms = output32.square().mean().sqrt()
                recon_rms_ratio = xhat32.square().mean().sqrt() / input_rms.clamp_min(1.0e-6)
                decoder_tanh_saturation_frac = (
                    output32.abs() >= _TANH_SATURATION_ABS
                ).to(torch.float32).mean()
                ref_zm = wav32 - wav32.mean(dim=-1, keepdim=True)
                est_zm = xhat32 - xhat32.mean(dim=-1, keepdim=True)
                ref_energy = ref_zm.square().sum(dim=-1, keepdim=True).clamp_min(1.0e-8)
                proj = ((est_zm * ref_zm).sum(dim=-1, keepdim=True) / ref_energy) * ref_zm
                sig_energy = proj.square().sum(dim=-1).clamp_min(1.0e-8)
                noise_energy = (est_zm - proj).square().sum(dim=-1).clamp_min(1.0e-8)
                recon_sisdr_db = (10.0 * torch.log10(sig_energy / noise_energy)).mean()

                mb_step_stats: dict[str, torch.Tensor] = {
                    ("l_stft" if recon_type == "stft" else "l_mel"): l_recon.detach(),
                    "l_wav": l_wav.detach(),
                    "recon/sisdr_db": recon_sisdr_db,
                    "l_jepa": l_jepa.detach(),
                    "z_diff_rms": z_diff_rms,
                    "z_to_norm_ratio": z_to_norm_ratio,
                    "input_rms": input_rms,
                    "decoder_output_rms": decoder_output_rms,
                    "recon/rms_ratio": recon_rms_ratio,
                    "decoder_tanh_saturation_frac": decoder_tanh_saturation_frac,
                    "objective/recon_raw": l_recon.detach(),
                    "objective/recon_weighted": (recon_w * l_recon + wav_l1_w * l_wav).detach(),
                    "objective/wav_l1_weighted": (wav_l1_w * l_wav).detach(),
                    "objective/jepa_raw": l_jepa.detach(),
                    "objective/jepa_weighted": (jepa_w * l_jepa).detach(),
                    "objective/reg_raw": l_reg.detach(),
                    "objective/reg_weighted": (reg_w * l_reg).detach(),
                }
                if run_decoder and recon_type == "mel":
                    mb_step_stats.update({k: v.detach() for k, v in recon_stats.items()})
                if run_decoder and step >= recon_log_start:
                    if recon_type == "mel" and stft_fn is not None:
                        _, stft_ps = stft_fn(
                            x_hat.float(), wav_a.float(), return_per_sample=True
                        )
                        stft_stats = {k: v.mean().detach() for k, v in stft_ps.items()}
                    else:
                        stft_stats = recon_stats
                    mb_step_stats.update({k: v.detach() for k, v in stft_stats.items()})
                mb_step_stats.update({k: v.detach() for k, v in reg_stats.items()})

                for k, v in mb_step_stats.items():
                    vf = v.detach().float()
                    accum_sums[k] = accum_sums.get(k, zero_scalar) + vf
                    accum_counts[k] = accum_counts.get(k, zero_scalar) + one_scalar

                mb_max_stats = {
                    "input_rms_max": input_rms,
                    "input_peak": wav32.abs().amax(),
                    "decoder_output_rms_max": decoder_output_rms,
                    "decoder_output_peak": output32.abs().amax(),
                    "decoder_tanh_saturation_frac_max": decoder_tanh_saturation_frac,
                }
                for k, v in mb_max_stats.items():
                    vf = v.detach().float()
                    prev = interval_maxes.get(k)
                    interval_maxes[k] = vf if prev is None else torch.maximum(prev, vf)

        # ---- Cross-core gradient reduction, zero-sync norm/clip, optimizer step ----
        grads = [p.grad for p in active_params if p.grad is not None]
        if world_size > 1 and grads:
            xm.all_reduce(xm.REDUCE_SUM, grads, scale=1.0 / float(world_size))

        with torch.no_grad():
            accum_sums["loss"] = accum_sums.get("loss", zero_scalar) + total_loss.detach()
            accum_counts["loss"] = accum_counts.get("loss", zero_scalar) + one_scalar
            accum_sums["objective/total"] = (
                accum_sums.get("objective/total", zero_scalar) + total_loss.detach()
            )
            accum_counts["objective/total"] = (
                accum_counts.get("objective/total", zero_scalar) + one_scalar
            )

            module_grad_norms = {
                name: module_grad_norm(mod) for name, mod in tracked_repr_modules.items()
            }
            module_grad_norms["decoder"] = (
                module_grad_norm(model.decoder) if run_decoder else zero_scalar
            )
            repr_grad_norm = (
                torch.stack([module_grad_norms[n] for n in repr_module_names])
                .square()
                .sum()
                .sqrt()
            )
            decoder_grad_norm = module_grad_norms["decoder"]
            total_grad_norm = (
                (repr_grad_norm.square() + decoder_grad_norm.square()).sqrt()
                if run_decoder
                else repr_grad_norm
            )
            is_finite_t = torch.isfinite(total_grad_norm)
            finite_f = is_finite_t.to(torch.float32)
            nonfinite_steps_interval = nonfinite_steps_interval + (one_scalar - finite_f)

            if optimizer_dec is not None:
                repr_clip_t = (
                    ((repr_grad_norm > float(grad_clip)) & is_finite_t).to(torch.float32)
                    if (grad_clip and grad_clip > 0)
                    else zero_scalar
                )
                dec_clip_t = (
                    ((decoder_grad_norm > float(dec_grad_clip)) & is_finite_t).to(torch.float32)
                    if (run_decoder and dec_grad_clip and dec_grad_clip > 0)
                    else zero_scalar
                )
                clip_t = torch.maximum(repr_clip_t, dec_clip_t)
            else:
                repr_clip_t = (
                    ((total_grad_norm > float(grad_clip)) & is_finite_t).to(torch.float32)
                    if (grad_clip and grad_clip > 0)
                    else zero_scalar
                )
                dec_clip_t = repr_clip_t if run_decoder else zero_scalar
                clip_t = repr_clip_t

            def _record_grad_norm_xla(
                sum_key: str, max_key: str, norm_t: torch.Tensor
            ) -> None:
                valid = is_finite_t & torch.isfinite(norm_t)
                safe_v = torch.where(valid, norm_t.detach().float(), zero_scalar)
                inc_c = valid.to(torch.float32)
                accum_sums[sum_key] = accum_sums.get(sum_key, zero_scalar) + safe_v
                accum_counts[sum_key] = accum_counts.get(sum_key, zero_scalar) + inc_c
                prev_m = interval_maxes.get(max_key, zero_scalar)
                interval_maxes[max_key] = torch.maximum(prev_m, safe_v)

            _record_grad_norm_xla("decoder_grad_norm", "decoder_grad_norm_max", decoder_grad_norm)
            for mod_name, norm_t in module_grad_norms.items():
                key = f"optim/{mod_name}_grad_norm_preclip"
                _record_grad_norm_xla(key, f"{key}_max", norm_t)
            _record_grad_norm_xla(
                "optim/total_grad_norm_preclip",
                "optim/total_grad_norm_preclip_max",
                total_grad_norm,
            )
            for key, t_val in (
                ("optim/clip_fraction", clip_t),
                ("optim/repr_clip_fraction", repr_clip_t),
                ("optim/decoder_clip_fraction", dec_clip_t),
                ("amp/skipped_update_fraction", zero_scalar),
            ):
                accum_sums[key] = accum_sums.get(key, zero_scalar) + t_val
                accum_counts[key] = accum_counts.get(key, zero_scalar) + one_scalar

            module_before_step = (
                {
                    name: snapshot_trainable_parameters(mod)
                    for name, mod in tracked_repr_modules.items()
                }
                if will_log
                else None
            )
            dec_before_step = (
                snapshot_trainable_parameters(model.decoder)
                if (will_log and run_decoder)
                else None
            )
            mhc_snap = (
                _snapshot_mhc_tensors(model.encoder) if (will_log and has_mhc) else []
            )

        if optimizer_dec is not None:
            if grad_clip and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(repr_params, grad_clip)
            if run_decoder and dec_grad_clip and dec_grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(dec_params, dec_grad_clip)
        elif grad_clip and grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(active_params, grad_clip)

        lr_used = _cosine_lr(schedule_inputs.lr, step)
        dec_lr_used = _cosine_lr(dec_base_lr, step) if (optimizer_dec is not None and run_decoder) else (lr_used if run_decoder else 0.0)
        lr_cpu.fill_(lr_used)
        lr_tensor.copy_(lr_cpu)
        if optimizer_dec is not None and run_decoder:
            dec_lr_cpu.fill_(dec_lr_used)
            dec_lr_tensor.copy_(dec_lr_cpu)

        optimizer.step()
        if optimizer_dec is not None and run_decoder:
            optimizer_dec.step()

        module_update_norms: dict[str, torch.Tensor] | None = None
        if module_before_step is not None:
            with torch.no_grad():
                module_update_norms = {
                    name: module_update_norm(mod, module_before_step[name])
                    for name, mod in tracked_repr_modules.items()
                }
                module_update_norms["decoder"] = (
                    module_update_norm(model.decoder, dec_before_step)
                    if (run_decoder and dec_before_step is not None)
                    else zero_scalar
                )

        step += 1
        interval_optimizer_steps += 1

        # Flush the entire forward + backward + all_reduce + clip + AdamW step graph!
        _xla_sync(torch_xla, xm)

        # ---- Detached CPU Online CTC Probe (every 10 steps on master CPU) ----
        if run_probe_train:
            if is_main and online_probe is not None:
                online_probe.zero_grad()
                for z_a_xla, z_mid_xla, mb_meta in pending_probe_microbatches:
                    z_a_cpu = z_a_xla.float().cpu()
                    z_mid_cpu = z_mid_xla.float().cpu() if z_mid_xla is not None else None
                    probe_loss = online_probe.backward_microbatch(
                        z_a_cpu,
                        mb_meta,
                        seg_samples=seg_samples,
                        samples_per_frame=samples_per_frame,
                        grad_accum=grad_accum,
                        z_mid=z_mid_cpu,
                    )
                    if probe_loss is not None:
                        probe_cpu_sums["probe/online_ctc_loss"] = (
                            probe_cpu_sums.get("probe/online_ctc_loss", 0.0)
                            + float(probe_loss.item())
                        )
                        probe_cpu_counts["probe/online_ctc_loss"] = (
                            probe_cpu_counts.get("probe/online_ctc_loss", 0) + 1
                        )
                    if online_probe.last_mid_loss is not None:
                        probe_cpu_sums["probe/mid_online_ctc_loss"] = (
                            probe_cpu_sums.get("probe/mid_online_ctc_loss", 0.0)
                            + float(online_probe.last_mid_loss.item())
                        )
                        probe_cpu_counts["probe/mid_online_ctc_loss"] = (
                            probe_cpu_counts.get("probe/mid_online_ctc_loss", 0) + 1
                        )
                online_probe.step(distributed=False)
            pending_probe_microbatches.clear()

        # ---- Similarity & Held-Out Static-Batch CTC Probe Eval ----
        if step % cfg.train.probe_interval_steps == 0:
            model.eval()
            val_xla_latents: list[tuple[torch.Tensor, torch.Tensor | None]] = []
            with torch.no_grad(), torch.autocast(
                device_type="xla", dtype=amp_dtype, enabled=use_amp
            ):
                z_clean = model.encoder(model.frontend(wav_a)).float()
                z_aug = model.encoder(
                    model.frontend(
                        apply_waveform_augment(wav_a, dcfg.sample_rate, aug_global_cfg)
                    )
                ).float()
                z_clean_g = _xla_all_gather_no_grad(z_clean, world_size, xm)
                z_aug_g = _xla_all_gather_no_grad(z_aug, world_size, xm)

                if probe_enabled_global and val_corpus is not None:
                    for xb_cpu in val_corpus.padded_batches:
                        xb = xb_cpu.to(device)
                        h0_v = model.frontend(xb)
                        if want_mid_probe and mid_layer_idx is not None:
                            z_v, all_layers_v = model.encoder(h0_v, return_all_layers=True)
                            z_mid_v: torch.Tensor | None = all_layers_v[mid_layer_idx].float()
                        else:
                            z_v = model.encoder(h0_v)
                            z_mid_v = None
                        val_xla_latents.append((z_v.float(), z_mid_v))
            _xla_sync(torch_xla, xm)

            if is_main:
                z_clean_cpu = z_clean_g.cpu()
                z_aug_cpu = z_aug_g.cpu()
                pos_frame = (z_clean_cpu - z_aug_cpu).pow(2).mean()
                neg_frame = (z_clean_cpu - z_aug_cpu.roll(1, dims=0)).pow(2).mean()
                zc_utt = z_clean_cpu.mean(dim=2)
                za_utt = z_aug_cpu.mean(dim=2)
                pos_utt = (zc_utt - za_utt).pow(2).mean()
                neg_utt = (zc_utt - za_utt.roll(1, dims=0)).pow(2).mean()
                probe_row: dict[str, Any] = {
                    "step": step,
                    "sim/pos_frame_mse": pos_frame.item(),
                    "sim/neg_frame_mse": neg_frame.item(),
                    "sim/frame_contrast": (neg_frame / pos_frame.clamp_min(1.0e-8)).item(),
                    "sim/pos_utt_mse": pos_utt.item(),
                    "sim/neg_utt_mse": neg_utt.item(),
                    "sim/utt_contrast": (neg_utt / pos_utt.clamp_min(1.0e-8)).item(),
                }
                if (
                    online_probe is not None
                    and val_corpus is not None
                    and val_xla_latents
                ):
                    z_batches_cpu = [
                        (zv.cpu(), zmv.cpu() if zmv is not None else None)
                        for zv, zmv in val_xla_latents
                    ]
                    probe_row.update(
                        online_probe.evaluate_precomputed_cpu(
                            z_batches_cpu=z_batches_cpu,
                            val_corpus=val_corpus,
                            samples_per_frame=samples_per_frame,
                        )
                    )
                assert jsonl is not None
                jsonl.log(probe_row)
                if wb is not None:
                    wb.log(probe_row, step=step)
                val_cer_str = (
                    f" | val_cer={probe_row['probe/val_cer']:.4f}"
                    if "probe/val_cer" in probe_row
                    else ""
                )
                mid_cer_str = (
                    f" | mid_val_cer={probe_row['probe/mid_val_cer']:.4f}"
                    if "probe/mid_val_cer" in probe_row
                    else ""
                )
                print(
                    f"[probe] step={step}/{max_steps}{val_cer_str}{mid_cer_str} | "
                    f"frame_contrast={probe_row['sim/frame_contrast']:.2f}",
                    flush=True,
                )
            val_xla_latents.clear()
            model.train()

        # ---- Training Log Boundary (single vector reduction + covariance diagnostics) ----
        if step % log_interval == 0:
            sum_keys = sorted(accum_sums.keys())
            max_keys = sorted(interval_maxes.keys())
            sum_vec = torch.stack([accum_sums[k] for k in sum_keys])
            cnt_vec = torch.stack([accum_counts[k] for k in sum_keys])
            max_vec = torch.stack([interval_maxes[k] for k in max_keys])
            nf_t = nonfinite_steps_interval.clone()

            if world_size > 1:
                xm.all_reduce(xm.REDUCE_SUM, sum_vec)
                xm.all_reduce(xm.REDUCE_SUM, cnt_vec)
                xm.all_reduce(xm.REDUCE_MAX, max_vec)
                xm.all_reduce(xm.REDUCE_MAX, nf_t)

            accum_sums.clear()
            accum_counts.clear()
            interval_maxes.clear()
            nonfinite_steps_interval = torch.zeros((), device=device, dtype=torch.float32)

            model.eval()
            with torch.no_grad(), torch.autocast(
                device_type="xla", dtype=amp_dtype, enabled=use_amp
            ):
                z_diag = model.encoder(model.frontend(wav_a)).float()
                z32 = _xla_all_gather_no_grad(z_diag, world_size, xm)
                p32 = _xla_all_gather_no_grad(sig_flat.detach().float(), world_size, xm)
                p_utt = _xla_all_gather_no_grad(
                    p_reg_all[:B].detach().float().mean(dim=2), world_size, xm
                )
                p_g0_btp = _xla_all_gather_no_grad(
                    p_reg_all[:B].detach().float().permute(0, 2, 1).contiguous(),
                    world_size,
                    xm,
                )
            _xla_sync(torch_xla, xm)
            model.train()

            nonfinite_grad_total += int(round(float(nf_t.cpu().item())))

            if is_main:
                assert module_update_norms is not None
                sum_cpu = sum_vec.cpu()
                cnt_cpu = cnt_vec.cpu().clamp_min(1.0)
                max_cpu = max_vec.cpu()
                avg_vals = (sum_cpu / cnt_cpu).tolist()
                max_vals = max_cpu.tolist()

                log_stats: dict[str, Any] = {
                    k: float(v) for k, v in zip(sum_keys, avg_vals)
                }
                log_stats.update({k: float(v) for k, v in zip(max_keys, max_vals)})
                for pk, pv in probe_cpu_sums.items():
                    pc = probe_cpu_counts.get(pk, 0)
                    if pc > 0:
                        log_stats[pk] = pv / float(pc)
                probe_cpu_sums.clear()
                probe_cpu_counts.clear()

                z32_cpu = z32.cpu()
                p32_cpu = p32.cpu()
                p_utt_cpu = p_utt.cpu()
                p_g0_cpu = p_g0_btp.cpu()
                upd_norms_cpu = {k: float(v.cpu().item()) for k, v in module_update_norms.items()}
                clip_applied_val = float(clip_t.cpu().item())
                finite_grad_val = float(finite_f.cpu().item())
                mhc_boundary_stats = _compute_mhc_diagnostics_from_cpu_snap(mhc_snap)

                with torch.no_grad():
                    z_frames = z32_cpu.permute(0, 2, 1).reshape(-1, z32_cpu.size(1))
                    z_res = (
                        (z32_cpu - z32_cpu.mean(dim=2, keepdim=True))
                        .permute(0, 2, 1)
                        .reshape(-1, z32_cpu.size(1))
                    )
                    log_stats["z_rank"] = _participation_ratio(z_frames).item()
                    log_stats["z_rank_utt"] = _participation_ratio(z32_cpu.mean(dim=2)).item()
                    log_stats["z_rank_res"] = _participation_ratio(z_res).item()
                    log_stats["p_rank_utt"] = _participation_ratio(p_utt_cpu).item()
                    if p_g0_cpu.size(0) >= 2 and p_g0_cpu.size(1) > 0:
                        log_stats["p_rank_per_t"] = (
                            torch.stack(
                                [
                                    _participation_ratio(p_g0_cpu[:, t, :])
                                    for t in range(p_g0_cpu.size(1))
                                ]
                            )
                            .mean()
                            .item()
                        )
                    if p_g0_cpu.size(1) >= 2:
                        p_res = (
                            p_g0_cpu - p_g0_cpu.mean(dim=1, keepdim=True)
                        ).reshape(-1, p_g0_cpu.size(2))
                        log_stats["p_rank_res"] = _participation_ratio(p_res).item()
                    if z32_cpu.size(2) > 3:
                        log_stats["latent/z/lag3_corr"] = _lag_autocorr(
                            z32_cpu.permute(0, 2, 1), lag=3
                        )
                    if p_g0_cpu.size(1) > 3:
                        log_stats["projector/p/lag3_corr"] = _lag_autocorr(
                            p_g0_cpu, lag=3
                        )
                    log_stats.update(
                        representation_distribution_stats(z_frames, prefix="latent/z")
                    )
                    log_stats.update(
                        representation_distribution_stats(p32_cpu, prefix="projector/p")
                    )
                    log_stats.update(mhc_boundary_stats)

                interval_end_time = time.monotonic()
                interval_seconds = max(interval_end_time - interval_start_time, 1.0e-12)
                effective_batch_size = batch_size * grad_accum * world_size
                audio_samples_in_interval = (
                    interval_optimizer_steps * effective_batch_size * seg_samples
                )
                steps_per_sec = interval_optimizer_steps / interval_seconds
                hours_processed = (
                    step * effective_batch_size * dcfg.segment_seconds / 3600.0
                )

                log_stats.update(
                    {
                        "optim/decoder_lr": dec_lr_used,
                        "optim/clip_applied": clip_applied_val,
                        "optim/finite_grad": finite_grad_val,
                        "optim/nonfinite_grad_total": nonfinite_grad_total,
                        "amp/scale": 1.0,
                        "amp/skipped_updates_total": amp_skipped_updates_total,
                        "runtime/elapsed_wall_seconds": interval_end_time - start_time,
                        "throughput/optimizer_steps_per_second": steps_per_sec,
                        "throughput/audio_samples_per_second": (
                            audio_samples_in_interval / interval_seconds
                        ),
                        "resource/source_audio_hours_processed": hours_processed,
                    }
                )
                if hasattr(xm, "get_memory_info"):
                    try:
                        mem_info = xm.get_memory_info(device)
                        if isinstance(mem_info, dict):
                            for mk, mv in mem_info.items():
                                if isinstance(mv, (int, float)):
                                    log_stats[f"resource/xla_{mk}"] = mv
                    except Exception:
                        pass
                if met is not None and hasattr(met, "metric_data"):
                    try:
                        uc = met.metric_data("UncachedCompile")
                        if uc is not None:
                            log_stats["xla/uncached_compiles"] = int(uc[0])
                    except Exception:
                        pass

                for mod_name, upd_val in upd_norms_cpu.items():
                    log_stats[f"optim/{mod_name}_update_norm"] = upd_val

                row: dict[str, Any] = {
                    "step": step,
                    "lr": lr_used,
                    "decoder_update_norm": upd_norms_cpu["decoder"],
                    **log_stats,
                }
                assert jsonl is not None
                jsonl.log(row)
                if wb is not None:
                    wb.log(row, step=step)

                ctc_str = (
                    f" | ctc={log_stats['probe/online_ctc_loss']:.3f}"
                    if "probe/online_ctc_loss" in log_stats
                    else ""
                )
                uc_str = (
                    f" | compiles={log_stats['xla/uncached_compiles']}"
                    if "xla/uncached_compiles" in log_stats
                    else ""
                )
                print(
                    f"[tpu] step={step:5d}/{max_steps} | loss={log_stats['loss']:.4f} | "
                    f"jepa={log_stats['l_jepa']:.4f} | reg={log_stats['objective/reg_raw']:.4f}"
                    f"{ctc_str} | z_rank={log_stats['z_rank']:.1f} | "
                    f"lag3={log_stats.get('latent/z/lag3_corr', 0.0):.3f} | "
                    f"gnorm={log_stats['optim/total_grad_norm_preclip']:.2f} | "
                    f"{steps_per_sec:.2f} step/s ({hours_processed:.1f}h){uc_str}",
                    flush=True,
                )
                interval_start_time = interval_end_time
            interval_optimizer_steps = 0

        # ---- Periodic Checkpointing & Background HF Hub Auto-Publish ----
        if step % cfg.train.save_interval_steps == 0:
            step_ckpt = ckpt_dir / f"step_{step:06d}.pt"
            _save_checkpoint_tpu(
                step_ckpt,
                xm=xm,
                is_main=is_main,
                step=step,
                model=model,
                optimizer=optimizer,
                optimizer_dec=optimizer_dec,
                cfg=cfg,
                online_probe=online_probe,
                diagnostic_counters={
                    "amp_skipped_updates_total": amp_skipped_updates_total,
                    "nonfinite_grad_total": nonfinite_grad_total,
                },
            )
            if is_main:
                shutil.copyfile(step_ckpt, ckpt_dir / "last.pt")
                if hf_upload_executor is not None:
                    staged_upload = ckpt_dir / "last_upload.pt"

                    def _bg_publish(
                        src_ckpt: pathlib.Path = step_ckpt,
                        dst_ckpt: pathlib.Path = staged_upload,
                        s: int = step,
                    ) -> None:
                        shutil.copyfile(src_ckpt, dst_ckpt)
                        _maybe_publish_hf(
                            cfg,
                            dst_ckpt,
                            s,
                            config_name=config_arg,
                            run_id=run_id,
                        )

                    hf_upload_executor.submit(_bg_publish)
            saved_this_session_at_step = step
            xm.rendezvous(f"post_save_{step}")

    already_saved_final = (
        step > 0 and saved_this_session_at_step == step and not stop
    )
    if not already_saved_final:
        _save_checkpoint_tpu(
            ckpt_dir / "last.pt",
            xm=xm,
            is_main=is_main,
            step=step,
            model=model,
            optimizer=optimizer,
            optimizer_dec=optimizer_dec,
            cfg=cfg,
            online_probe=online_probe,
            diagnostic_counters={
                "amp_skipped_updates_total": amp_skipped_updates_total,
                "nonfinite_grad_total": nonfinite_grad_total,
            },
        )
        if is_main:
            _maybe_publish_hf(
                cfg,
                ckpt_dir / "last.pt",
                step,
                config_name=config_arg,
                run_id=run_id,
            )

    if hf_upload_executor is not None:
        hf_upload_executor.shutdown(wait=True)

    xm.rendezvous("training_complete")
    if is_main and wb is not None:
        wb.finish()


def main() -> None:
    sys.stdout.reconfigure(line_buffering=True)  # type: ignore[attr-defined]
    args = _parse_args()
    cfg = apply_overrides(load_config(args.config), args.overrides)

    if cfg.loss.adv.enabled:
        raise ValueError(
            "train_tpu.py is for Stage-1 SSL / non-GAN training; disable loss.adv.enabled"
        )
    if cfg.data.backend != "files":
        raise ValueError(
            f"train_tpu.py requires data.backend='files'; got {cfg.data.backend!r}"
        )

    os.environ.setdefault("PJRT_DEVICE", "TPU")

    tmp_base = "/kaggle/tmp" if pathlib.Path("/kaggle/tmp").is_dir() else None
    preload_dir = pathlib.Path(tempfile.mkdtemp(prefix="clae_tpu_preload_", dir=tmp_base))
    try:
        # Pre-decode audio in the parent process into a memory-mapped PCM16 cache on
        # tmpfs/local scratch so xmp.spawn(..., start_method="spawn") stays 100% PJRT
        # fork-safe while all 8 TPU workers share the exact same OS page-cache pages.
        dcfg = cfg.data
        train_ds = AudioDataset(
            DatasetConfig(
                manifest=dcfg.train_manifest,
                sample_rate=dcfg.sample_rate,
                segment_seconds=dcfg.segment_seconds,
                random_crop=True,
                repeat_short_clips=dcfg.repeat_short_clips,
                min_duration_seconds=dcfg.min_duration_seconds,
                max_hours=dcfg.max_hours,
            )
        )
        if args.no_preload_ram:
            print(
                f"[tpu-preload] --no_preload_ram set; {len(train_ds):,} manifest clips will stream from disk.",
                flush=True,
            )
        else:
            _preload_train_corpus_in_ram(
                train_ds,
                sample_rate=dcfg.sample_rate,
                min_duration_seconds=dcfg.min_duration_seconds,
                mmap_dir=preload_dir,
                max_workers=16,
            )
        del train_ds

        val_corpus = _prepare_static_val_corpus(cfg)
        if val_corpus is not None:
            torch.save(val_corpus, preload_dir / "val_corpus.pt")
        del val_corpus

        run_id = cfg.run.run_id or _now_run_id()
        flags: dict[str, Any] = {
            "cfg_dict": cfg.model_dump(),
            "config_arg": args.config,
            "resume_path": args.resume,
            "max_hours": args.max_hours,
            "run_id": run_id,
            "preload_dir": str(preload_dir),
            "no_preload_ram": bool(args.no_preload_ram),
        }

        import torch_xla.distributed.xla_multiprocessing as xmp

        xmp.spawn(
            _tpu_worker,
            args=(flags,),
            nprocs=args.nprocs,
            start_method="spawn",
        )
    finally:
        shutil.rmtree(preload_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
