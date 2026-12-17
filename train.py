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
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import yaml
from dotenv import load_dotenv

# Direct training commands automatically read local secrets/config. Shell
# exports still win, which is important on managed training platforms.
load_dotenv(pathlib.Path(__file__).resolve().parent / ".env", override=False)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.distributed as dist
import torch.nn.functional as F

from data_loading import (
    apply_frame_mask,
    apply_waveform_augment,
    apply_waveform_chunk_mask,
    make_span_masks,
)
from data_loading import (
    AudioDataset,
    DatasetConfig,
    PackedTarDataset,
    collate_fixed,
    packed_worker_init,
)
from losses import (
    MelLoss,
    MultiResSTFTLoss,
    ReconSpectrogram,
    discriminator_loss,
    feature_matching_loss,
    generator_adv_loss,
)
from models.autoencoder import Autoencoder
from models.discriminator import MultiPeriodDiscriminator
from models.sigreg import SIGReg
from models.visreg import VISReg
from config import apply_overrides, load_config
from schema import Config
from training_diagnostics import (
    COLLAPSED_DIM_STD_THRESHOLD,
    ISOTROPY_EPS,
    mhc_diagnostics,
    module_grad_norm,
    module_update_norm,
    parameters_have_finite_grads,
    representation_distribution_stats,
    snapshot_trainable_parameters,
)


@dataclass(frozen=True)
class _ScheduleInputs:
    lr: float
    warmup_steps: int
    total_steps: int
    min_lr_ratio: float


_TANH_SATURATION_ABS = 0.99


def _schedule_inputs(cfg: Config) -> _ScheduleInputs:
    scheduler = cfg.optim.scheduler
    return _ScheduleInputs(
        lr=cfg.optim.lr,
        warmup_steps=scheduler.warmup_steps,
        total_steps=scheduler.total_steps or cfg.train.max_steps,
        min_lr_ratio=scheduler.min_lr_ratio,
    )


def _checkpoint_schedule_inputs(state: dict[str, Any]) -> _ScheduleInputs | None:
    try:
        cfg = state["cfg"]
        optim = cfg["optim"]
        scheduler = optim["scheduler"]
        total_steps = scheduler["total_steps"] or cfg["train"]["max_steps"]
        return _ScheduleInputs(
            lr=float(optim["lr"]),
            warmup_steps=int(scheduler["warmup_steps"]),
            total_steps=int(total_steps),
            min_lr_ratio=float(scheduler["min_lr_ratio"]),
        )
    except (KeyError, TypeError, ValueError):
        return None


def _warn_schedule_change(saved: _ScheduleInputs, current: _ScheduleInputs) -> None:
    labels = {
        "lr": "optim.lr",
        "warmup_steps": "optim.scheduler.warmup_steps",
        "total_steps": "effective total_steps",
        "min_lr_ratio": "optim.scheduler.min_lr_ratio",
    }
    changes = [
        f"{labels[name]}: checkpoint={getattr(saved, name)}, current={getattr(current, name)}"
        for name in labels
        if getattr(saved, name) != getattr(current, name)
    ]
    if changes:
        print(
            "[train] WARNING: LR schedule inputs changed on resume; using the current "
            f"schedule ({'; '.join(changes)}).",
            flush=True,
        )


def _now_run_id() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _unwrap(module: torch.nn.Module) -> torch.nn.Module:
    """Return the underlying module if DDP-wrapped, else the module itself."""
    if isinstance(module, torch.nn.parallel.DistributedDataParallel):
        return module.module
    return module


def _clean_state_dict(model: torch.nn.Module) -> dict[str, Any]:
    """state_dict with any DDP ``module.`` prefix stripped, so checkpoints written
    under DDP are byte-compatible with single-GPU ones (and resume either way)."""
    return {k.replace(".module.", ".", 1): v for k, v in model.state_dict().items()}


def _gather_with_grad(x: torch.Tensor, world_size: int, rank: int) -> torch.Tensor:
    """All-gather ``x`` (N_local, D) across ranks into (N_global, D).

    Other ranks' rows are gathered as constants; the local rank's slot keeps its
    autograd graph, so backward delivers gradients only to the local samples. The
    caller compensates DDP's 1/world_size gradient averaging by scaling the loss
    term by world_size, recovering the single-GPU full-batch gradient. No-op when
    world_size == 1.
    """
    if world_size == 1:
        return x
    xc = x.contiguous()
    gathered = [torch.empty_like(xc) for _ in range(world_size)]
    dist.all_gather(gathered, xc)
    gathered[rank] = x  # restore autograd on the local slot
    return torch.cat(gathered, dim=0)


class JsonlLogger:
    def __init__(self, path: str):
        self.path = pathlib.Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, row: dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")


def maybe_init_wandb(cfg: Config, run_id: str, run_dir: str, resume: bool = False):
    wb = cfg.run.wandb
    if not wb.enabled:
        return None
    import wandb
    return wandb.init(
        project=wb.project,
        name=wb.name or run_id,
        id=run_id,
        resume="allow",
        dir=run_dir,
        config=cfg.model_dump(),
    )


def _ctc_greedy_decode(pred_ids: list[int], id2ch: list[str]) -> str:
    chars: list[str] = []
    prev = -1
    for idx in pred_ids:
        if idx != 0 and idx != prev and 0 < idx < len(id2ch):
            chars.append(id2ch[idx])
        prev = idx
    return "".join(chars)


def _char_edit_distance(ref: str, hyp: str) -> int:
    if ref == hyp:
        return 0
    n, m = len(ref), len(hyp)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    curr = [0] * (m + 1)
    for i in range(1, n + 1):
        curr[0] = i
        rc = ref[i - 1]
        for j in range(1, m + 1):
            cost = 0 if rc == hyp[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev, curr = curr, prev
    return prev[m]


class _OnlineCTCProbe:
    """Detached in-loop linear CTC probe on final (and optional middle) encoder latents."""

    def __init__(
        self,
        *,
        id2ch: list[str],
        ch2id: dict[str, int],
        head: torch.nn.Sequential,
        opt: torch.optim.AdamW,
        device: torch.device,
        val_items: list[tuple[torch.Tensor, int, str]],
        mid_layer_idx: int | None = None,
        mid_head: torch.nn.Sequential | None = None,
        mid_opt: torch.optim.AdamW | None = None,
    ) -> None:
        self.id2ch = id2ch
        self.ch2id = ch2id
        self.head = head
        self.opt = opt
        self.device = device
        self.val_items = val_items
        self.mid_layer_idx = mid_layer_idx
        self.mid_head = mid_head
        self.mid_opt = mid_opt
        self.last_mid_loss: torch.Tensor | None = None

    @classmethod
    def from_config(
        cls,
        cfg: Config,
        *,
        device: torch.device,
        is_main: bool,
        seg_samples: int,
        samples_per_frame: int,
    ) -> "_OnlineCTCProbe | None":
        pcfg = cfg.train.online_probe
        if not pcfg.enabled:
            return None
        dcfg = cfg.data
        texts: list[str] = []
        if dcfg.backend == "files" and pathlib.Path(dcfg.train_manifest).is_file():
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
            if is_main:
                print(
                    "[probe] WARNING: no transcripts found in train_manifest; "
                    "disabling online CTC probe.",
                    flush=True,
                )
            return None
        id2ch = ["<blank>"] + chars
        ch2id = {c: i + 1 for i, c in enumerate(chars)}
        d_model = cfg.model.encoder.d_model
        head = torch.nn.Sequential(
            torch.nn.LayerNorm(d_model),
            torch.nn.Linear(d_model, len(id2ch)),
        ).to(device)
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
            ).to(device)
            mid_opt = torch.optim.AdamW(
                mid_head.parameters(),
                lr=pcfg.lr,
                weight_decay=pcfg.weight_decay,
            )
        val_items: list[tuple[torch.Tensor, int, str]] = []
        if is_main and dcfg.val_manifest and pathlib.Path(dcfg.val_manifest).is_file():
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
            for idx in range(len(val_ds)):
                if len(val_items) >= pcfg.val_samples:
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
                orig_samples = int(sample["orig_samples"])
                valid_samples = int(sample["valid_samples"])
                if not (min_orig <= orig_samples <= seg_samples):
                    continue
                if len(encoded_text) > max(1, math.ceil(orig_samples / samples_per_frame)):
                    continue
                ref_text = "".join(c for c in raw_text.lower() if c != "\n")
                if not ref_text.strip():
                    continue
                # Store exact unpadded waveform so eval never feeds unseen trailing zeros
                # into bidirectional Conformer attention (repeat_short_clips=True in train).
                unpadded_wav = sample["wav"][:valid_samples].detach().cpu().contiguous()
                val_items.append((unpadded_wav, valid_samples, ref_text))
        if is_main:
            mid_desc = (
                f", mid_layer={mid_layer_idx + 1}/{cfg.model.encoder.n_layers}"
                if mid_layer_idx is not None
                else ""
            )
            print(
                f"[probe] online CTC probe enabled: vocab_size={len(id2ch)}, "
                f"val_samples={len(val_items)}{mid_desc}",
                flush=True,
            )
        return cls(
            id2ch=id2ch,
            ch2id=ch2id,
            head=head,
            opt=opt,
            device=device,
            val_items=val_items,
            mid_layer_idx=mid_layer_idx,
            mid_head=mid_head,
            mid_opt=mid_opt,
        )

    def encode_text(self, text: str) -> list[int]:
        return [self.ch2id[c] for c in text.lower() if c in self.ch2id]

    def zero_grad(self) -> None:
        self.opt.zero_grad(set_to_none=True)
        if self.mid_opt is not None:
            self.mid_opt.zero_grad(set_to_none=True)

    def state_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "head": self.head.state_dict(),
            "optimizer": self.opt.state_dict(),
            "id2ch": list(self.id2ch),
        }
        if self.mid_head is not None and self.mid_opt is not None:
            out["mid_layer_idx"] = self.mid_layer_idx
            out["mid_head"] = self.mid_head.state_dict()
            out["mid_optimizer"] = self.mid_opt.state_dict()
        return out

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.head.load_state_dict(state["head"], strict=True)
        self.opt.load_state_dict(state["optimizer"])
        if (
            self.mid_head is not None
            and self.mid_opt is not None
            and state.get("mid_head") is not None
            and state.get("mid_optimizer") is not None
            and state.get("mid_layer_idx") == self.mid_layer_idx
        ):
            self.mid_head.load_state_dict(state["mid_head"], strict=True)
            self.mid_opt.load_state_dict(state["mid_optimizer"])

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
        z_probe = z_src.detach().float()
        with torch.amp.autocast("cuda", enabled=False):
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
        if torch.isfinite(ctc_loss):
            (ctc_loss / grad_accum).backward()
            return ctc_loss.detach()
        return None

    def backward_microbatch(
        self,
        z_a: torch.Tensor,
        batch: dict[str, Any],
        *,
        seg_samples: int,
        samples_per_frame: int,
        grad_accum: int,
        z_mid: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        self.last_mid_loss = None
        if "orig_samples" not in batch or "meta" not in batch:
            return None
        orig_list = batch["orig_samples"]
        metas = batch["meta"]
        t_max = z_a.size(-1)
        valid_idx: list[int] = []
        in_lens: list[int] = []
        tgt_lens: list[int] = []
        flat_targets: list[int] = []
        for b in range(z_a.size(0)):
            orig_s = int(orig_list[b])
            if not (0 < orig_s <= seg_samples):
                continue
            meta_b = metas[b]
            raw_text = meta_b.get("text") if isinstance(meta_b, dict) else None
            if not isinstance(raw_text, str) or not raw_text.strip():
                continue
            target_ids = self.encode_text(raw_text)
            if not target_ids:
                continue
            t_valid = min(t_max, max(1, math.ceil(orig_s / samples_per_frame)))
            if t_valid < len(target_ids):
                continue
            valid_idx.append(b)
            in_lens.append(t_valid)
            tgt_lens.append(len(target_ids))
            flat_targets.extend(target_ids)
        if not valid_idx:
            return None
        idx_t = torch.tensor(valid_idx, device=self.device, dtype=torch.long)
        targets_1d = torch.tensor(flat_targets, device=self.device, dtype=torch.long)
        input_lengths = torch.tensor(in_lens, device=self.device, dtype=torch.long)
        target_lengths = torch.tensor(tgt_lens, device=self.device, dtype=torch.long)
        final_loss = self._backward_head(
            self.head,
            z_a,
            idx_t=idx_t,
            targets_1d=targets_1d,
            input_lengths=input_lengths,
            target_lengths=target_lengths,
            grad_accum=grad_accum,
        )
        if self.mid_head is not None and z_mid is not None:
            self.last_mid_loss = self._backward_head(
                self.mid_head,
                z_mid,
                idx_t=idx_t,
                targets_1d=targets_1d,
                input_lengths=input_lengths,
                target_lengths=target_lengths,
                grad_accum=grad_accum,
            )
        return final_loss

    def _step_head(
        self,
        head: torch.nn.Sequential,
        opt: torch.optim.AdamW,
        *,
        distributed: bool,
    ) -> None:
        has_local = any(p.grad is not None for p in head.parameters())
        if distributed:
            active_ranks = torch.tensor(
                [1.0 if has_local else 0.0], device=self.device, dtype=torch.float32
            )
            dist.all_reduce(active_ranks, op=dist.ReduceOp.SUM)
            n_active = active_ranks.item()
            if n_active == 0.0:
                opt.zero_grad(set_to_none=True)
                return
            for p in head.parameters():
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                p.grad.div_(n_active)
        elif not has_local:
            return
        torch.nn.utils.clip_grad_norm_(head.parameters(), 5.0)
        opt.step()
        opt.zero_grad(set_to_none=True)

    def step(self, *, distributed: bool) -> None:
        self._step_head(self.head, self.opt, distributed=distributed)
        if self.mid_head is not None and self.mid_opt is not None:
            self._step_head(self.mid_head, self.mid_opt, distributed=distributed)

    @torch.no_grad()
    def evaluate(
        self,
        *,
        frontend: torch.nn.Module,
        encoder: torch.nn.Module,
        samples_per_frame: int,
        amp_dtype: torch.dtype,
        use_amp: bool,
    ) -> dict[str, float]:
        if not self.val_items:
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
        try:
            for wav_1d, valid_s, ref_text in self.val_items:
                wav_b = wav_1d.view(1, 1, -1).to(self.device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    h0 = frontend(wav_b)
                    if want_mid:
                        z_val, all_layers = encoder(h0, return_all_layers=True)
                        z_mid_val = all_layers[self.mid_layer_idx].float()
                    else:
                        z_val = encoder(h0)
                        z_mid_val = None
                    z_val = z_val.float()
                t_valid = min(z_val.size(-1), max(1, math.ceil(valid_s / samples_per_frame)))
                with torch.amp.autocast("cuda", enabled=False):
                    logits = self.head(z_val.transpose(1, 2).contiguous())
                    mid_logits = (
                        self.mid_head(z_mid_val.transpose(1, 2).contiguous())
                        if (want_mid and self.mid_head is not None and z_mid_val is not None)
                        else None
                    )
                pred_ids = logits.argmax(dim=-1)[0, :t_valid].cpu().tolist()
                hyp = _ctc_greedy_decode(pred_ids, self.id2ch)
                if hyp.strip():
                    nonempty_count += 1
                total_char_edits += _char_edit_distance(ref_text, hyp)
                total_ref_chars += len(ref_text)
                if mid_logits is not None:
                    mid_pred_ids = mid_logits.argmax(dim=-1)[0, :t_valid].cpu().tolist()
                    mid_hyp = _ctc_greedy_decode(mid_pred_ids, self.id2ch)
                    if mid_hyp.strip():
                        mid_nonempty_count += 1
                    mid_char_edits += _char_edit_distance(ref_text, mid_hyp)
        finally:
            self.head.train(was_head_train)
            if self.mid_head is not None:
                self.mid_head.train(was_mid_train)
        metrics = {
            "probe/val_cer": float(total_char_edits) / max(1, total_ref_chars),
            "probe/val_nonempty_frac": float(nonempty_count) / max(1, len(self.val_items)),
        }
        if want_mid:
            metrics["probe/mid_val_cer"] = float(mid_char_edits) / max(1, total_ref_chars)
            metrics["probe/mid_val_nonempty_frac"] = (
                float(mid_nonempty_count) / max(1, len(self.val_items))
            )
        return metrics


def save_checkpoint(
    path: str,
    *,
    step: int,
    data_epoch: int | None,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    optimizer_dec: torch.optim.Optimizer | None = None,
    scaler: torch.cuda.amp.GradScaler | None,
    cfg: Config,
    disc: torch.nn.Module | None = None,
    optimizer_d: torch.optim.Optimizer | None = None,
    scaler_d: torch.cuda.amp.GradScaler | None = None,
    online_probe: _OnlineCTCProbe | None = None,
    diagnostic_counters: dict[str, int] | None = None,
) -> None:
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "step": step,
        "model": _clean_state_dict(model),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "cfg": cfg.model_dump(),
        "diagnostic_counters": diagnostic_counters or {},
    }
    if optimizer_dec is not None:
        payload["optimizer_dec"] = optimizer_dec.state_dict()
    if data_epoch is not None:
        payload["data_epoch"] = data_epoch
    if disc is not None:
        payload["disc"] = _unwrap(disc).state_dict()
        payload["optimizer_d"] = optimizer_d.state_dict() if optimizer_d is not None else None
        payload["scaler_d"] = scaler_d.state_dict() if scaler_d is not None else None
    if online_probe is not None:
        payload["online_probe"] = online_probe.state_dict()
    tmp = p.with_suffix(".tmp")
    torch.save(payload, str(tmp))
    tmp.rename(p)


def _maybe_publish_hf(
    cfg: Config,
    ckpt_path: pathlib.Path,
    step: int,
    *,
    config_name: str | None = None,
    run_id: str | None = None,
) -> None:
    """Best-effort checkpoint push to Hugging Face Hub when enabled."""
    if not cfg.run.hf_auto_publish:
        return
    repo_id = cfg.run.hf_repo_id or os.environ.get("HF_MODEL_REPO")
    if not repo_id:
        print(
            "[train] WARNING: run.hf_auto_publish=true but neither run.hf_repo_id nor HF_MODEL_REPO is set; skipping HF push.",
            flush=True,
        )
        return
    if not os.environ.get("HF_TOKEN"):
        print(
            "[train] WARNING: run.hf_auto_publish=true but HF_TOKEN is not set; skipping HF push.",
            flush=True,
        )
        return
    try:
        from scripts.housekeeping import publish_checkpoint

        cfg_dict = cfg.model_dump()
        resolved_run_id = run_id or cfg.run.run_id
        tag = "/".join(
            p
            for p in (
                pathlib.Path(config_name).stem if config_name else "",
                resolved_run_id or "",
            )
            if p
        )
        commit_msg = f"auto-publish {tag} step={step}" if tag else f"auto-publish step={step}"
        try:
            publish_checkpoint(
                ckpt_path=ckpt_path,
                repo_id=repo_id,
                commit_message=commit_msg,
                private=cfg.run.hf_private,
                step=step,
                cfg_dict=cfg_dict,
                config_name=config_name,
                run_id=resolved_run_id,
            )
        except TypeError:
            publish_checkpoint(
                ckpt_path=ckpt_path,
                repo_id=repo_id,
                commit_message=commit_msg,
                private=cfg.run.hf_private,
            )
    except Exception as exc:
        print(f"[train] WARNING: HF checkpoint publish failed at step {step}: {exc}", flush=True)


def _global_local_jepa_loss(
    p_cat: torch.Tensor,
    num_globals: int,
    num_locals: int,
    stop_grad_target: bool = False,
    masked_only: bool = False,
    local_mask: torch.Tensor | None = None,
    valid_mask: torch.Tensor | None = None,
    loss_type: str = "mse",
    infonce_temp: float = 0.1,
    infonce_min_neg_lag: int = 2,
    infonce_masked_negatives_only: bool = True,
    sum_over_dim: bool = False,
) -> torch.Tensor:
    """JEPA loss: MSE (all-frame or masked-only) or continuous in-utterance Frame InfoNCE.

    Asymmetric global/local recipe (DINO/LeJEPA/GLaS-JEPA style):
      - The per-frame center is computed from globals only (anchor).
      - When ``masked_only=False`` (default), all global and local frames are
        pulled toward this center uniformly.
      - When ``masked_only=True`` and ``local_mask`` is provided, loss is
        computed strictly on the masked local frames (``local_mask == 1``),
        eliminating unmasked-frame averaging and focusing JEPA on masked
        phonetic prediction.
      - When ``stop_grad_target=False``, gradients flow through globals as in
        LeJEPA / wav2vec 2.0; when ``True``, ``center`` is detached.

    p_cat: (V*B, P, T'), V = num_globals + num_locals.
           First num_globals*B rows are globals, rest are locals.
    local_mask: optional (L*B, T') float/bool tensor with 1 on masked local frames.
    valid_mask: optional (B, T') bool/float tensor with 1 on non-padded speech frames.
    """
    G = int(num_globals)
    L = int(num_locals)
    V = G + L
    VB, D, T = p_cat.shape
    B = VB // V

    p = p_cat.float().view(V, B, D, T)
    p_g = p[:G]
    p_l = p[G:]

    center = p_g.mean(dim=0, keepdim=True)
    if stop_grad_target:
        center = center.detach()

    valid_b_t: torch.Tensor | None = None
    if valid_mask is not None:
        valid_b_t = valid_mask.to(device=p.device, dtype=torch.float32).view(1, B, T) > 0.5

    if loss_type == "infonce":
        # Continuous in-utterance Frame InfoNCE (wav2vec 2.0 / CPC style, zero VQ):
        # For each frame t_q in each local view, match against clean center[t_q] as
        # positive and distractors center[t_k] with |t_q - t_k| > infonce_min_neg_lag
        # (and optionally restricted to masked, non-padded positions) in the SAME utterance.
        t_idx = torch.arange(T, device=p.device)
        is_pos = (t_idx.unsqueeze(1) == t_idx.unsqueeze(0)).view(1, 1, T, T)
        far_neg = (
            (t_idx.unsqueeze(1) - t_idx.unsqueeze(0)).abs() > int(infonce_min_neg_lag)
        ).view(1, 1, T, T)
        if valid_b_t is not None:
            far_neg_valid = far_neg & valid_b_t.unsqueeze(2)
            far_neg_base = torch.where(
                far_neg_valid.any(dim=-1, keepdim=True),
                far_neg_valid,
                far_neg.expand(1, B, T, T),
            )
        else:
            far_neg_base = far_neg
        if infonce_masked_negatives_only and local_mask is not None:
            mask_bool = (
                local_mask.to(device=p.device, dtype=torch.float32).view(L, B, T) > 0.5
            )
            if valid_b_t is not None:
                mask_bool = mask_bool & valid_b_t
            valid_neg = far_neg_base & mask_bool.unsqueeze(2)
            valid_neg = torch.where(
                valid_neg.any(dim=-1, keepdim=True),
                valid_neg,
                far_neg_base.expand_as(valid_neg),
            )
        else:
            valid_neg = far_neg_base.expand(L, B, T, T)
        keep = is_pos | valid_neg
        ac_dev = "cuda" if p.device.type == "cuda" else "cpu"
        with torch.amp.autocast(device_type=ac_dev, enabled=False):
            q = F.normalize(p_l.float(), dim=2)          # (L, B, D, T)
            k = F.normalize(center.float(), dim=2)       # (1, B, D, T)
            # logits[l, b, t_q, t_k] = cos_sim(q[l, b, :, t_q], k[0, b, :, t_k]) / temp
            logits = torch.einsum("lbdt,mbds->lbts", q, k) / float(infonce_temp)
            logits = logits.masked_fill(~keep, -1.0e9)
            targets = t_idx.view(1, 1, T).expand(L, B, T)
            ce = F.cross_entropy(
                logits.reshape(-1, T), targets.reshape(-1), reduction="none"
            ).view(L, B, T)
            if masked_only and local_mask is not None:
                mask_f = local_mask.to(device=p.device, dtype=torch.float32).view(L, B, T)
                if valid_b_t is not None:
                    mask_f = mask_f * valid_b_t.to(dtype=torch.float32)
                mask_count = mask_f.sum()
                has_mask = mask_count > 0.0
                masked_ce = (ce * mask_f).sum() / mask_count.clamp_min(1.0)
                return torch.where(has_mask, masked_ce, ce.mean())
            if valid_b_t is not None:
                vf = valid_b_t.to(dtype=torch.float32).expand(L, B, T)
                return (ce * vf).sum() / vf.sum().clamp_min(1.0)
            return ce.mean()

    if masked_only and local_mask is not None:
        mask_f = local_mask.to(device=p.device, dtype=torch.float32).view(L, B, 1, T)
        if valid_b_t is not None:
            mask_f = mask_f * valid_b_t.unsqueeze(2).to(dtype=torch.float32)
        mask_count = mask_f.sum()
        has_mask = mask_count > 0.0
        sq_err = (p_l - center).pow(2)
        denom = mask_count.clamp_min(1.0) if sum_over_dim else (mask_count.clamp_min(1.0) * D)
        masked_mse = (sq_err * mask_f).sum() / denom
        fallback_mse = sq_err.sum(dim=2).mean() if sum_over_dim else sq_err.mean()
        l_local = torch.where(has_mask, masked_mse, fallback_mse)
        if G >= 2:
            l_global = (p_g - center).pow(2).mean()
            return 0.5 * l_global + l_local
        return l_local

    l_global = (p_g - center).pow(2).mean()
    l_jepa = (p_l - center).pow(2).mean()

    return l_global + l_jepa


def _participation_ratio(x: torch.Tensor) -> torch.Tensor:
    """Effective rank of x (N samples, D dims): (sum lambda)^2 / sum lambda^2
    of the covariance eigenvalues. Range [1, D]; ~D means isotropic.

    clamp_min(0): eigvalsh can emit tiny negative eigenvalues on
    near-singular covariances, pushing the ratio below its floor of 1.
    """
    xc = x - x.mean(dim=0)
    cov = (xc.T @ xc) / max(x.size(0) - 1, 1)
    eig = torch.linalg.eigvalsh(cov).clamp_min(0)
    return (eig.sum() ** 2) / (eig.pow(2).sum() + 1e-8)


def _lag_autocorr(x_btd: torch.Tensor, lag: int = 3) -> float:
    """Mean per-dimension Pearson autocorrelation at ``lag`` frames (``lag=3`` -> 60 ms @ 50 Hz).

    Diagnostic thermometer for speech SSL: ~0 indicates white-noise over-regularization,
    ~0.95+ indicates temporal low-pass collapse, and ~0.45-0.70 indicates phonetic dynamics.
    """
    a = x_btd[:, :-lag, :]
    b = x_btd[:, lag:, :]
    a_c = a - a.mean(dim=(0, 1), keepdim=True)
    b_c = b - b.mean(dim=(0, 1), keepdim=True)
    num = (a_c * b_c).mean(dim=(0, 1))
    den = (
        a_c.square().mean(dim=(0, 1)).sqrt() * b_c.square().mean(dim=(0, 1)).sqrt()
    ).clamp_min(1.0e-6)
    return float((num / den).mean().item())


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--profile", action="store_true", help="Enable PyTorch Profiler with W&B")
    parser.add_argument("--profile_wait", type=int, default=0, help="Steps to wait before profiling")
    parser.add_argument("--profile_warmup", type=int, default=0, help="Steps to warm up profiler")
    parser.add_argument("--profile_active", type=int, default=1, help="Steps to actively profile")
    parser.add_argument(
        "--max_hours",
        type=float,
        default=None,
        help="Stop cleanly after this many hours and save last.pt.",
    )
    parser.add_argument("overrides", nargs="*")
    return parser.parse_args()


def _build_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    base_lr: float,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float,
    completed_steps: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    decay_steps = max(1, total_steps - warmup_steps)
    warmup_start = 1.0 / max(1, warmup_steps)

    def lr_ratio(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return warmup_start + (1.0 - warmup_start) * step / warmup_steps
        progress = min(max((step - warmup_steps) / decay_steps, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    for group in optimizer.param_groups:
        group["initial_lr"] = base_lr
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lr_ratio,
        last_epoch=completed_steps - 1,
    )


def _reduce_metric_totals(
    sums: dict[str, torch.Tensor],
    counts: dict[str, int],
    *,
    distributed: bool,
    device: torch.device,
) -> dict[str, float]:
    keys = sorted(sums)
    sum_values = torch.stack([sums[key] for key in keys])
    count_values = torch.tensor(
        [counts[key] for key in keys], device=device, dtype=sum_values.dtype
    )
    if distributed:
        dist.all_reduce(sum_values)
        dist.all_reduce(count_values)
    return {
        key: (value / count.clamp_min(1.0)).item()
        for key, value, count in zip(keys, sum_values, count_values)
    }


def _reduce_metric_maxes(
    maxes: dict[str, torch.Tensor],
    *,
    distributed: bool,
) -> dict[str, float]:
    keys = sorted(maxes)
    values = torch.stack([maxes[key] for key in keys])
    if distributed:
        dist.all_reduce(values, op=dist.ReduceOp.MAX)
    return {key: value.item() for key, value in zip(keys, values)}


def _all_gather_batch(x: torch.Tensor, world_size: int) -> torch.Tensor:
    if world_size == 1:
        return x
    x = x.contiguous()
    gathered = [torch.empty_like(x) for _ in range(world_size)]
    dist.all_gather(gathered, x)
    return torch.cat(gathered, dim=0)


def _restore_checkpoint(
    path: str,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    optimizer_dec: torch.optim.Optimizer | None,
    scaler: torch.cuda.amp.GradScaler,
    disc: torch.nn.Module | None,
    optimizer_d: torch.optim.Optimizer | None,
    scaler_d: torch.cuda.amp.GradScaler | None,
    online_probe: _OnlineCTCProbe | None = None,
    is_main: bool = True,
) -> tuple[int, _ScheduleInputs | None, int | None, dict[str, int]]:
    state = torch.load(path, map_location="cpu")
    model.load_state_dict(state["model"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    if optimizer_dec is not None and state.get("optimizer_dec") is not None:
        optimizer_dec.load_state_dict(state["optimizer_dec"])
    if state.get("scaler") and scaler.is_enabled():
        scaler.load_state_dict(state["scaler"])
    if disc is not None and state.get("disc") is not None:
        disc.load_state_dict(state["disc"], strict=True)
        if state.get("optimizer_d") is not None:
            optimizer_d.load_state_dict(state["optimizer_d"])
        if state.get("scaler_d") and scaler_d is not None and scaler_d.is_enabled():
            scaler_d.load_state_dict(state["scaler_d"])
    if online_probe is not None:
        probe_state = state.get("online_probe")
        if probe_state is None:
            if is_main:
                print(
                    "[probe] WARNING: checkpoint has no online_probe state; "
                    "starting online CTC probe fresh.",
                    flush=True,
                )
        elif probe_state.get("id2ch") != online_probe.id2ch:
            if is_main:
                print(
                    "[probe] WARNING: checkpoint online_probe vocab differs from current "
                    "train_manifest; skipping online_probe restore.",
                    flush=True,
                )
        else:
            online_probe.load_state_dict(probe_state)
    saved_data_epoch = state.get("data_epoch")
    if saved_data_epoch is not None and (
        not isinstance(saved_data_epoch, int)
        or isinstance(saved_data_epoch, bool)
        or saved_data_epoch < 0
    ):
        raise ValueError(f"checkpoint has invalid data_epoch: {saved_data_epoch!r}")
    counters = state.get("diagnostic_counters", {})
    if not isinstance(counters, dict) or any(
        not isinstance(key, str)
        or not isinstance(value, int)
        or isinstance(value, bool)
        or value < 0
        for key, value in counters.items()
    ):
        raise ValueError(f"checkpoint has invalid diagnostic_counters: {counters!r}")
    return (
        int(state.get("step", 0)),
        _checkpoint_schedule_inputs(state),
        saved_data_epoch,
        counters,
    )


def main() -> None:
    sys.stdout.reconfigure(line_buffering=True)  # type: ignore[attr-defined]

    _shutdown = False

    def _stop_handler(sig: int, frame: object) -> None:
        nonlocal _shutdown
        print(f"\n[train] {signal.Signals(sig).name} received — stopping after current step.", flush=True)
        _shutdown = True

    signal.signal(signal.SIGINT, _stop_handler)
    signal.signal(signal.SIGTERM, _stop_handler)

    # Distributed (DDP) bootstrap. Launched via `torchrun --nproc_per_node=N`; with
    # no such env (plain `python train.py`) world_size==1, so every DDP-specific
    # path below is skipped and single-GPU behaviour is byte-for-byte unchanged.
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_dist = world_size > 1
    is_main = rank == 0
    if is_dist:
        dist.init_process_group(backend="nccl")
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    torch.set_float32_matmul_precision('high')
    torch.backends.cudnn.benchmark = True

    args = _parse_args()

    cfg = apply_overrides(load_config(args.config), args.overrides)

    _AMP_DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}
    amp_dtype = _AMP_DTYPES[cfg.run.amp_dtype]

    torch.cuda.set_per_process_memory_fraction(cfg.run.gpu_mem_fraction, device=local_rank)

    # Per-rank seed offset: identical model init is enforced by DDP's broadcast at
    # wrap time anyway, so offsetting by rank only diversifies the per-rank waveform
    # augmentation / chunk-mask RNG. rank 0 -> unchanged from single-GPU.
    seed_all(cfg.run.seed + rank)

    run_id = cfg.run.run_id or _now_run_id()
    out_root = pathlib.Path(cfg.run.out_dir) / run_id
    ckpt_dir = out_root / "checkpoints"
    log_dir = out_root / "logs"

    # Only rank 0 touches disk / W&B; non-main ranks never create dirs or log.
    jsonl = None
    wb = None
    if is_main:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        log_dir.mkdir(parents=True, exist_ok=True)
        jsonl = JsonlLogger(str(log_dir / "train.jsonl"))
        wb = maybe_init_wandb(cfg, run_id, str(out_root), resume=bool(args.resume))

    # Data
    dcfg = cfg.data
    if is_main:
        effective_batch_size = (
            cfg.train.batch_size * cfg.train.grad_accum_steps * world_size
        )
        visible_gpu_count = torch.cuda.device_count()
        meta_extra = {
            "git_hash": subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip(),
            "data_backend": dcfg.backend,
            "train_manifest": str(dcfg.train_manifest),
            "shard_manifest": str(dcfg.shard_manifest or ""),
            "val_manifest": str(dcfg.val_manifest or ""),
            "world_size": world_size,
            "per_device_batch_size": cfg.train.batch_size,
            "gradient_accumulation_steps": cfg.train.grad_accum_steps,
            "effective_batch_size": effective_batch_size,
            "segment_seconds": dcfg.segment_seconds,
            "sample_rate": dcfg.sample_rate,
            "representation_views": (
                cfg.loss.jepa.num_globals + cfg.loss.jepa.num_locals
            ),
            "visible_gpu_count": visible_gpu_count,
            "gpu_model_names": [
                torch.cuda.get_device_name(index) for index in range(visible_gpu_count)
            ],
            "collapsed_dim_std_threshold": COLLAPSED_DIM_STD_THRESHOLD,
            "isotropy_epsilon": ISOTROPY_EPS,
        }
        (out_root / "config.yaml").write_text(yaml.safe_dump(cfg.model_dump(), sort_keys=False), encoding="utf-8")
        (out_root / "run_meta.yaml").write_text(yaml.safe_dump(meta_extra, sort_keys=False), encoding="utf-8")
        if wb is not None:
            wb.config.update({"runtime_metadata": meta_extra}, allow_val_change=True)
    if dcfg.backend == "files":
        train_ds: torch.utils.data.Dataset[dict[str, Any]] | torch.utils.data.IterableDataset[dict[str, Any]] = AudioDataset(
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
        # DistributedSampler shards the data across ranks under DDP; set_epoch (in
        # the loop) reshuffles each pass. Single-GPU -> shuffle=True (unchanged).
        train_sampler = (
            torch.utils.data.distributed.DistributedSampler(
                train_ds, num_replicas=world_size, rank=rank, shuffle=True, drop_last=True
            )
            if is_dist
            else None
        )
        train_shuffle = train_sampler is None
        worker_init_fn = None
    else:
        train_ds = PackedTarDataset(
            shard_manifest=str(dcfg.shard_manifest),
            sample_rate=dcfg.sample_rate,
            segment_seconds=dcfg.segment_seconds,
            random_crop=True,
            shuffle_buffer_mb=dcfg.shuffle_buffer_mb,
            run_seed=cfg.run.seed,
            rank=rank,
            world_size=world_size,
            workers_per_rank=dcfg.num_workers,
            batch_size=cfg.train.batch_size,
        )
        train_sampler = None
        train_shuffle = False
        worker_init_fn = packed_worker_init
    train_dl = torch.utils.data.DataLoader(
        train_ds,
        batch_size=cfg.train.batch_size,
        num_workers=dcfg.num_workers,
        pin_memory=dcfg.pin_memory,
        persistent_workers=dcfg.persistent_workers if dcfg.num_workers > 0 else False,
        # Deeper prefetch queue absorbs per-item decode/resample spikes (mp3 ->
        # 16k) so the GPU doesn't drain the queue between steps. Must be None when
        # there are no workers (torch rejects an int with num_workers=0).
        prefetch_factor=dcfg.prefetch_factor if dcfg.num_workers > 0 else None,
        # "spawn" avoids inheriting CUDA's locked mutexes from the parent process.
        # fork-after-CUDA-init deadlocks worker processes on Linux (the default).
        multiprocessing_context="spawn" if dcfg.num_workers > 0 else None,
        collate_fn=collate_fixed,
        drop_last=True,
        sampler=train_sampler,
        shuffle=train_shuffle,
        worker_init_fn=worker_init_fn,
    )

    # Model
    mcfg = cfg.model
    model = Autoencoder(mcfg)
    # Gaussianisation loss: SIGReg (sliced characteristic-function test) or VISReg
    # (vector isotropic Gaussianisation). Both are param-free and act frame-level
    # on the projector output; selected by loss.reg_type. Stored under the
    # reg_type key so resuming an existing sigreg checkpoint (which saved the
    # param-free module under "sigreg") still loads under strict=True.
    reg_type = cfg.loss.reg_type
    if reg_type == "sigreg":
        reg = SIGReg(cfg.loss.sigreg)
    else:
        reg = VISReg(cfg.loss.visreg)

    model.add_module(reg_type, reg)
    model.to(device)

    # One-time trainable-parameter breakdown (replaces scripts/get_param_count.py).
    if cfg.loss.jepa.target_source == "frontend" and model.target_projector is None:
        raise ValueError(
            "model.target_projector.enabled must be True when loss.jepa.target_source='frontend'"
        )
    repr_module_names = (
        ("frontend", "encoder", "projector")
        + (("target_projector",) if model.target_projector is not None else ())
        + (("predictor",) if model.predictor is not None else ())
    )
    _block_params = {
        name: sum(p.numel() for p in getattr(model, name).parameters() if p.requires_grad)
        for name in (*repr_module_names, "decoder", reg_type)
    }
    if is_main:
        print("[train] trainable parameters:")
        for _name, _n in _block_params.items():
            print(f"  {_name:<10} {_n:>12,}")
        print(f"  {'total':<10} {sum(_block_params.values()):>12,}")

    recon_type = cfg.loss.recon_type
    if recon_type == "mel":
        recon_fn = MelLoss(cfg.loss.mel, sample_rate=dcfg.sample_rate).to(device)
        stft_fn = MultiResSTFTLoss(cfg.loss.stft).to(device)
    else:
        recon_fn = MultiResSTFTLoss(cfg.loss.stft).to(device)
        stft_fn = recon_fn

    acfg = cfg.loss.adv
    disc = None
    disc_spec = None
    if acfg.enabled:
        disc_spec = ReconSpectrogram(cfg.loss, dcfg.sample_rate).to(device)
        disc = MultiPeriodDiscriminator(
            acfg.periods, channels=acfg.disc_channels, in_channels=disc_spec.n_bins
        ).to(device)
        _d_params = sum(p.numel() for p in disc.parameters() if p.requires_grad)
        if is_main:
            print(f"  {'disc(MPD)':<10} {_d_params:>12,}  (adversarial, separate optimizer; "
                  f"input = {recon_type} spectrogram, {disc_spec.n_bins} bins)")

    clean_first_global = cfg.aug.clean_first_global_view
    aug_global_cfg = cfg.aug.waveform_aug_global
    aug_local_cfg = cfg.aug.waveform_aug_local or aug_global_cfg
    wave_mask_cfg = cfg.aug.waveform_aug_local_mask
    frontend_global_mask_cfg = cfg.aug.frontend_frame_global_mask
    frontend_mask_cfg = cfg.aug.frontend_frame_local_mask
    frontend_noise_cfg = cfg.aug.frontend_frame_noise
    decoder_mask_cfg = cfg.aug.decoder_input_mask
    decoder_noise_cfg = cfg.aug.decoder_input_noise

    # Frontend stride product gives samples-per-output-frame. Used to convert
    # frame-level chunk masks (local-view recipe) into waveform sample masks.
    samples_per_frame = mcfg.frontend.total_stride
    # Pre-compute exact output frame count via one dummy frontend forward —
    # this is what we hand to make_span_masks so the local-view mask
    # aligns 1:1 with the encoder grid.
    _seg_samples = int(math.ceil(dcfg.segment_seconds * dcfg.sample_rate))
    with torch.no_grad():
        _dummy = torch.zeros(1, 1, _seg_samples, device=device)
        n_frames_per_segment = int(model.frontend(_dummy).size(-1))

    # Optim
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        if os.environ.get("TORCH_COMPILE_ENCODER") == "1":
            if is_main:
                print("[perf] Compiling model.encoder with torch.compile(mode='default')...", flush=True)
            model.encoder = torch.compile(model.encoder, mode="default")
    use_fused_adamw = device.type == "cuda"
    ocfg = cfg.optim
    if ocfg.separate_decoder_optim:
        repr_params = [
            p
            for _name in repr_module_names
            for p in getattr(model, _name).parameters()
        ]
        dec_params = list(model.decoder.parameters())
        dec_head_params = [
            p for n, p in model.decoder.named_parameters() if n.startswith("head.")
        ]
        dec_head_ids = {id(p) for p in dec_head_params}
        dec_body_params = [p for p in dec_params if id(p) not in dec_head_ids]
        optimizer = torch.optim.AdamW(
            repr_params,
            lr=ocfg.lr,
            betas=tuple(ocfg.betas),
            eps=ocfg.eps,
            weight_decay=ocfg.weight_decay,
            fused=use_fused_adamw,
        )
        dec_base_lr = ocfg.decoder_lr if ocfg.decoder_lr is not None else ocfg.lr
        # Keep zero weight decay on decoder.head so polar phase (cos_raw, sin_raw)
        # is never shrunk toward the origin where 1/norm amplifies gradients.
        dec_param_groups = [
            {"params": dec_body_params, "weight_decay": ocfg.decoder_weight_decay},
        ]
        if dec_head_params:
            dec_param_groups.append({"params": dec_head_params, "weight_decay": 0.0})
        optimizer_dec: torch.optim.Optimizer | None = torch.optim.AdamW(
            dec_param_groups,
            lr=dec_base_lr,
            betas=tuple(ocfg.betas),
            eps=ocfg.eps,
            fused=use_fused_adamw,
        )
    else:
        repr_params = []
        dec_params = []
        dec_base_lr = ocfg.lr
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=ocfg.lr,
            betas=tuple(ocfg.betas),
            eps=ocfg.eps,
            weight_decay=ocfg.weight_decay,
            fused=use_fused_adamw,
        )
        optimizer_dec = None

    schedule_inputs = _schedule_inputs(cfg)

    use_amp = cfg.run.amp
    # GradScaler is only needed for FP16 (e.g., T4 GPUs); BF16 has FP32 exponent range.
    scaler_enabled = use_amp and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)

    # Discriminator optimizer + scaler (constant LR; HiFi-GAN AdamW betas).
    optimizer_d = None
    scaler_d = None
    if disc is not None:
        optimizer_d = torch.optim.AdamW(
            disc.parameters(),
            lr=acfg.lr,
            betas=tuple(acfg.betas),
            eps=ocfg.eps,
            weight_decay=ocfg.weight_decay,
        )
        scaler_d = torch.amp.GradScaler("cuda", enabled=scaler_enabled)

    online_probe = _OnlineCTCProbe.from_config(
        cfg,
        device=device,
        is_main=is_main,
        seg_samples=_seg_samples,
        samples_per_frame=samples_per_frame,
    )

    step = 0
    saved_schedule_inputs: _ScheduleInputs | None = None
    saved_data_epoch: int | None = None
    saved_diagnostic_counters: dict[str, int] = {}
    if args.resume:
        step, saved_schedule_inputs, saved_data_epoch, saved_diagnostic_counters = _restore_checkpoint(
            args.resume,
            model=model,
            optimizer=optimizer,
            optimizer_dec=optimizer_dec,
            scaler=scaler,
            disc=disc,
            optimizer_d=optimizer_d,
            scaler_d=scaler_d,
            online_probe=online_probe,
            is_main=is_main,
        )
        if is_main and saved_schedule_inputs is not None:
            _warn_schedule_change(saved_schedule_inputs, schedule_inputs)

    if is_dist and online_probe is not None:
        for _p in online_probe.head.parameters():
            dist.broadcast(_p.data, src=0)
        if online_probe.mid_head is not None:
            for _p in online_probe.mid_head.parameters():
                dist.broadcast(_p.data, src=0)

    completed_steps = max(
        0, step - saved_diagnostic_counters.get("amp_skipped_updates_total", 0)
    )
    scheduler = _build_scheduler(
        optimizer,
        base_lr=schedule_inputs.lr,
        warmup_steps=schedule_inputs.warmup_steps,
        total_steps=schedule_inputs.total_steps,
        min_lr_ratio=schedule_inputs.min_lr_ratio,
        completed_steps=completed_steps,
    )
    scheduler_dec = (
        _build_scheduler(
            optimizer_dec,
            base_lr=dec_base_lr,
            warmup_steps=schedule_inputs.warmup_steps,
            total_steps=schedule_inputs.total_steps,
            min_lr_ratio=schedule_inputs.min_lr_ratio,
            completed_steps=completed_steps,
        )
        if optimizer_dec is not None
        else None
    )
    # Wrap param-bearing submodules in DDP AFTER any resume-load (so the clean
    # single-GPU checkpoint format loads into the raw modules). The Gaussianisation
    # module (sigreg/visreg) has no learnable params, so it is never wrapped. DDP
    # shares param tensors with the raw modules, so the optimizer(s) built above
    # stay valid. (If MHC ever leaves encoder params unused in a forward, add
    # find_unused_parameters=True there.)
    if is_dist:
        for _name in (*repr_module_names, "decoder"):
            module = getattr(model, _name)
            setattr(model, _name, torch.nn.parallel.DistributedDataParallel(
                module, device_ids=[local_rank], output_device=local_rank
            ))
        if disc is not None:
            disc = torch.nn.parallel.DistributedDataParallel(
                disc, device_ids=[local_rank], output_device=local_rank
            )

    captured_mid: list[torch.Tensor] = []
    if online_probe is not None and online_probe.mid_layer_idx is not None:
        def _capture_mid_hook(
            _mod: torch.nn.Module, _inp: Any, out: torch.Tensor
        ) -> None:
            if torch.is_grad_enabled():
                t = out.mean(dim=0) if out.dim() == 4 else out
                captured_mid[:] = [t.detach()]

        _unwrap(model.encoder).layers[online_probe.mid_layer_idx].register_forward_hook(
            _capture_mid_hook
        )

    # Training loop
    model.train()
    max_steps = cfg.train.max_steps
    grad_accum = cfg.train.grad_accum_steps
    grad_clip = cfg.optim.grad_clip
    dec_grad_clip = (
        cfg.optim.decoder_grad_clip
        if cfg.optim.decoder_grad_clip is not None
        else grad_clip
    )

    jcfg = cfg.loss.jepa
    jepa_w = jcfg.weight
    jepa_stop_grad = jcfg.stop_grad_target
    jepa_masked_only = jcfg.masked_only
    num_globals = jcfg.num_globals
    num_locals = jcfg.num_locals
    num_views = num_globals + num_locals
    reg_w = cfg.loss.sigreg.weight if reg_type == "sigreg" else cfg.loss.visreg.weight
    sigreg_global_only = cfg.loss.sigreg.global_views_only
    visreg_mode = cfg.loss.visreg.mode
    visreg_utt_w = cfg.loss.visreg.utt_weight
    visreg_cross_utt_var_w = cfg.loss.visreg.cross_utt_var_weight
    visreg_temp_diff_w = cfg.loss.visreg.temp_diff_weight
    visreg_temp_diff_lag = cfg.loss.visreg.temp_diff_lag
    visreg_temp_diff_shape_w = cfg.loss.visreg.temp_diff_shape_weight
    visreg_global_only = cfg.loss.visreg.global_views_only
    # The Gaussianisation loss is gathered across ranks (see loop); DDP averages
    # gradients by 1/W, so scaling its term by world_size restores the single-GPU
    # full-batch gradient.
    reg_scale = float(world_size)
    recon_w = cfg.loss.recon_weight
    wav_l1_w = cfg.loss.wav_l1_weight
    recon_views = cfg.loss.recon_views
    recon_log_start = cfg.loss.recon_log_start_step
    adv_w = acfg.adv_weight
    fm_w = acfg.fm_weight
    adv_start = acfg.adv_start_step
    fm_start = acfg.fm_start_step
    adaptive_adv = acfg.adaptive
    adaptive_max = acfg.adaptive_max

    prof = None
    if args.profile and is_main:
        import wandb
        if wandb.run is None:
            print("Warning: W&B is not initialized, logging profiler trace to local './profiler_logs' directory.")
            handler = torch.profiler.tensorboard_trace_handler('./profiler_logs')
        else:
            handler = wandb.profiler.torch_trace_handler()

        prof = torch.profiler.profile(
            schedule=torch.profiler.schedule(
                wait=args.profile_wait,
                warmup=args.profile_warmup,
                active=args.profile_active,
                repeat=1,
            ),
            on_trace_ready=handler,
            record_shapes=True,
            profile_memory=True,
            with_stack=True
        )
        prof.start()

    accum_sums: dict[str, torch.Tensor] = {}
    accum_counts: dict[str, int] = {}
    interval_maxes: dict[str, torch.Tensor] = {}
    log_interval = cfg.train.log_interval_steps

    start_time = time.monotonic()
    interval_start_time = start_time
    interval_optimizer_steps = 0
    amp_skipped_updates_total = saved_diagnostic_counters.get(
        "amp_skipped_updates_total", 0
    )
    nonfinite_grad_total = saved_diagnostic_counters.get("nonfinite_grad_total", 0)
    max_seconds = args.max_hours * 3600.0 if args.max_hours else None

    epoch = 0
    # A packed resume restarts at the beginning of the checkpointed data epoch.
    # This restores its deterministic shard/crop sequence and worker assignment,
    # but deliberately does not claim exact in-epoch sample-position recovery.
    # Older checkpoints lack this field and retain the old step-seeded fallback.
    if dcfg.backend == "tar":
        data_epoch = saved_data_epoch if saved_data_epoch is not None else max(0, step)
    else:
        data_epoch = 0
    if dcfg.backend == "tar":
        assert isinstance(train_ds, PackedTarDataset)
        train_ds.set_epoch(data_epoch)
        if args.resume and saved_data_epoch is None and is_main:
            print(
                "[train] WARNING: checkpoint predates packed data_epoch state; "
                f"using legacy step-seeded data_epoch={data_epoch}.",
                flush=True,
            )
    hf_upload_executor = (
        concurrent.futures.ThreadPoolExecutor(max_workers=1)
        if (is_main and cfg.run.hf_auto_publish)
        else None
    )

    if train_sampler is not None:
        train_sampler.set_epoch(epoch)
    train_it = iter(train_dl)
    while step < max_steps:
        will_log = (step + 1) % log_interval == 0
        # Stop decision must be COLLECTIVE under DDP: if one rank breaks (SIGTERM or
        # wall-clock budget) while others keep going, the others hang at the next
        # collective. all_reduce(MAX) makes every rank stop on the same iteration.
        # (step < max_steps is already identical across ranks.)
        stop = _shutdown or (
            max_seconds is not None and time.monotonic() - start_time >= max_seconds
        )
        if is_dist:
            _stop_t = torch.tensor([1.0 if stop else 0.0], device=device)
            dist.all_reduce(_stop_t, op=dist.ReduceOp.MAX)
            stop = _stop_t.item() > 0.0
        if stop:
            if is_main:
                print(
                    f"[train] stopping at step {step} (shutdown or wall-clock budget) "
                    "— saving last.pt.",
                    flush=True,
                )
            break
        optimizer.zero_grad(set_to_none=True)
        if optimizer_dec is not None:
            optimizer_dec.zero_grad(set_to_none=True)
        if optimizer_d is not None:
            optimizer_d.zero_grad(set_to_none=True)
        if online_probe is not None:
            online_probe.zero_grad()

        total_loss = torch.tensor(0.0, device=device)

        # Adaptive adversarial weight is computed ONCE per optimizer step (on the
        # first disc-active microbatch) and reused across the accumulation window:
        # it's a slowly-varying scalar, and recomputing it every microbatch would
        # add two extra partial backward passes per microbatch.
        lam_adv_cached: torch.Tensor | None = None

        for micro_idx in range(grad_accum):
            try:
                batch = next(train_it)
            except StopIteration:
                epoch += 1
                if train_sampler is not None:
                    train_sampler.set_epoch(epoch)
                if dcfg.backend == "tar":
                    data_epoch += 1
                    assert isinstance(train_ds, PackedTarDataset)
                    train_ds.set_epoch(data_epoch)
                train_it = iter(train_dl)
                batch = next(train_it)
            wav_a = batch["wav"]  # (B,1,T)

            wav_a = wav_a.to(device, non_blocking=True)
            B = wav_a.size(0)
            sr = dcfg.sample_rate

            # Build waveform views in FP32 outside autocast so FIR low-pass
            # filtering and SNR noise scaling stay numerically exact on FP16 GPUs.
            view_wavs = [
                wav_a
                if (gi == 0 and clean_first_global)
                else apply_waveform_augment(wav_a, sr, aug_global_cfg)
                for gi in range(num_globals)
            ]
            wave_masks = (
                make_span_masks(num_locals * B, n_frames_per_segment, wave_mask_cfg).to(
                    device, non_blocking=True
                )
                if wave_mask_cfg.enabled
                else None
            )
            for li in range(num_locals):
                aug = apply_waveform_augment(wav_a, sr, aug_local_cfg)
                if wave_masks is not None:
                    chunk_mask = wave_masks[li * B:(li + 1) * B]
                    aug = apply_waveform_chunk_mask(aug, chunk_mask, samples_per_frame)
                view_wavs.append(aug)
            wav_cat = torch.cat(view_wavs, dim=0)                 # (V*B, 1, T_wav)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):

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
                        enc_frame_mask = torch.cat((g_m, l_m), dim=0).to(
                            device=device, non_blocking=True
                        )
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
                    z_cat = model.encoder(h0_cat, frame_mask=enc_frame_mask)  # (V*B, D, T')
                else:
                    z_cat = model.encoder(h0_cat)                             # (V*B, D, T')
                z_mid_a = (
                    captured_mid.pop()[:B].transpose(1, 2).contiguous()
                    if captured_mid
                    else None
                )
                valid_frame_mask_b: torch.Tensor | None = None
                if "valid_samples" in batch and not dcfg.repeat_short_clips:
                    valid_f_counts = torch.tensor(
                        [
                            min(t_frames, max(1, math.ceil(int(vs) / samples_per_frame)))
                            for vs in batch["valid_samples"]
                        ],
                        device=device,
                        dtype=torch.long,
                    )
                    valid_frame_mask_b = (
                        torch.arange(t_frames, device=device).unsqueeze(0)
                        < valid_f_counts.unsqueeze(1)
                    )

                if model.predictor is not None:
                    if cfg.loss.jepa.target_source == "frontend":
                        p_l_cat = model.predictor(z_cat[g:])                  # (L*B, P, T')
                        p_cat = torch.cat(
                            (p_l_cat.new_zeros((g, p_l_cat.size(1), p_l_cat.size(2))), p_l_cat),
                            dim=0,
                        )
                    else:
                        p_g_cat = model.projector(z_cat[:g])                  # (G*B, P, T')
                        p_l_cat = model.predictor(z_cat[g:])                  # (L*B, P, T')
                        p_cat = torch.cat((p_g_cat, p_l_cat), dim=0)          # (V*B, P, T')
                elif cfg.loss.jepa.target_source == "frontend":
                    p_l_cat = model.projector(z_cat[g:])                      # (L*B, P, T')
                    p_cat = torch.cat(
                        (p_l_cat.new_zeros((g, p_l_cat.size(1), p_l_cat.size(2))), p_l_cat),
                        dim=0,
                    )
                else:
                    p_cat = model.projector(z_cat)                            # (V*B, P, T')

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
                            * valid_frame_mask_b.unsqueeze(0).to(dtype=torch.float32)
                        ).view(n_local, t_frames)

                if cfg.loss.jepa.target_source == "frontend":
                    if model.target_projector is None:
                        raise ValueError(
                            "model.target_projector.enabled must be True when loss.jepa.target_source='frontend'"
                        )
                    p_target = model.target_projector(h0_cat[:g])
                    p_jepa_cat = torch.cat((p_target, p_cat[g:]), dim=0)
                else:
                    p_jepa_cat = p_cat
                l_jepa = _global_local_jepa_loss(
                    p_jepa_cat,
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

                # ---- Gaussianisation loss (on projector / target_projector output) ----
                p_reg_all = p_jepa_cat
                D_lat = p_reg_all.size(1)
                if reg_type == "sigreg":
                    p_sig_src = p_reg_all[:g] if sigreg_global_only else p_reg_all
                    sig_flat = p_sig_src.permute(2, 0, 1).reshape(-1, D_lat)
                    sig_global = _gather_with_grad(sig_flat, world_size, rank)
                    l_reg = reg(sig_global, step=step * grad_accum + micro_idx)
                    reg_stats = {"l_sig": l_reg.detach()}
                else:  # visreg
                    p_vis_src = p_reg_all[:g] if visreg_global_only else p_reg_all
                    n_vis_views = num_globals if visreg_global_only else num_views
                    sig_flat = p_vis_src.permute(2, 0, 1).reshape(-1, D_lat)
                    p_bvtp = p_vis_src.view(n_vis_views, B, D_lat, -1).permute(1, 0, 3, 2).contiguous()
                    p_global_bvtp = _gather_with_grad(p_bvtp, world_size, rank)
                    b_global = p_global_bvtp.size(0)
                    t_steps = p_global_bvtp.size(2)
                    if visreg_mode == "per_timestep":
                        # Time-conditional p(z|t): each (view, timestep) tested
                        # independently across the B_global utterances.
                        vis_frame_pop = p_global_bvtp.permute(1, 2, 0, 3).reshape(
                            n_vis_views * t_steps, b_global, D_lat
                        )
                    else:
                        # Full Marginal p(z) across all (B_global * V * T) tokens:
                        # ensures N_pop >> D_lat so high-D rank collapse cannot hide.
                        vis_frame_pop = p_global_bvtp.reshape(1, -1, D_lat)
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
                        # Scale-free utterance-mean VISReg (center + shape only):
                        # enforcing Var_b(mean_t p) = 1 alongside Var_b(p_t) = 1 would
                        # push p_t to be constant over time by Cauchy-Schwarz.
                        vis_utt_pop = p_global_bvtp.mean(dim=2).permute(1, 0, 2).contiguous()
                        utt_center, _, utt_shape = reg.terms(vis_utt_pop)
                        l_reg_utt = utt_center + utt_shape
                        l_reg = l_reg + visreg_utt_w * l_reg_utt
                        reg_stats["visreg/utt_loss"] = l_reg_utt.detach()
                        reg_stats["l_vis"] = l_reg.detach()
                    if visreg_temp_diff_w > 0.0 and t_steps > 1:
                        # Temporal-difference VISReg on (p_{b,t+lag} - p_{b,t}):
                        # Var(p_t) = 1 and Var(p_{t+lag} - p_t) = 1 <=> rho(lag) = 0.5,
                        # penalizing both white-noise (rho=0, std=sqrt(2)) and
                        # low-pass/static-speaker collapse (rho->1, std->0).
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

                # Diagnostic slicing: compare global-0 vs local-0 (clean vs masked signal).
                z_a = z_cat[:B]               # view-0 encoder embeddings (decoder + diagnostics)
                z_mask = z_cat[num_globals * B : (num_globals + 1) * B]

                disc_active = disc is not None and step >= adv_start
                run_decoder = (recon_w > 0.0) or (wav_l1_w > 0.0) or disc_active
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
                    else:  # all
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

                    l_recon_ps, recon_stats_ps = recon_fn(
                        x_hat_all, clean_targets, return_per_sample=True
                    )
                    l_recon = l_recon_ps.mean()
                    recon_stats = {k: v.mean().detach() for k, v in recon_stats_ps.items()}

                    l_wav_ps = (x_hat_all - clean_targets).abs().mean(dim=(1, 2))
                    l_wav = l_wav_ps.mean()
                else:
                    x_hat_all = wav_a
                    x_hat = wav_a
                    clean_targets = wav_a
                    l_recon = z_a.new_zeros(())
                    l_wav = z_a.new_zeros(())
                    recon_stats = {}

                # ---- Discriminator update (MPD) -------------------------------
                loss_d = None
                if disc_active:
                    # Spectrograms (real + generated) computed ONCE and reused for
                    # both the discriminator update and the generator/feature-matching
                    # block below — avoids recomputing disc_spec twice per step.
                    for p in disc.parameters():
                        p.requires_grad_(True)
                    spec_real = disc_spec(wav_a)
                    spec_fake = disc_spec(x_hat)
                    d_real, d_fake, _, _ = disc(spec_real, spec_fake.detach())
                    loss_d = discriminator_loss(d_real, d_fake, acfg.loss_type)

            if loss_d is not None:
                scaler_d.scale(loss_d / grad_accum).backward()

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                # ---- Generator adversarial + feature matching ----------------
                # Freeze D params: gradient still flows THROUGH D into x_hat (the
                # generator signal), but D grads aren't accumulated, so the G
                # backward can't corrupt the D grads accumulated above (needed
                # because we accumulate over microbatches before stepping).
                l_adv = x_hat.new_zeros(())
                l_fm = x_hat.new_zeros(())
                if disc_active:
                    for p in disc.parameters():
                        p.requires_grad_(False)
                    _, g_fake, fmap_r, fmap_g = _unwrap(disc)(spec_real, spec_fake)
                    l_adv = generator_adv_loss(g_fake, acfg.loss_type)
                    if step >= fm_start:
                        l_fm = feature_matching_loss(fmap_r, fmap_g)

                # ---- Adaptive adversarial weight (VQGAN-style) ----------------
                # lambda balances the adversarial gradient to parity with the
                # reconstruction gradient at the decoder's last conv, so adv_w is a
                # clean relative-strength knob. Computed once per step (cached over
                # the accumulation window). autograd.grad reads grads w.r.t. last_w
                # directly without firing DDP's reduce hooks, so the per-rank
                # reducer still sees only the loss.backward() below. The gs prescale
                # cancels in the ratio but keeps fp16 grads off the AMP underflow
                # floor; clamp + eps bound a vanishing-adv-grad blowup (grad_clip
                # is the final backstop).
                lam_adv = x_hat.new_ones(())
                if disc_active and adaptive_adv:
                    if lam_adv_cached is None:
                        dec_mod = _unwrap(model.decoder)
                        out_layer = getattr(dec_mod, "out_conv", getattr(dec_mod, "head"))
                        last_w = out_layer.weight
                        # gs lifts grads off the fp16 underflow floor; it cancels in
                        # the ratio so its value is arbitrary. Kept modest (not 1e3)
                        # so gs*l_adv can't overflow fp16 to inf -> inf/inf = NaN.
                        gs = 1.0e1
                        rec_g = torch.autograd.grad(
                            gs * (recon_w * l_recon), last_w, retain_graph=True
                        )[0]
                        adv_g = torch.autograd.grad(gs * l_adv, last_w, retain_graph=True)[0]
                        lam_adv_cached = (
                            rec_g.float().norm() / (adv_g.float().norm() + gs * 1e-3)
                        ).clamp(0.0, adaptive_max)
                        # clamp bounds inf but passes NaN through (inf/inf at GAN
                        # onset when adv_g underflows); nan->0 is the load-bearing guard.
                        lam_adv_cached = torch.nan_to_num(
                            lam_adv_cached, nan=0.0, posinf=adaptive_max
                        ).detach()
                    lam_adv = lam_adv_cached

                loss = (
                    recon_w * l_recon
                    + wav_l1_w * l_wav
                    + jepa_w * l_jepa
                    + reg_w * reg_scale * l_reg
                    + adv_w * lam_adv * l_adv
                    + fm_w * l_fm
                    + 0.0 * p_jepa_cat.sum()
                )
                loss = loss / grad_accum

                reported_loss = (
                    recon_w * l_recon.detach()
                    + wav_l1_w * l_wav.detach()
                    + jepa_w * l_jepa.detach()
                    + reg_w * l_reg.detach()
                    + adv_w * lam_adv.detach() * l_adv.detach()
                    + fm_w * l_fm.detach()
                ) / grad_accum

            scaler.scale(loss).backward()
            total_loss = total_loss + reported_loss

            probe_ctc_loss: torch.Tensor | None = None
            probe_mid_ctc_loss: torch.Tensor | None = None
            if online_probe is not None and "orig_samples" in batch:
                probe_ctc_loss = online_probe.backward_microbatch(
                    z_a,
                    batch,
                    seg_samples=_seg_samples,
                    samples_per_frame=samples_per_frame,
                    grad_accum=grad_accum,
                    z_mid=z_mid_a,
                )
                probe_mid_ctc_loss = online_probe.last_mid_loss

            # JEPA collapse detector on z — cheap, run every microbatch. z is
            # what the decoder and downstream probes consume, so monitor it
            # directly rather than the projector output. Raw RMS values are
            # pinned ~1 by LayerNorm and carry no signal; the informative
            # quantity is diff relative to norm.
            # (Rank gauges are computed at log boundaries below, NOT here:
            # accumulating 0.0 placeholders on non-computed steps silently
            # divided every logged rank by log_interval.)
            with torch.no_grad():
                z_a_rms = z_a.pow(2).mean().sqrt()
                z_diff_rms = (z_a - z_mask).pow(2).mean().sqrt()
                z_to_norm_ratio = z_diff_rms / z_a_rms.clamp_min(1e-6)
                wav32 = wav_a.detach().float()
                output32 = x_hat_all.detach().float()
                xhat32 = x_hat.detach().float()
                input_rms = wav32.square().mean().sqrt()
                decoder_output_rms = output32.square().mean().sqrt()
                recon_rms_ratio = xhat32.square().mean().sqrt() / input_rms.clamp_min(1.0e-6)
                decoder_tanh_saturation_frac = (
                    output32.abs() >= _TANH_SATURATION_ABS
                ).float().mean()
                # Live batch SI-SDR (dB) on global-0 reconstruction
                ref_zm = wav32 - wav32.mean(dim=-1, keepdim=True)
                est_zm = xhat32 - xhat32.mean(dim=-1, keepdim=True)
                ref_energy = ref_zm.square().sum(dim=-1, keepdim=True).clamp_min(1.0e-8)
                proj = ((est_zm * ref_zm).sum(dim=-1, keepdim=True) / ref_energy) * ref_zm
                sig_energy = proj.square().sum(dim=-1).clamp_min(1.0e-8)
                noise_energy = (est_zm - proj).square().sum(dim=-1).clamp_min(1.0e-8)
                recon_sisdr_db = (10.0 * torch.log10(sig_energy / noise_energy)).mean()

            mb_step_stats = {
                ("l_stft" if recon_type == "stft" else "l_mel"): l_recon.detach(),
                "l_wav": l_wav.detach(),
                "recon/sisdr_db": recon_sisdr_db,
                "l_jepa": l_jepa.detach(),
                "z_diff_rms": z_diff_rms.detach(),
                "z_to_norm_ratio": z_to_norm_ratio.detach(),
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
            if probe_ctc_loss is not None:
                mb_step_stats["probe/online_ctc_loss"] = probe_ctc_loss
            if probe_mid_ctc_loss is not None:
                mb_step_stats["probe/mid_online_ctc_loss"] = probe_mid_ctc_loss
            if disc is not None:
                mb_step_stats["l_adv"] = l_adv.detach()
                mb_step_stats["l_fm"] = l_fm.detach()
                if disc_active and adaptive_adv:
                    mb_step_stats["lam_adv"] = lam_adv.detach()
                if loss_d is not None:
                    mb_step_stats["l_disc"] = loss_d.detach()

            # Active recon breakdown (stft_* or mel_*) — primary diagnostic.
            if recon_type == "mel":
                mb_step_stats.update({k: v.detach() for k, v in recon_stats.items()})

            # STFT log-magnitude metric (ablation comparison), logged in BOTH recon
            # modes but only after recon_log_start_step, so early noisy steps stay
            # out of the curves.
            if step >= recon_log_start:
                if recon_type == "mel":
                    _, stft_ps = stft_fn(x_hat, wav_a, return_per_sample=True)
                    stft_stats = {k: v.mean().detach() for k, v in stft_ps.items()}
                else:
                    stft_stats = recon_stats
                mb_step_stats.update({k: v.detach() for k, v in stft_stats.items()})
            mb_step_stats.update({k: v.detach() for k, v in reg_stats.items()})

            for k, v in mb_step_stats.items():
                accum_sums[k] = accum_sums.get(k, torch.zeros((), device=device)) + v.detach()
                accum_counts[k] = accum_counts.get(k, 0) + 1
            mb_max_stats = {
                "input_rms_max": input_rms,
                "input_peak": wav32.abs().amax(),
                "decoder_output_rms_max": decoder_output_rms,
                "decoder_output_peak": output32.abs().amax(),
                "decoder_tanh_saturation_frac_max": decoder_tanh_saturation_frac,
            }
            for k, v in mb_max_stats.items():
                previous = interval_maxes.get(k)
                interval_maxes[k] = (
                    v.detach()
                    if previous is None
                    else torch.maximum(previous, v.detach())
                )

        if online_probe is not None:
            online_probe.step(distributed=is_dist)

        accum_sums["loss"] = (
            accum_sums.get("loss", torch.zeros((), device=device))
            + total_loss.detach()
        )
        accum_counts["loss"] = accum_counts.get("loss", 0) + 1
        accum_sums["objective/total"] = (
            accum_sums.get("objective/total", torch.zeros((), device=device))
            + total_loss.detach()
        )
        accum_counts["objective/total"] = accum_counts.get("objective/total", 0) + 1

        # Unscale on every step so the decoder diagnostic is always the true
        # pre-clip gradient norm. The snapshot is limited to log-boundary steps:
        # it measures the actual post-optimizer parameter delta without imposing
        # a full decoder copy on every training step.
        scaler.unscale_(optimizer)
        if optimizer_dec is not None:
            scaler.unscale_(optimizer_dec)
        tracked_modules = {
            name: _unwrap(getattr(model, name))
            for name in (*repr_module_names, "decoder")
        }
        module_grad_norms = {
            name: module_grad_norm(module)
            for name, module in tracked_modules.items()
        }
        total_grad_norm = torch.stack(list(module_grad_norms.values())).square().sum().sqrt()
        repr_grad_norm = torch.stack(
            [module_grad_norms[n] for n in repr_module_names]
        ).square().sum().sqrt()
        finite_grad = parameters_have_finite_grads(model.parameters())
        is_finite_grad = bool(finite_grad.item())
        if not is_finite_grad:
            nonfinite_grad_total += 1
        decoder_grad_norm = module_grad_norms["decoder"]
        if optimizer_dec is not None:
            repr_clip_applied = bool(
                is_finite_grad and grad_clip and grad_clip > 0 and repr_grad_norm.item() > grad_clip
            )
            dec_clip_applied = bool(
                is_finite_grad and dec_grad_clip and dec_grad_clip > 0 and decoder_grad_norm.item() > dec_grad_clip
            )
            clip_applied = repr_clip_applied or dec_clip_applied
        else:
            repr_clip_applied = bool(
                is_finite_grad and grad_clip and grad_clip > 0 and total_grad_norm.item() > grad_clip
            )
            dec_clip_applied = repr_clip_applied
            clip_applied = repr_clip_applied

        # Only accumulate finite pre-clip grad norms so skipped FP16 GradScaler
        # overflow checks never inject Inf/NaN dots into grad-norm charts
        # (overflows remain tracked in nonfinite_grad_total / skipped_update_fraction).
        def _record_grad_norm(sum_key: str, max_key: str, norm_tensor: torch.Tensor) -> None:
            accum_sums.setdefault(sum_key, torch.zeros((), device=device))
            accum_counts.setdefault(sum_key, 0)
            interval_maxes.setdefault(max_key, torch.zeros((), device=device))
            if is_finite_grad and bool(torch.isfinite(norm_tensor).item()):
                val = norm_tensor.detach()
                accum_sums[sum_key] = accum_sums[sum_key] + val
                accum_counts[sum_key] += 1
                interval_maxes[max_key] = torch.maximum(interval_maxes[max_key], val)

        _record_grad_norm("decoder_grad_norm", "decoder_grad_norm_max", decoder_grad_norm)
        for module_name, norm in module_grad_norms.items():
            key = f"optim/{module_name}_grad_norm_preclip"
            _record_grad_norm(key, f"{key}_max", norm)
        _record_grad_norm(
            "optim/total_grad_norm_preclip",
            "optim/total_grad_norm_preclip_max",
            total_grad_norm,
        )
        for key, value in {
            "optim/clip_fraction": float(clip_applied),
            "optim/repr_clip_fraction": float(repr_clip_applied),
            "optim/decoder_clip_fraction": float(dec_clip_applied),
            "amp/skipped_update_fraction": 0.0,
        }.items():
            tensor_value = torch.tensor(value, device=device)
            accum_sums[key] = accum_sums.get(key, torch.zeros((), device=device)) + tensor_value
            accum_counts[key] = accum_counts.get(key, 0) + 1
        module_before_step = (
            {
                name: snapshot_trainable_parameters(module)
                for name, module in tracked_modules.items()
            }
            if will_log
            else None
        )
        mhc_boundary_stats = (
            # Capture gradients before clip/step; matrix/parameter values are the
            # values that produced this boundary update.
            mhc_diagnostics(tracked_modules["encoder"]) if will_log else None
        )

        # Optimize generator (representation branch + decoder).
        # Under FP16 with separate optimizers, keep updates atomic: if either branch
        # has non-finite grads, only call scaler.step() on the non-finite branch(es)
        # so GradScaler backs off without asymmetrically stepping the other branch.
        if optimizer_dec is not None:
            if grad_clip and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(repr_params, grad_clip)
            if dec_grad_clip and dec_grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(dec_params, dec_grad_clip)
        elif grad_clip and grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        lr_used = float(optimizer.param_groups[0]["lr"])
        dec_lr_used = (
            float(optimizer_dec.param_groups[0]["lr"])
            if optimizer_dec is not None
            else lr_used
        )
        scaler_scale_before = float(scaler.get_scale()) if scaler.is_enabled() else 1.0
        if optimizer_dec is not None and scaler.is_enabled() and not bool(finite_grad.item()):
            repr_finite = bool(parameters_have_finite_grads(repr_params).item())
            dec_finite = bool(parameters_have_finite_grads(dec_params).item())
            if not repr_finite:
                scaler.step(optimizer)
            if not dec_finite:
                scaler.step(optimizer_dec)
        else:
            scaler.step(optimizer)
            if optimizer_dec is not None and run_decoder:
                scaler.step(optimizer_dec)
        scaler.update()
        scaler_scale_after = float(scaler.get_scale()) if scaler.is_enabled() else 1.0
        amp_update_skipped = scaler.is_enabled() and scaler_scale_after < scaler_scale_before
        if amp_update_skipped:
            amp_skipped_updates_total += 1
            # Replace the placeholder inserted above for this optimizer step.
            accum_sums["amp/skipped_update_fraction"].add_(1.0)
        module_update_norms = (
            {
                name: module_update_norm(module, module_before_step[name])
                for name, module in tracked_modules.items()
            }
            if module_before_step is not None
            else None
        )

        # Optimize discriminator (only once the GAN path is active)
        if optimizer_d is not None and step >= adv_start:
            if grad_clip and grad_clip > 0:
                scaler_d.unscale_(optimizer_d)
                torch.nn.utils.clip_grad_norm_(disc.parameters(), grad_clip)
            scaler_d.step(optimizer_d)
            scaler_d.update()

        step += 1
        interval_optimizer_steps += 1
        if not amp_update_skipped:
            scheduler.step()
            if scheduler_dec is not None:
                scheduler_dec.step()

        # Embedding similarity probe: encode the last microbatch clean and
        # augmented (global-recipe aug, eval mode, no grad), then compare
        # same-utterance pairs against shifted (different-utterance) pairs at
        # frame and utterance level. pos ≪ neg means the encoder identifies
        # the same audio under augmentation while keeping utterances apart;
        # contrast (neg/pos) drifting toward 1 means collapse or aug-sensitivity.
        if step % cfg.train.probe_interval_steps == 0:
            model.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                z_clean = _unwrap(model.encoder)(_unwrap(model.frontend)(wav_a)).float()
                z_aug = _unwrap(model.encoder)(
                    _unwrap(model.frontend)(apply_waveform_augment(wav_a, dcfg.sample_rate, aug_global_cfg))
                ).float()
                z_clean = _all_gather_batch(z_clean, world_size)
                z_aug = _all_gather_batch(z_aug, world_size)
            if is_main:
                pos_frame = (z_clean - z_aug).pow(2).mean()
                neg_frame = (z_clean - z_aug.roll(1, dims=0)).pow(2).mean()
                zc_utt = z_clean.mean(dim=2)
                za_utt = z_aug.mean(dim=2)
                pos_utt = (zc_utt - za_utt).pow(2).mean()
                neg_utt = (zc_utt - za_utt.roll(1, dims=0)).pow(2).mean()
                probe_row: dict[str, Any] = {
                    "step": step,
                    "sim/pos_frame_mse": pos_frame.item(),
                    "sim/neg_frame_mse": neg_frame.item(),
                    "sim/frame_contrast": (neg_frame / pos_frame.clamp_min(1e-8)).item(),
                    "sim/pos_utt_mse": pos_utt.item(),
                    "sim/neg_utt_mse": neg_utt.item(),
                    "sim/utt_contrast": (neg_utt / pos_utt.clamp_min(1e-8)).item(),
                }
                if online_probe is not None and online_probe.val_items:
                    probe_row.update(
                        online_probe.evaluate(
                            frontend=_unwrap(model.frontend),
                            encoder=_unwrap(model.encoder),
                            samples_per_frame=samples_per_frame,
                            amp_dtype=amp_dtype,
                            use_amp=use_amp,
                        )
                    )
                jsonl.log(probe_row)
                if wb is not None:
                    wb.log(probe_row, step=step)
            model.train()

        if step % log_interval == 0:
            if is_dist and online_probe is not None:
                for _probe_key in ("probe/online_ctc_loss", "probe/mid_online_ctc_loss"):
                    has_ctc = torch.tensor(
                        [1 if _probe_key in accum_sums else 0],
                        device=device,
                        dtype=torch.int64,
                    )
                    dist.all_reduce(has_ctc, op=dist.ReduceOp.MAX)
                    if int(has_ctc.item()) > 0 and _probe_key not in accum_sums:
                        accum_sums[_probe_key] = torch.zeros((), device=device)
                        accum_counts[_probe_key] = 0
            log_stats = _reduce_metric_totals(
                accum_sums,
                accum_counts,
                distributed=is_dist,
                device=device,
            )
            log_stats.update(
                _reduce_metric_maxes(
                    interval_maxes,
                    distributed=is_dist,
                )
            )
            accum_sums.clear()
            accum_counts.clear()
            interval_maxes.clear()

            model.eval()
            with torch.no_grad(), torch.amp.autocast(
                "cuda", dtype=amp_dtype, enabled=use_amp
            ):
                # z is encoded from the unaugmented source waveform with the
                # just-updated checkpoint weights.
                z_diag = _unwrap(model.encoder)(
                    _unwrap(model.frontend)(wav_a)
                ).float()
                z32 = _all_gather_batch(z_diag, world_size)
                # p is the detached, training-mode population actually consumed
                # by VISReg for the boundary update (all sampled views/frames).
                p32 = _all_gather_batch(sig_flat.detach().float(), world_size)
                p_utt = _all_gather_batch(
                    p_reg_all[:B].detach().float().mean(dim=2), world_size
                )
                p_g0_btp = _all_gather_batch(
                    p_reg_all[:B].detach().float().permute(0, 2, 1).contiguous(), world_size
                )
            model.train()

            if is_main:
                assert module_update_norms is not None
                assert mhc_boundary_stats is not None
                with torch.no_grad():
                    z_frames = z32.permute(0, 2, 1).reshape(-1, z32.size(1))
                    z_res = (z32 - z32.mean(dim=2, keepdim=True)).permute(0, 2, 1).reshape(-1, z32.size(1))
                    log_stats["z_rank"] = _participation_ratio(z_frames).item()
                    log_stats["z_rank_utt"] = _participation_ratio(z32.mean(dim=2)).item()
                    log_stats["z_rank_res"] = _participation_ratio(z_res).item()
                    log_stats["p_rank_utt"] = _participation_ratio(p_utt).item()
                    if p_g0_btp.size(0) >= 2 and p_g0_btp.size(1) > 0:
                        log_stats["p_rank_per_t"] = (
                            torch.stack(
                                [
                                    _participation_ratio(p_g0_btp[:, t, :])
                                    for t in range(p_g0_btp.size(1))
                                ]
                            )
                            .mean()
                            .item()
                        )
                    if p_g0_btp.size(1) >= 2:
                        p_res = (
                            p_g0_btp - p_g0_btp.mean(dim=1, keepdim=True)
                        ).reshape(-1, p_g0_btp.size(2))
                        log_stats["p_rank_res"] = _participation_ratio(p_res).item()
                    if z32.size(2) > 3:
                        log_stats["latent/z/lag3_corr"] = _lag_autocorr(
                            z32.permute(0, 2, 1), lag=3
                        )
                    if p_g0_btp.size(1) > 3:
                        log_stats["projector/p/lag3_corr"] = _lag_autocorr(
                            p_g0_btp, lag=3
                        )
                    log_stats.update(
                        representation_distribution_stats(z_frames, prefix="latent/z")
                    )
                    log_stats.update(
                        representation_distribution_stats(p32, prefix="projector/p")
                    )
                    log_stats.update(mhc_boundary_stats)

                interval_end_time = time.monotonic()
                interval_seconds = max(interval_end_time - interval_start_time, 1.0e-12)
                effective_batch_size = cfg.train.batch_size * grad_accum * world_size
                audio_samples_in_interval = (
                    interval_optimizer_steps
                    * effective_batch_size
                    * int(math.ceil(dcfg.segment_seconds * dcfg.sample_rate))
                )
                log_stats.update({
                    "optim/decoder_lr": dec_lr_used,
                    "optim/clip_applied": float(clip_applied),
                    "optim/finite_grad": float(finite_grad.item()),
                    "optim/nonfinite_grad_total": nonfinite_grad_total,
                    "amp/scale": scaler_scale_after,
                    "amp/skipped_updates_total": amp_skipped_updates_total,
                    "runtime/elapsed_wall_seconds": interval_end_time - start_time,
                    "throughput/optimizer_steps_per_second": interval_optimizer_steps / interval_seconds,
                    "throughput/audio_samples_per_second": audio_samples_in_interval / interval_seconds,
                    "resource/source_audio_hours_processed": (
                        step * effective_batch_size * dcfg.segment_seconds / 3600.0
                    ),
                    "resource/cuda_allocated_bytes": torch.cuda.memory_allocated(device),
                    "resource/cuda_reserved_bytes": torch.cuda.memory_reserved(device),
                    "resource/cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                    "resource/cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
                })
                for module_name, update_norm in module_update_norms.items():
                    log_stats[f"optim/{module_name}_update_norm"] = update_norm.item()
                row: dict[str, Any] = {
                    "step": step,
                    "lr": lr_used,
                    "decoder_update_norm": module_update_norms["decoder"].item(),
                    **log_stats,
                }
                if dcfg.backend == "tar":
                    assert isinstance(train_ds, PackedTarDataset)
                    row["data_epoch"] = data_epoch
                    for assignment in train_ds.epoch_assignment_summary(data_epoch):
                        prefix = (
                            f"packed/rank{assignment['rank']}_worker{assignment['worker']}"
                        )
                        row[f"{prefix}/shard_ids"] = ",".join(assignment["shard_ids"])
                        row[f"{prefix}/shard_count"] = assignment["shard_count"]
                        row[f"{prefix}/assigned_samples"] = assignment["assigned_samples"]
                        row[f"{prefix}/selected_samples"] = assignment["selected_samples"]

                jsonl.log(row)
                if wb is not None:
                    wb.log(row, step=step)
                interval_start_time = interval_end_time
            interval_optimizer_steps = 0

        if is_main and step % cfg.train.save_interval_steps == 0:
            # Step-tagged so a later collapse still leaves usable checkpoints
            # to roll back to / post-mortem; last.pt stays the resume target.
            step_ckpt = ckpt_dir / f"step_{step:06d}.pt"
            save_checkpoint(
                str(step_ckpt),
                step=step,
                data_epoch=data_epoch if dcfg.backend == "tar" else None,
                model=model,
                optimizer=optimizer,
                optimizer_dec=optimizer_dec,
                scaler=scaler if scaler.is_enabled() else None,
                cfg=cfg,
                disc=disc,
                optimizer_d=optimizer_d,
                scaler_d=scaler_d if (scaler_d is not None and scaler_d.is_enabled()) else None,
                online_probe=online_probe,
                diagnostic_counters={
                    "amp_skipped_updates_total": amp_skipped_updates_total,
                    "nonfinite_grad_total": nonfinite_grad_total,
                },
            )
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
                        config_name=args.config,
                        run_id=run_id,
                    )

                hf_upload_executor.submit(_bg_publish)

        if prof is not None:
            prof.step()

    if prof is not None:
        prof.stop()

    if hf_upload_executor is not None:
        hf_upload_executor.shutdown(wait=True)

    already_saved_final = (
        step > 0
        and step % cfg.train.save_interval_steps == 0
        and not stop
        and (ckpt_dir / "last.pt").is_file()
    )
    if is_main and not already_saved_final:
        save_checkpoint(
            str(ckpt_dir / "last.pt"),
            step=step,
            data_epoch=data_epoch if dcfg.backend == "tar" else None,
            model=model,
            optimizer=optimizer,
            optimizer_dec=optimizer_dec,
            scaler=scaler if scaler.is_enabled() else None,
            cfg=cfg,
            disc=disc,
            optimizer_d=optimizer_d,
            scaler_d=scaler_d if (scaler_d is not None and scaler_d.is_enabled()) else None,
            online_probe=online_probe,
            diagnostic_counters={
                "amp_skipped_updates_total": amp_skipped_updates_total,
                "nonfinite_grad_total": nonfinite_grad_total,
            },
        )
        _maybe_publish_hf(
            cfg,
            ckpt_dir / "last.pt",
            step,
            config_name=args.config,
            run_id=run_id,
        )

    # Barrier so non-main ranks wait for rank 0's final save before tearing the
    # process group down (destroy can race a still-writing rank 0 otherwise).
    if is_dist:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
