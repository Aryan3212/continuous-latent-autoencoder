"""Clean, 100% static-XLA PyTorch/XLA trainer for paper-faithful GLaS-JEPA (arXiv:2609.37798).

Uses the exact Autoencoder (LogMelFrontend + 8-layer Conformer + 128-D linear projector)
and Fig. 3b Shuffled Marginal SIGReg from the repository, stripped of heavy per-step
diagnostic graph accumulators so XLA compiles ONCE and runs at peak TPU throughput.

Includes automatic GCS checkpoint backup and streamlined offline L4 + L8 LinCER
evaluation on the fixed unseen seed=42 dev split after step `max_steps`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config import apply_overrides, load_config
from data_loading import make_span_masks
from models.autoencoder import Autoencoder
from models.sigreg import SIGReg

SAMPLE_RATE = 16000
SEG_SAMPLES = 64000  # 4.0s @ 16 kHz -> 200 frames @ 50 Hz


def _predecode_to_mmap(data_dir: Path, mmap_path: Path, offsets_path: Path, texts_path: Path) -> None:
    if mmap_path.exists() and offsets_path.exists() and texts_path.exists():
        print(f"[mmap] Reusing existing {mmap_path}", flush=True)
        return
    manifest = data_dir / "train.jsonl"
    items: list[tuple[str, str]] = []
    with manifest.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            p = row.get("audio_filepath") or row.get("path") or row["audio_path"]
            full_p = p if os.path.isabs(p) else str(data_dir / p)
            items.append((full_p, str(row.get("text", ""))))

    print(f"[mmap] Pre-decoding {len(items):,} MP3s in 16 threads...", flush=True)
    t0 = time.perf_counter()

    def _dec(item: tuple[str, str]) -> tuple[np.ndarray, str] | None:
        p, txt = item
        try:
            x, sr = sf.read(p, dtype="float32", always_2d=False)
            if x.ndim > 1:
                x = x.mean(axis=-1)
            if sr != SAMPLE_RATE:
                t = torch.from_numpy(x).unsqueeze(0)
                x = torchaudio.functional.resample(t, sr, SAMPLE_RATE).squeeze(0).numpy()
            if len(x) < 16000:
                return None
            return np.clip(x * 32767.0, -32768.0, 32767.0).astype(np.int16), txt
        except Exception:
            return None

    chunks: list[np.ndarray] = []
    kept_texts: list[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        for res in ex.map(_dec, items):
            if res is not None:
                chunks.append(res[0])
                kept_texts.append(res[1])

    total = sum(len(c) for c in chunks)
    offsets = np.empty(len(chunks) + 1, dtype=np.int64)
    offsets[0] = 0
    mm = np.memmap(mmap_path, dtype=np.int16, mode="w+", shape=(total,))
    pos = 0
    for i, c in enumerate(chunks):
        n = len(c)
        mm[pos : pos + n] = c
        pos += n
        offsets[i + 1] = pos
    mm.flush()
    del mm
    np.savez(offsets_path, offsets=offsets)
    texts_path.write_text(json.dumps(kept_texts, ensure_ascii=False), encoding="utf-8")
    print(f"[mmap] Decoded {len(chunks):,} clips ({total * 2 / 1e9:.2f} GB) in {time.perf_counter() - t0:.1f}s.", flush=True)


def _gcs_upload(local_path: Path, gcs_uri: str) -> None:
    if not gcs_uri:
        return
    try:
        subprocess.run(["gsutil", "-q", "cp", str(local_path), gcs_uri], check=False)
    except Exception:
        pass


def _tpu_worker(rank: int, args: argparse.Namespace) -> None:
    import torch_xla
    import torch_xla.core.xla_model as xm
    import torch_xla.runtime as xr

    device = torch_xla.device()
    world_size = xr.world_size()
    is_master = rank == 0

    torch.manual_seed(42 + rank)
    rng_np = np.random.default_rng(42 + rank)

    offsets = np.load(args.offsets_path)["offsets"]
    n_clips = len(offsets) - 1
    mm = np.memmap(args.mmap_path, dtype=np.int16, mode="r", shape=(int(offsets[-1]),))
    texts: list[str] = json.loads(Path(args.texts_path).read_text(encoding="utf-8"))

    # Detached CPU online CTC probe (0% XLA graph impact!)
    from eval.common import build_charset, greedy_decode_ctc
    from jiwer import cer as jiwer_cer

    probe_charset = build_charset(texts[:20000])
    probe_vocab = {c: i for i, c in enumerate(probe_charset)}

    def _encode_text(t: str) -> list[int]:
        return [probe_vocab[c] for c in t.lower() if c in probe_vocab]

    probe_head = nn.Sequential(nn.LayerNorm(384), nn.Linear(384, len(probe_charset)))
    probe_opt = torch.optim.AdamW(probe_head.parameters(), lr=3e-3, weight_decay=1e-4)
    probe_ctc = nn.CTCLoss(blank=0, zero_infinity=True)

    cfg = load_config(args.config)
    overrides = [
        f"run.out_dir={args.out_dir}",
        f"run.wandb.name={args.run_id}",
        f"train.batch_size={args.per_core_batch_size}",
        f"train.max_steps={args.max_steps}",
        f"optim.lr={args.lr}",
        f"optim.scheduler.total_steps={args.max_steps}",
        f"optim.scheduler.warmup_steps={args.warmup_steps}",
        "loss.recon_weight=0.0",
        "loss.wav_l1_weight=0.0",
        f"loss.jepa.sum_over_dim={'true' if args.sum_over_dim else 'false'}",
        f"loss.jepa.weight={args.jepa_weight}",
        f"loss.sigreg.weight={args.sigreg_weight}",
        "loss.sigreg.global_views_only=true",
        "loss.sigreg.shuffled_marginal=true",
        f"loss.sigreg.group_size={args.per_core_batch_size}",
        "loss.sigreg.t_max=3.0",
        "aug.frontend_frame_local_mask.min_span_frames=10",
        "aug.frontend_frame_local_mask.max_span_frames=10",
        "aug.frontend_frame_local_mask.min_gap_frames=0",
    ]
    cfg = apply_overrides(cfg, overrides)

    model = Autoencoder(cfg.model).to(device)
    sigreg = SIGReg(cfg.loss.sigreg).to(device)

    repr_params = (
        list(model.frontend.parameters())
        + list(model.encoder.parameters())
        + list(model.projector.parameters())
    )
    n_params = sum(p.numel() for p in repr_params)

    lr_cpu = torch.tensor(float(args.lr), dtype=torch.float32)
    lr_tensor = lr_cpu.to(device)
    opt = torch.optim.AdamW(
        repr_params,
        lr=lr_tensor,
        betas=(0.9, 0.98),
        eps=1e-8,
        weight_decay=float(cfg.optim.weight_decay),
    )

    def _cosine_lr(step_idx: int) -> float:
        if step_idx < args.warmup_steps:
            return args.lr * float(step_idx + 1) / float(max(1, args.warmup_steps))
        prog = (step_idx - args.warmup_steps) / float(max(1, args.max_steps - args.warmup_steps))
        return args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    lr_cpu.fill_(_cosine_lr(0))
    lr_tensor.copy_(lr_cpu)

    xm.rendezvous("init_done")

    wb = None
    if is_master and os.environ.get("WANDB_API_KEY"):
        import wandb

        wb = wandb.init(
            project="continuous-latent-ae",
            name=args.run_id,
            config={
                "run_id": args.run_id,
                "arch": "glasjepa_conformer_8l_shuf_sigreg",
                "params": n_params,
                "world_size": world_size,
                "per_core_batch_size": args.per_core_batch_size,
                "global_batch_size": args.per_core_batch_size * world_size,
                "max_steps": args.max_steps,
                "lr": args.lr,
                "warmup_steps": args.warmup_steps,
                "shuffled_marginal": True,
                "group_size": args.per_core_batch_size,
                "sum_over_dim": bool(args.sum_over_dim),
                "jepa_weight": float(args.jepa_weight),
                "sigreg_weight": float(args.sigreg_weight),
                "t_max": 3.0,
            },
        )

    per_bs = args.per_core_batch_size
    global_bs = per_bs * world_size
    t_frames = 200
    mask_cfg = cfg.aug.frontend_frame_local_mask
    zeros_g = torch.zeros((per_bs, t_frames), dtype=torch.float32)

    if is_master:
        print(
            f"[tpu] world_size={world_size} | per_core_bs={per_bs} | global_bs={global_bs} | params={n_params:,}",
            flush=True,
        )

    def _sample_batch() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[str], list[bool]]:
        idxs = rng_np.integers(0, n_clips, size=per_bs)
        wav_np = np.zeros((per_bs, 1, SEG_SAMPLES), dtype=np.float32)
        valid_np = np.zeros((per_bs, t_frames), dtype=np.float32)
        batch_texts: list[str] = []
        is_uncropped: list[bool] = []
        for b, cid in enumerate(idxs):
            s0, s1 = int(offsets[cid]), int(offsets[cid + 1])
            n = s1 - s0
            batch_texts.append(texts[cid])
            if n >= SEG_SAMPLES:
                st = int(rng_np.integers(0, n - SEG_SAMPLES + 1))
                seg = mm[s0 + st : s0 + st + SEG_SAMPLES].astype(np.float32) * (1.0 / 32767.0)
                wav_np[b, 0, :] = seg
                valid_np[b, :] = 1.0
                is_uncropped.append(n <= SEG_SAMPLES + 8000)
            else:
                seg = mm[s0:s1].astype(np.float32) * (1.0 / 32767.0)
                wav_np[b, 0, : len(seg)] = seg
                vf = min(t_frames, max(1, len(seg) // 320))
                valid_np[b, :vf] = 1.0
                is_uncropped.append(True)
        local_m = make_span_masks(per_bs, t_frames, mask_cfg)  # (B, 200) float32
        enc_m = torch.cat((zeros_g, local_m), dim=0)  # (2B, 200)
        return torch.from_numpy(wav_np), enc_m, torch.from_numpy(valid_np), batch_texts, is_uncropped

    model.train()
    t_log = time.perf_counter()
    acc_loss = torch.zeros((), device=device)
    acc_jepa = torch.zeros((), device=device)
    acc_sig = torch.zeros((), device=device)
    n_acc = 0

    for step in range(1, args.max_steps + 1):
        wav_cpu, enc_mask_cpu, valid_cpu, batch_texts, is_uncropped = _sample_batch()
        cur_lr = _cosine_lr(step - 1)
        lr_cpu.fill_(cur_lr)
        lr_tensor.copy_(lr_cpu)

        wav_d = wav_cpu.to(device)
        enc_mask_d = enc_mask_cpu.to(device)
        valid_d = valid_cpu.to(device)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("xla", dtype=torch.bfloat16):
            wav_cat = torch.cat((wav_d, wav_d), dim=0)
            h0_cat = model.frontend(wav_cat)  # (2B, 512, 200)
            z_cat = model.encoder(h0_cat, frame_mask=enc_mask_d)  # (2B, 384, 200)
            p_cat = model.projector(z_cat)  # (2B, 128, 200)

        with torch.amp.autocast("xla", enabled=False):
            p32 = p_cat.float()
            p_g = p32[:per_bs]  # (B, 128, 200)
            p_l = p32[per_bs:]  # (B, 128, 200)

            # GLaS-JEPA Eq. 1: masked MSE with stop_grad target
            mask_l = enc_mask_d[per_bs:] * valid_d  # (B, 200)
            if args.sum_over_dim:
                diff_sq = (p_l - p_g.detach()).square().sum(dim=1)  # (B, 200)
            else:
                diff_sq = (p_l - p_g.detach()).square().mean(dim=1)  # (B, 200)
            l_jepa = (diff_sq * mask_l).sum() / mask_l.sum().clamp_min(1.0)

            # GLaS-JEPA Fig. 3b: Shuffled Marginal SIGReg on global views only
            sig_flat = p_g.permute(2, 0, 1).reshape(-1, p_g.size(1))  # (200*B, 128)
            l_sig = sigreg(sig_flat, step=step)

            loss = float(args.jepa_weight) * l_jepa + float(args.sigreg_weight) * l_sig

        loss.backward()
        torch.nn.utils.clip_grad_norm_(repr_params, 4.0)
        xm.optimizer_step(opt, barrier=False)

        acc_loss = acc_loss + loss.detach().float()
        acc_jepa = acc_jepa + l_jepa.detach().float()
        acc_sig = acc_sig + l_sig.detach().float()
        n_acc += 1
        torch_xla.sync()

        if step in (1, 2, 10) or step % 50 == 0 or step == args.max_steps:
            l_val = float(acc_loss.item()) / max(1, n_acc)
            j_val = float(acc_jepa.item()) / max(1, n_acc)
            s_val = float(acc_sig.item()) / max(1, n_acc)
            acc_loss = torch.zeros((), device=device)
            acc_jepa = torch.zeros((), device=device)
            acc_sig = torch.zeros((), device=device)
            dt = max(1e-6, time.perf_counter() - t_log)
            sps = n_acc / dt
            n_acc = 0
            t_log = time.perf_counter()

            # Detached CPU online CTC probe + lag3 + eff_rank (0% XLA graph impact)
            diag_str = ""
            extra_wb: dict[str, float] = {}
            if is_master and step % 50 == 0:
                zg = z_cat[:per_bs].detach().float().cpu()  # (B, 384, 200)
                keep = [
                    i for i, (ok, t) in enumerate(zip(is_uncropped, batch_texts))
                    if ok and len(t.strip()) >= 2
                ]
                if keep:
                    xb = zg[keep].transpose(1, 2).contiguous()  # (K, 200, 384)
                    in_lens = valid_cpu[keep].sum(dim=-1).long().clamp_min(1)
                    tgts = [torch.tensor(_encode_text(batch_texts[i]), dtype=torch.long) for i in keep]
                    t_lens = torch.tensor([len(t) for t in tgts], dtype=torch.long)
                    valid_k = [j for j, tl in enumerate(t_lens.tolist()) if 0 < tl < int(in_lens[j])]
                    if valid_k:
                        xb_v = xb[valid_k]
                        in_v = in_lens[valid_k]
                        tgts_v = [tgts[j] for j in valid_k]
                        tl_v = torch.tensor([len(t) for t in tgts_v], dtype=torch.long)
                        probe_head.train()
                        lp = probe_head(xb_v).log_softmax(dim=-1)
                        p_loss = probe_ctc(lp.transpose(0, 1), torch.cat(tgts_v), in_v, tl_v)
                        if torch.isfinite(p_loss):
                            probe_opt.zero_grad()
                            p_loss.backward()
                            torch.nn.utils.clip_grad_norm_(probe_head.parameters(), 5.0)
                            probe_opt.step()
                            extra_wb["probe/online_ctc_loss"] = float(p_loss.item())
                            if step == 50 or step % 250 == 0 or step == args.max_steps:
                                refs = [batch_texts[keep[j]] for j in valid_k]
                                hyps = greedy_decode_ctc(lp.detach(), probe_charset, in_v.tolist())
                                p_cer = float(jiwer_cer(refs, hyps))
                                extra_wb["probe/online_cer"] = p_cer
                                diag_str += f" ctc={float(p_loss.item()):.2f} pCER={p_cer:.3f}"
                if step == 50 or step % 250 == 0 or step == args.max_steps:
                    with torch.no_grad():
                        a = zg[:, :, :-3]
                        b = zg[:, :, 3:]
                        a = a - a.mean(dim=-1, keepdim=True)
                        b = b - b.mean(dim=-1, keepdim=True)
                        lag3 = float(((a * b).sum(dim=-1) / (a.norm(dim=-1) * b.norm(dim=-1)).clamp_min(1e-6)).mean().item())
                        zf = zg.permute(0, 2, 1).reshape(-1, zg.size(1))[:2048]
                        zf = zf - zf.mean(dim=0, keepdim=True)
                        svals = torch.linalg.svdvals(zf)
                        eigs = (svals.square() / max(1, zf.size(0) - 1)).clamp_min(1e-12)
                        eff_rank = float((eigs.sum().square() / eigs.square().sum()).item())
                        extra_wb["diag/lag3_corr"] = lag3
                        extra_wb["diag/effective_rank"] = eff_rank
                        diag_str += f" lag3={lag3:.3f} erank={eff_rank:.1f}"

            if is_master:
                if step in (1, 2, 10, 50) or step % 250 == 0 or step == args.max_steps:
                    print(
                        f"[step {step:5d}/{args.max_steps}] loss={l_val:.3f} jepa={j_val:.2f} "
                        f"sig={s_val:.3f} lr={cur_lr:.2e} sps={sps:.2f}{diag_str}",
                        flush=True,
                    )
                if wb is not None:
                    wb.log(
                        {
                            "loss": l_val,
                            "l_jepa": j_val,
                            "l_sig": s_val,
                            "lr": cur_lr,
                            "throughput/optimizer_steps_per_second": sps,
                            "resource/source_audio_hours_processed": step * global_bs * 4.0 / 3600.0,
                            **extra_wb,
                        },
                        step=step,
                    )

        if step % args.save_every == 0 or step == args.max_steps:
            xm.rendezvous(f"save_{step}")
            if is_master:
                ckpt_local = Path(args.out_dir) / "last.pt"
                state_cpu = {
                    "step": step,
                    "config": cfg.model_dump(),
                    "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                }
                torch.save(state_cpu, ckpt_local)
                print(f"[save] Saved {ckpt_local} @ step {step}", flush=True)
                if args.gcs_ckpt_uri:
                    _gcs_upload(ckpt_local, f"{args.gcs_ckpt_uri.rstrip('/')}/last.pt")
                    if step == args.max_steps:
                        _gcs_upload(ckpt_local, f"{args.gcs_ckpt_uri.rstrip('/')}/step_{step}.pt")
            xm.rendezvous(f"save_done_{step}")

    if is_master and wb is not None:
        wb.finish()


def _run_fast_eval_cpu(ckpt_path: Path, eval_cache_path: Path, run_id: str) -> dict:
    from jiwer import cer as jiwer_cer, wer as jiwer_wer
    from eval.common import build_charset, greedy_decode_ctc

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    from schema import Config

    cfg = Config.model_validate(state["config"])
    model = Autoencoder(cfg.model).to(device)
    model.load_state_dict(state["model"])
    model.eval()

    cache = torch.load(eval_cache_path, map_location="cpu", weights_only=False)
    rows_tr, wavs_tr = cache["rows_tr"], cache["wavs_tr"]
    rows_de, wavs_de = cache["rows_de"], cache["wavs_de"]
    text_tr = [r["text"] for r in rows_tr]
    text_de = [r["text"] for r in rows_de]
    charset = build_charset(text_tr)
    vocab = {c: i for i, c in enumerate(charset)}

    def _extract(wavs: list[np.ndarray], bs: int = 16) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        n = len(wavs)
        f4_list: list[torch.Tensor] = [None] * n  # type: ignore[list-item]
        f8_list: list[torch.Tensor] = [None] * n  # type: ignore[list-item]
        with torch.no_grad():
            for s in range(0, n, bs):
                idx = list(range(s, min(n, s + bs)))
                ws = [torch.from_numpy(wavs[i].astype(np.float32) * (1.0 / 32767.0)) for i in idx]
                max_len = max(w.numel() for w in ws)
                # Pad to multiple of 320 for clean frontend stride alignment
                max_len = ((max_len + 319) // 320) * 320
                xb = torch.zeros(len(idx), 1, max_len, dtype=torch.float32, device=device)
                for b, w in enumerate(ws):
                    xb[b, 0, : w.numel()] = w.to(device)
                h0 = model.frontend(xb)
                _, layer_outs = model.encoder(h0, return_all_layers=True)
                l4 = layer_outs[3].transpose(1, 2).to("cpu", dtype=torch.float16)  # (B, T, 384)
                l8 = layer_outs[7].transpose(1, 2).to("cpu", dtype=torch.float16)  # (B, T, 384)
                for b, i in enumerate(idx):
                    vf = min(l4.size(1), max(1, ws[b].numel() // 320))
                    f4_list[i] = l4[b, :vf].contiguous()
                    f8_list[i] = l8[b, :vf].contiguous()
        return f4_list, f8_list

    t0 = time.perf_counter()
    print(f"[eval] Extracting L4 + L8 features for {len(wavs_tr)} train + {len(wavs_de)} dev clips on {device}...", flush=True)
    tr_l4, tr_l8 = _extract(wavs_tr)
    de_l4, de_l8 = _extract(wavs_de)
    print(f"[eval] Extracted in {time.perf_counter() - t0:.1f}s.", flush=True)

    def _run_lin_probe(feats_tr: list[torch.Tensor], feats_de: list[torch.Tensor]) -> dict:
        torch.manual_seed(42)
        d = feats_tr[0].size(-1)
        head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, len(charset))).to(device)
        opt = torch.optim.AdamW(head.parameters(), lr=3e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=3000, eta_min=1.5e-4)
        ctc = nn.CTCLoss(blank=0, zero_infinity=True)
        rng = np.random.default_rng(42)
        targets_tr = [torch.tensor([vocab[c] for c in t.lower() if c in vocab], dtype=torch.long) for t in text_tr]
        valid_ids = [i for i, t in enumerate(targets_tr) if 0 < len(t) < feats_tr[i].size(0)]
        head.train()
        for _step in range(3000):
            idx = rng.choice(valid_ids, size=32, replace=False)
            lens = torch.tensor([feats_tr[i].size(0) for i in idx], dtype=torch.long)
            tmax = int(lens.max())
            xb = torch.zeros(len(idx), tmax, d, dtype=torch.float32)
            for b, i in enumerate(idx):
                xb[b, : feats_tr[i].size(0)] = feats_tr[i].float()
            tgts = [targets_tr[i] for i in idx]
            t_lens = torch.tensor([len(t) for t in tgts], dtype=torch.long)
            t_cat = torch.cat(tgts)
            lp = head(xb.to(device)).float().log_softmax(dim=-1).transpose(0, 1).cpu()
            loss = ctc(lp, t_cat, lens, t_lens)
            if torch.isfinite(loss):
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 5.0)
                opt.step()
            sched.step()
        head.eval()
        hyps = [""] * len(feats_de)
        with torch.no_grad():
            for s in range(0, len(feats_de), 32):
                idx = list(range(s, min(s + 32, len(feats_de))))
                lens = torch.tensor([feats_de[i].size(0) for i in idx], dtype=torch.long)
                tmax = int(lens.max())
                xb = torch.zeros(len(idx), tmax, d, dtype=torch.float32)
                for b, i in enumerate(idx):
                    xb[b, : feats_de[i].size(0)] = feats_de[i].float()
                lp = head(xb.to(device)).float().log_softmax(dim=-1).cpu()
                for oi, h in zip(idx, greedy_decode_ctc(lp, charset, lens.tolist())):
                    hyps[oi] = h
        return {
            "dev_cer": round(float(jiwer_cer(text_de, hyps)), 4),
            "dev_wer": round(float(jiwer_wer(text_de, hyps)), 4),
            "nonempty": round(sum(1 for h in hyps if h.strip()) / len(hyps), 4),
        }

    res_l4 = _run_lin_probe(tr_l4, de_l4)
    res_l8 = _run_lin_probe(tr_l8, de_l8)
    print(f"[eval] {run_id} L4 LinCER = {res_l4['dev_cer']:.4f} (nonempty={res_l4['nonempty']:.2f})", flush=True)
    print(f"[eval] {run_id} L8 LinCER = {res_l8['dev_cer']:.4f} (nonempty={res_l8['nonempty']:.2f})", flush=True)
    return {"run_id": run_id, "step": int(state.get("step", -1)), "linear_L4": res_l4, "linear_L8": res_l8}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/v3_6_subset_mvct_50hz.yaml")
    p.add_argument("--run-id", default="v3_8-glasjepa-shuf-tpu-15k")
    p.add_argument("--data-dir", default="/tmp/50h_v3_6")
    p.add_argument("--out-dir", default="/tmp/runs/v3_8-glasjepa-shuf-tpu-15k")
    p.add_argument("--eval-cache", default="/tmp/seed42_3400.pt")
    p.add_argument("--gcs-ckpt-uri", default="")
    p.add_argument("--max-steps", type=int, default=15000)
    p.add_argument("--per-core-batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup-steps", type=int, default=2000)
    p.add_argument("--save-every", type=int, default=3000)
    p.add_argument("--jepa-weight", type=float, default=0.90)
    p.add_argument("--sigreg-weight", type=float, default=0.10)
    p.add_argument("--sum-over-dim", action="store_true")
    p.add_argument("--eval-only", action="store_true")
    args = p.parse_args()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    args.mmap_path = str(Path(args.data_dir) / "train_pcm16.mmap")
    args.offsets_path = str(Path(args.data_dir) / "train_pcm16_offsets.npz")
    args.texts_path = str(Path(args.data_dir) / "train_texts.json")

    if not args.eval_only:
        _predecode_to_mmap(Path(args.data_dir), Path(args.mmap_path), Path(args.offsets_path), Path(args.texts_path))
        import torch_xla.distributed.xla_multiprocessing as xmp

        xmp.spawn(_tpu_worker, args=(args,), start_method="spawn")

    if Path(args.eval_cache).exists() and (Path(args.out_dir) / "last.pt").exists():
        if not args.eval_only:
            subprocess.check_call(
                [sys.executable, __file__, "--eval-only", "--run-id", args.run_id, "--out-dir", args.out_dir, "--eval-cache", args.eval_cache]
            )
        else:
            res = _run_fast_eval_cpu(Path(args.out_dir) / "last.pt", Path(args.eval_cache), args.run_id)
            out_json = Path(args.out_dir) / "eval_summary.json"
            out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
            print("[eval] Summary:", json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
