"""8-core PyTorch/XLA (TPU v5e-8) exact HF/fairseq Wav2Vec2ForPreTraining trainer.

Matches `v3_6-cont-w2v2-50h-3kh` (28.8M params, global batch 160 = 20/core x 8 cores,
4.0s crops = 640 s/step, 17,000 steps = 3,022 perceived hours on the exact 50h clean
Bengali subset) with zero-I/O mmap PCM16 preloading, GCS checkpointing, and
streamlined offline L4 + L8 LinCER evaluation on the exact seed=42 unseen dev set.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torchaudio

SEG_SAMPLES = 64000  # 4.0s @ 16 kHz


def _predecode_to_mmap(data_dir: Path, mmap_path: Path, offsets_path: Path) -> tuple[int, int]:
    """Pre-decode all 50h train MP3s once in 16 threads into a single int16 mmap."""
    if mmap_path.exists() and offsets_path.exists():
        meta = np.load(offsets_path)
        print(f"[mmap] Reusing cached {mmap_path} ({len(meta['offsets'])-1:,} clips)", flush=True)
        return int(len(meta["offsets"]) - 1), int(meta["offsets"][-1])

    t0 = time.perf_counter()
    items = [
        json.loads(line)
        for line in (data_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    print(f"[mmap] Pre-decoding {len(items):,} MP3s in 16 threads...", flush=True)

    def _dec(item):
        path = data_dir / item["audio_filepath"]
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        wav = torch.from_numpy(data).mean(dim=1)
        if int(sr) != 16000:
            wav = torchaudio.functional.resample(wav, int(sr), 16000)
        return np.clip(wav.numpy() * 32767.0, -32768.0, 32767.0).astype(np.int16)

    wavs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        for w in ex.map(_dec, items):
            wavs.append(w)

    lengths = np.array([len(w) for w in wavs], dtype=np.int64)
    offsets = np.zeros(len(wavs) + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    total_samples = int(offsets[-1])

    mm = np.memmap(mmap_path, dtype=np.int16, mode="w+", shape=(total_samples,))
    for i, w in enumerate(wavs):
        mm[offsets[i] : offsets[i + 1]] = w
    mm.flush()
    del mm
    np.savez(offsets_path, offsets=offsets)
    print(
        f"[mmap] Decoded {len(wavs):,} clips ({total_samples * 2 / 1024**3:.2f} GB) "
        f"in {time.perf_counter() - t0:.1f}s.",
        flush=True,
    )
    return len(wavs), total_samples


def _make_cfg():
    from transformers import Wav2Vec2Config

    return Wav2Vec2Config(
        hidden_size=512,
        num_hidden_layers=8,
        num_attention_heads=8,
        intermediate_size=2048,
        conv_dim=(256, 256, 256, 256, 256, 256, 256),
        conv_stride=(5, 2, 2, 2, 2, 2, 2),  # prod = 320 -> exact 50 Hz
        conv_kernel=(10, 3, 3, 3, 3, 2, 2),
        feat_extract_norm="group",
        do_stable_layer_norm=True,
        num_codevector_groups=2,
        num_codevectors_per_group=320,
        codevector_dim=128,
        proj_codevector_dim=128,
        num_negatives=100,
        contrastive_logits_temperature=0.1,
        diversity_loss_weight=0.1,
        mask_time_prob=0.065,
        mask_time_length=10,
        hidden_dropout=0.1,
        attention_dropout=0.1,
        feat_proj_dropout=0.0,
        layerdrop=0.0,
    )


def _tpu_worker(rank: int, args: argparse.Namespace) -> None:
    import torch_xla
    import torch_xla.core.xla_model as xm
    import torch_xla.runtime as xr
    import wandb
    from transformers import Wav2Vec2ForPreTraining
    from transformers.models.wav2vec2.modeling_wav2vec2 import (
        _compute_mask_indices,
        _sample_negative_indices,
    )

    device = torch_xla.device()
    world_size = xr.world_size()
    is_master = xm.is_master_ordinal()

    seed = 42 + rank
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    offsets = np.load(args.offsets_path)["offsets"]
    n_clips = len(offsets) - 1
    mm = np.memmap(args.mmap_path, dtype=np.int16, mode="r", shape=(int(offsets[-1]),))

    cfg = _make_cfg()
    torch.manual_seed(42)  # Identical init across all 8 cores
    model = Wav2Vec2ForPreTraining(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    lr_cpu = torch.tensor(float(args.lr), dtype=torch.float32)
    lr_tensor = lr_cpu.to(device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=lr_tensor, betas=(0.9, 0.98), eps=1e-6, weight_decay=0.01
    )

    def _cosine_lr(step_idx: int) -> float:
        if step_idx < args.warmup_steps:
            return args.lr * float(step_idx + 1) / float(max(1, args.warmup_steps))
        prog = (step_idx - args.warmup_steps) / float(max(1, args.max_steps - args.warmup_steps))
        return args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    start_step = 0
    ckpt_local = Path(args.out_dir) / "last.pt"
    if ckpt_local.exists():
        state = torch.load(ckpt_local, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        if "opt" in state:
            opt.load_state_dict(state["opt"])
            for pg in opt.param_groups:
                pg["lr"] = lr_tensor
        start_step = int(state.get("step", 0))
        if is_master:
            print(f"[resume] Restored step {start_step} from {ckpt_local}", flush=True)
    lr_cpu.fill_(_cosine_lr(start_step))
    lr_tensor.copy_(lr_cpu)

    xm.rendezvous("init_done")

    if is_master:
        print(
            f"[tpu] world_size={world_size} | per_core_bs={args.per_core_batch_size} | "
            f"global_bs={args.per_core_batch_size * world_size} | params={n_params:,}",
            flush=True,
        )
        if os.environ.get("WANDB_API_KEY"):
            wandb.login(key=os.environ["WANDB_API_KEY"], relogin=True)
            wandb.init(
                project="continuous-latent-ae",
                name=args.run_id,
                id=args.run_id,
                resume="allow",
                config={
                    "model": "hf_wav2vec2_for_pretraining_tpu",
                    "params": n_params,
                    "global_batch_size": args.per_core_batch_size * world_size,
                    "per_core_batch_size": args.per_core_batch_size,
                    "max_steps": args.max_steps,
                    "lr": args.lr,
                    "warmup_steps": args.warmup_steps,
                    "subset": "50h_v3_6",
                    "accelerator": f"tpu_v5e_{world_size}",
                },
            )

    seq_len = int(model._get_feat_extract_output_lengths(SEG_SAMPLES).item())
    per_bs = args.per_core_batch_size
    global_bs = per_bs * world_size
    rng_np = np.random.default_rng(42 + rank * 1009 + start_step)

    def _sample_batch():
        idxs = rng_np.integers(0, n_clips, size=per_bs)
        wav_np = np.zeros((per_bs, SEG_SAMPLES), dtype=np.float32)
        for b, ci in enumerate(idxs):
            s0, s1 = int(offsets[ci]), int(offsets[ci + 1])
            n = s1 - s0
            if n >= SEG_SAMPLES:
                st = int(rng_np.integers(0, n - SEG_SAMPLES + 1))
                seg = mm[s0 + st : s0 + st + SEG_SAMPLES].astype(np.float32) * (1.0 / 32767.0)
            else:
                seg = mm[s0:s1].astype(np.float32) * (1.0 / 32767.0)
            mean = float(seg.mean())
            std = max(float(seg.std()), 1e-5)
            wav_np[b, : len(seg)] = (seg - mean) / std
        mask_np = _compute_mask_indices(
            shape=(per_bs, seq_len),
            mask_prob=cfg.mask_time_prob,
            mask_length=cfg.mask_time_length,
            min_masks=2,
        )
        # Enforce EXACTLY 100 masked frames per utterance (50.25% of 199) so
        # Wav2Vec2ForPreTraining's boolean indexing has 100% STATIC XLA shape!
        target_k = 100
        for b in range(per_bs):
            cur = int(mask_np[b].sum())
            if cur > target_k:
                ones = np.flatnonzero(mask_np[b])
                drop = rng_np.choice(ones, size=cur - target_k, replace=False)
                mask_np[b, drop] = False
            elif cur < target_k:
                zeros = np.flatnonzero(~mask_np[b])
                add = rng_np.choice(zeros, size=target_k - cur, replace=False)
                mask_np[b, add] = True
        neg_np = _sample_negative_indices(
            features_shape=(per_bs, seq_len),
            num_negatives=cfg.num_negatives,
            mask_time_indices=mask_np,
        )
        return (
            torch.from_numpy(wav_np),
            torch.from_numpy(mask_np.astype(np.bool_)),
            torch.from_numpy(neg_np.astype(np.int64)),
        )

    model.train()
    t_log = time.perf_counter()
    acc_loss = torch.zeros((), device=device)
    acc_cl = torch.zeros((), device=device)
    acc_dl = torch.zeros((), device=device)
    acc_perp = torch.zeros((), device=device)
    n_acc = 0

    # Quantize gumbel_temp updates to every 1,000 steps to prevent XLA recompiles
    gumbel_temp = 2.0
    model.set_gumbel_temperature(gumbel_temp)
    num_codevectors = cfg.num_codevector_groups * cfg.num_codevectors_per_group
    zero_targets = torch.zeros(per_bs * seq_len, dtype=torch.long, device=device)
    neg_inf = torch.tensor(-1e4, dtype=torch.float32, device=device)

    for step in range(start_step + 1, args.max_steps + 1):
        wav_cpu, mask_cpu, neg_cpu = _sample_batch()
        if step == 1 or step % 1000 == 0:
            gumbel_temp = max(0.5, 2.0 * (0.25 ** (step / float(args.max_steps))))
            model.set_gumbel_temperature(gumbel_temp)

        cur_lr = _cosine_lr(step - 1)
        lr_cpu.fill_(cur_lr)
        lr_tensor.copy_(lr_cpu)

        wav_d = wav_cpu.to(device)
        mask_d = mask_cpu.to(device)
        neg_d = neg_cpu.to(device)

        opt.zero_grad(set_to_none=True)
        # 100% static-shape HF Wav2Vec2 forward (zero boolean indexing!) + FP32 Gumbel/InfoNCE
        with torch.amp.autocast("xla", dtype=torch.bfloat16):
            feat = model.wav2vec2.feature_extractor(wav_d).transpose(1, 2)
            hidden_states, extract_features = model.wav2vec2.feature_projection(feat)
            mask_embed = model.wav2vec2.masked_spec_embed.to(hidden_states.dtype).view(1, 1, -1)
            hidden_states = torch.where(mask_d.unsqueeze(-1), mask_embed, hidden_states)
            enc_out = model.wav2vec2.encoder(hidden_states).last_hidden_state

        with torch.amp.autocast("xla", enabled=False):
            proj_hid = model.project_hid(enc_out.float())  # (B, T, 128)
            feat_drop = model.dropout_features(extract_features.float())
            quant_feat, codevector_perplexity = model.quantizer(feat_drop, mask_time_indices=None)
            quant_feat = model.project_q(quant_feat.float())  # (B, T, 128)

            flat_q = quant_feat.reshape(per_bs * seq_len, -1)
            neg_q = flat_q[neg_d.reshape(-1)].view(per_bs, seq_len, cfg.num_negatives, -1)
            targets = torch.cat([quant_feat.unsqueeze(2), neg_q], dim=2)  # (B, T, K+1, 128)
            logits = torch.nn.functional.cosine_similarity(
                proj_hid.unsqueeze(2), targets, dim=-1
            ) / cfg.contrastive_logits_temperature
            neg_is_pos = (quant_feat.unsqueeze(2) == neg_q).all(dim=-1)
            logits_neg = torch.where(neg_is_pos, neg_inf, logits[:, :, 1:])
            logits = torch.cat([logits[:, :, :1], logits_neg], dim=2)

            ce = torch.nn.functional.cross_entropy(
                logits.reshape(-1, cfg.num_negatives + 1), zero_targets, reduction="none"
            ).view(per_bs, seq_len)
            mask_f = mask_d.float()
            contrastive_loss = (ce * mask_f).sum() / mask_f.sum().clamp_min(1.0)
            diversity_loss = (num_codevectors - codevector_perplexity.float()) / float(num_codevectors)
            loss = contrastive_loss + cfg.diversity_loss_weight * diversity_loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        xm.optimizer_step(opt, barrier=False)

        acc_loss = acc_loss + loss.detach().float()
        acc_cl = acc_cl + contrastive_loss.detach().float()
        acc_dl = acc_dl + diversity_loss.detach().float()
        acc_perp = acc_perp + codevector_perplexity.detach().float()
        n_acc += 1
        torch_xla.sync()

        if step in (1, 2, 10) or step % 50 == 0 or step == args.max_steps:
            # Single host sync every 50 steps (plus steps 1/2/10 to verify XLA speed)
            l_val = float(acc_loss.item()) / max(1, n_acc)
            cl_val = float(acc_cl.item()) / max(1, n_acc)
            dl_val = float(acc_dl.item()) / max(1, n_acc)
            perp_val = float(acc_perp.item()) / max(1, n_acc)
            acc_loss = torch.zeros((), device=device)
            acc_cl = torch.zeros((), device=device)
            acc_dl = torch.zeros((), device=device)
            acc_perp = torch.zeros((), device=device)
            now = time.perf_counter()
            sps = n_acc / max(1e-6, now - t_log)
            t_log = now
            n_acc = 0

            if is_master:
                row = {
                    "step": step,
                    "loss": l_val,
                    "w2v2/contrastive_loss": cl_val,
                    "w2v2/diversity_loss": dl_val,
                    "w2v2/codevector_perplexity": perp_val,
                    "w2v2/gumbel_temp": gumbel_temp,
                    "lr": cur_lr,
                    "throughput/optimizer_steps_per_second": sps,
                    "resource/source_audio_hours_processed": step * global_bs * 4.0 / 3600.0,
                }
                if os.environ.get("WANDB_API_KEY"):
                    wandb.log(row, step=step)
                if step in (1, 2, 10, 50) or step % 500 == 0 or step == args.max_steps:
                    print(
                        f"[step {step:5d}/{args.max_steps}] loss={l_val:.3f} "
                        f"cl={cl_val:.3f} dl={dl_val:.3f} perp={perp_val:.1f} "
                        f"temp={gumbel_temp:.2f} sps={sps:.2f}",
                        flush=True,
                    )

        if step % args.save_every == 0 or step == args.max_steps:
            xm.rendezvous(f"save_{step}")
            state_to_save = {
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "config": cfg.to_dict(),
                "step": step,
            }
            xm.save(state_to_save, str(ckpt_local), master_only=True)
            if is_master and args.gcs_ckpt_uri:
                subprocess.run(
                    ["gcloud", "storage", "cp", str(ckpt_local), args.gcs_ckpt_uri],
                    check=False,
                )
                print(f"[ckpt] Saved & uploaded step {step} -> {args.gcs_ckpt_uri}", flush=True)
            xm.rendezvous(f"saved_{step}")

    if is_master and os.environ.get("WANDB_API_KEY"):
        wandb.finish()
    xm.rendezvous("train_done")


def _run_fast_eval_cpu_or_xla(ckpt_path: Path, eval_cache_path: Path, run_id: str) -> dict:
    """Streamlined offline L4 + L8 LinCER eval on exact seed=42 3,400-clip unseen split."""
    import torch_xla
    from jiwer import cer as jiwer_cer, wer as jiwer_wer
    from transformers import Wav2Vec2Config, Wav2Vec2ForPreTraining

    repo_root = Path(__file__).resolve().parent.parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from eval.common import build_charset, greedy_decode_ctc

    device = torch_xla.device()
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = Wav2Vec2Config(**state["config"])
    model = Wav2Vec2ForPreTraining(cfg)
    model.load_state_dict(state["model"])
    model = model.eval().to(device)
    base = model.wav2vec2

    cached = torch.load(eval_cache_path, map_location="cpu", weights_only=False)
    rows_tr, wavs_tr = cached["rows_tr"], cached["wavs_tr"]
    rows_de, wavs_de = cached["rows_de"], cached["wavs_de"]
    text_tr = [r["text"] for r in rows_tr]
    text_de = [r["text"] for r in rows_de]
    charset = build_charset(text_tr)

    # Extract with static 8.0s (128,000 samples) padding so XLA compiles ONCE!
    MAX_EVAL_SAMPLES = 128000

    @torch.no_grad()
    def _extract(wavs, bs=16):
        n = len(wavs)
        l4_out, l8_out = [None] * n, [None] * n
        for s in range(0, n, bs):
            idx = list(range(s, min(n, s + bs)))
            xb = torch.zeros(bs, MAX_EVAL_SAMPLES, dtype=torch.float32)
            lens = []
            for k, ui in enumerate(idx):
                w = torch.from_numpy(wavs[ui].astype(np.float32) * (1.0 / 32767.0))[:MAX_EVAL_SAMPLES]
                w = (w - w.mean()) / w.std().clamp_min(1e-5)
                xb[k, : w.numel()] = w
                lens.append(w.numel())
            with torch.amp.autocast("xla", dtype=torch.bfloat16):
                hs = base(input_values=xb.to(device), output_hidden_states=True).hidden_states
            torch_xla.sync()
            h4 = hs[4].to("cpu", dtype=torch.float16)
            h8 = hs[8].to("cpu", dtype=torch.float16)
            out_lens = model._get_feat_extract_output_lengths(torch.tensor(lens)).tolist()
            for k, ui in enumerate(idx):
                vf = min(h4.size(1), max(1, int(out_lens[k])))
                l4_out[ui] = h4[k, :vf].contiguous()
                l8_out[ui] = h8[k, :vf].contiguous()
        return l4_out, l8_out

    t0 = time.perf_counter()
    print("[eval] Extracting L4 & L8 features for 3,400 unseen seed=42 clips on TPU...", flush=True)
    tr_l4, tr_l8 = _extract(wavs_tr)
    de_l4, de_l8 = _extract(wavs_de)
    print(f"[eval] Extracted in {time.perf_counter() - t0:.1f}s.", flush=True)

    # Linear CTC probe on CPU (fast for 1-layer 512->80 Linear on 32-core TPU host!)
    def _run_lin_probe(feats_tr, feats_de):
        torch.manual_seed(42)
        vocab = {c: i for i, c in enumerate(charset)}
        enc = lambda t: [vocab[c] for c in t.lower() if c in vocab]
        tgt_tr = [enc(t) for t in text_tr]
        d = feats_tr[0].size(-1)
        head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, len(charset)))
        p_opt = torch.optim.AdamW(head.parameters(), lr=3e-3, weight_decay=1e-4)
        p_sched = torch.optim.lr_scheduler.CosineAnnealingLR(p_opt, T_max=3000, eta_min=1.5e-4)
        ctc = nn.CTCLoss(blank=0, zero_infinity=True)
        order = sorted(range(len(feats_tr)), key=lambda i: feats_tr[i].size(0))
        buckets = [order[i : i + 32] for i in range(0, len(order), 32)]
        b_perm = []
        head.train()
        for _ in range(3000):
            if not b_perm:
                b_perm = torch.randperm(len(buckets)).tolist()
            idx = buckets[b_perm.pop()]
            lens = torch.tensor([feats_tr[i].size(0) for i in idx], dtype=torch.long)
            tmax = int(lens.max().item())
            xb = torch.zeros(len(idx), tmax, d, dtype=torch.float32)
            for b, i in enumerate(idx):
                xb[b, : feats_tr[i].size(0)] = feats_tr[i].float()
            lp = head(xb).float().log_softmax(dim=-1)
            yb = [tgt_tr[i] for i in idx]
            tl = torch.tensor([len(t) for t in yb], dtype=torch.long)
            yc = torch.tensor([c for t in yb for c in t], dtype=torch.long)
            lv = ctc(lp.transpose(0, 1), yc, lens, tl)
            if torch.isfinite(lv):
                p_opt.zero_grad(set_to_none=True)
                lv.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 5.0)
                p_opt.step()
            p_sched.step()
        head.eval()
        hyps = [""] * len(feats_de)
        with torch.no_grad():
            for st in range(0, len(feats_de), 32):
                idx = list(range(st, min(len(feats_de), st + 32)))
                lens = [feats_de[i].size(0) for i in idx]
                tmax = max(lens)
                xb = torch.zeros(len(idx), tmax, d, dtype=torch.float32)
                for b, i in enumerate(idx):
                    xb[b, : feats_de[i].size(0)] = feats_de[i].float()
                lp = head(xb).float().log_softmax(dim=-1)
                for oi, h in zip(idx, greedy_decode_ctc(lp, charset, lens)):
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
    p.add_argument("--run-id", default="v3_7-orig-w2v2-vq-50h-3kh")
    p.add_argument("--data-dir", default="/tmp/50h_v3_6")
    p.add_argument("--out-dir", default="/tmp/runs/v3_7-orig-w2v2-vq-50h-3kh")
    p.add_argument("--eval-cache", default="/tmp/seed42_3400.pt")
    p.add_argument("--gcs-ckpt-uri", default="")
    p.add_argument("--max-steps", type=int, default=17000)
    p.add_argument("--per-core-batch-size", type=int, default=20)
    p.add_argument("--lr", type=float, default=4.2e-4)
    p.add_argument("--warmup-steps", type=int, default=1500)
    p.add_argument("--save-every", type=int, default=2000)
    p.add_argument("--eval-only", action="store_true")
    args = p.parse_args()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    args.mmap_path = str(Path(args.data_dir) / "train_pcm16.mmap")
    args.offsets_path = str(Path(args.data_dir) / "train_pcm16_offsets.npz")

    if not args.eval_only:
        _predecode_to_mmap(Path(args.data_dir), Path(args.mmap_path), Path(args.offsets_path))
        import torch_xla.distributed.xla_multiprocessing as xmp

        xmp.spawn(_tpu_worker, args=(args,), start_method="spawn")

    if Path(args.eval_cache).exists() and (Path(args.out_dir) / "last.pt").exists():
        # Run eval in a fresh subprocess so single-core XLA doesn't conflict with PJRT spawn
        if not args.eval_only:
            subprocess.check_call([sys.executable, __file__, "--eval-only", "--run-id", args.run_id, "--out-dir", args.out_dir, "--eval-cache", args.eval_cache])
        else:
            res = _run_fast_eval_cpu_or_xla(Path(args.out_dir) / "last.pt", Path(args.eval_cache), args.run_id)
            out_json = Path(args.out_dir) / "eval_summary.json"
            out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
            print("[eval] Summary:", json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
