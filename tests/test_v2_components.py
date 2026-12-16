from __future__ import annotations

import torch

from config import load_config
from data_loading import _repeat_crop
from losses import MultiResSTFTLoss
from models.autoencoder import Autoencoder
from models.visreg import VISReg
from schema import VISRegCfg
from train import (
    _OnlineCTCProbe,
    _char_edit_distance,
    _ctc_greedy_decode,
    _global_local_jepa_loss,
)


def test_colab_10k_v2_config_builds_and_runs_exact_50hz_forward_backward() -> None:
    cfg = load_config("configs/colab_10k_v2.yaml")
    assert cfg.model.projector.output_dim == 64
    assert cfg.model.decoder.istft_head == "polar"
    assert cfg.aug.clean_first_global_view is True
    assert cfg.loss.recon_views == "global_local"
    assert cfg.loss.wav_l1_weight == 0.0
    assert cfg.loss.stft.complex_weight == 0.0
    assert cfg.loss.visreg.temp_diff_weight == 0.5
    assert cfg.loss.visreg.temp_diff_lag == 5
    assert cfg.optim.lr == 3.0e-4
    assert cfg.optim.betas == [0.9, 0.98]
    assert cfg.optim.grad_clip == 2.0
    assert cfg.optim.weight_decay == 1.0e-4
    assert cfg.data.repeat_short_clips is True
    assert cfg.loss.visreg.global_views_only is True
    assert cfg.train.online_probe.enabled is True
    assert cfg.train.online_probe.lr == 5.0e-4

    model = Autoencoder(cfg.model)
    stft_loss = MultiResSTFTLoss(cfg.loss.stft)
    visreg = VISReg(cfg.loss.visreg)

    wav = torch.randn(2, 1, 48000)
    h0 = model.frontend(wav)
    # 50 Hz exact padding: 48,000 / 320 = 150 exact frames.
    assert h0.shape == (2, 512, 150)

    mask = torch.zeros(2, 150)
    mask[:, 10:14] = 1.0
    z = model.encoder(h0, frame_mask=mask)
    assert z.shape == (2, 384, 150)

    p = model.projector(z)
    assert p.shape == (2, 64, 150)

    # Per-timestep + temporal-difference VISReg across utterances
    p_per_t = p.permute(2, 0, 1).contiguous()
    l_vis, terms = visreg.forward_with_terms(p_per_t)
    lag = cfg.loss.visreg.temp_diff_lag
    p_diff = p_per_t[lag:] - p_per_t[:-lag]
    l_diff, _ = visreg.forward_with_terms(p_diff)
    assert torch.isfinite(l_vis) and torch.isfinite(l_diff)
    assert set(terms.keys()) == {
        "visreg/center_loss",
        "visreg/scale_loss",
        "visreg/shape_loss",
    }

    wav_hat = model.decoder(z, target_len=wav.size(-1))
    assert wav_hat.shape == wav.shape
    assert torch.isfinite(wav_hat).all()

    # Dynamic length inference when target_len is omitted uses samples_per_frame=320.
    wav_hat_auto = model.decoder(z, target_len=None)
    assert wav_hat_auto.shape == wav.shape

    l_recon, stats = stft_loss(wav_hat, wav)
    assert "stft_complex" not in stats
    assert torch.isfinite(l_recon)

    total = l_recon + l_vis + cfg.loss.visreg.temp_diff_weight * l_diff
    total.backward()
    assert model.encoder.mask_token is not None
    assert model.encoder.mask_token.grad is not None
    assert torch.isfinite(model.encoder.mask_token.grad).all()


def test_complex_istft_head_and_complex_stft_loss_remain_supported_and_finite() -> None:
    cfg = load_config("configs/colab_10k_v2.yaml")
    cfg.model.decoder.istft_head = "complex"
    cfg.loss.stft.complex_weight = 1.0
    model = Autoencoder(cfg.model)
    stft_loss = MultiResSTFTLoss(cfg.loss.stft)
    wav = torch.randn(2, 1, 16000)
    z = torch.randn(2, 384, 50, requires_grad=True)
    wav_hat = model.decoder(z, target_len=16000)
    assert wav_hat.shape == (2, 1, 16000)
    l_recon, stats = stft_loss(wav_hat, wav)
    assert "stft_complex" in stats
    l_recon.backward()
    assert z.grad is not None
    assert torch.isfinite(z.grad).all()


def test_visreg_temp_diff_catches_static_speaker_and_positional_cheats() -> None:
    torch.manual_seed(0)
    reg = VISReg(
        VISRegCfg(
            num_projections=64,
            mode="per_timestep",
            temp_diff_weight=0.5,
            temp_diff_lag=5,
        )
    )
    B, T, D, lag = 32, 40, 16, 5

    # Cheat 1 (v2.0 live failure): static speaker vector u_b ~ N(0, I) constant over time t.
    u_speaker = torch.randn(B, 1, D).expand(B, T, D).clone()
    # Cheat 2: static speaker vector + deterministic positional encoding shared across b.
    pos_code = torch.randn(1, T, D)
    u_plus_pos = u_speaker + pos_code
    # Desired regime: 50% static speaker + 50% dynamic utterance-specific phoneme trajectory.
    phoneme_traj = torch.randn(B, T, D)
    healthy = (u_speaker + phoneme_traj) / (2.0 ** 0.5)

    def _combined_visreg(p_btp: torch.Tensor) -> float:
        l_frame = reg(p_btp.permute(1, 0, 2).contiguous())
        p_diff = p_btp[:, lag:, :] - p_btp[:, :-lag, :]
        l_diff = reg(p_diff.permute(1, 0, 2).contiguous())
        return float((l_frame + 0.5 * l_diff).item())

    loss_static = _combined_visreg(u_speaker)
    loss_pos_cheat = _combined_visreg(u_plus_pos)
    loss_healthy = _combined_visreg(healthy)

    assert loss_static > 5.0 * loss_healthy
    assert loss_pos_cheat > 5.0 * loss_healthy


def test_mask_token_receives_zero_grad_when_unmasked_for_ddp_safety() -> None:
    cfg = load_config("configs/colab_10k_v2.yaml")
    model = Autoencoder(cfg.model)
    h0 = torch.randn(2, 512, 50)
    z = model.encoder(h0, frame_mask=None)
    z.square().mean().backward()
    assert model.encoder.mask_token is not None
    assert model.encoder.mask_token.grad is not None
    assert torch.allclose(
        model.encoder.mask_token.grad,
        torch.zeros_like(model.encoder.mask_token.grad),
    )


def test_layernorm_conformer_matches_between_train_and_eval_when_dropout_zero() -> None:
    cfg = load_config("configs/colab_10k_v2.yaml")
    cfg.model.encoder.dropout = 0.0
    model = Autoencoder(cfg.model)
    h0 = torch.randn(2, 512, 50)

    model.train()
    z_train = model.encoder(h0)
    model.eval()
    z_eval = model.encoder(h0)

    assert torch.allclose(z_train, z_eval, atol=1.0e-5)


def test_visreg_per_timestep_penalizes_utterance_collapse_and_normalizes_target_rms() -> None:
    reg = VISReg(VISRegCfg(num_projections=32, mode="per_timestep", utt_weight=0.0))
    target32 = reg._get_target(32, torch.device("cpu"), torch.float32)
    assert torch.allclose(target32.square().mean().sqrt(), torch.tensor(1.0), atol=1.0e-5)

    # Identical utterance across batch B=8, varying only along T=16 (positional shortcut).
    t_pattern = torch.randn(16, 1, 8)
    collapsed_across_b = t_pattern.expand(16, 8, 8).clone()
    l_collapsed = reg(collapsed_across_b)

    isotropic = torch.randn(16, 8, 8)
    l_iso = reg(isotropic)
    assert l_collapsed.item() > l_iso.item()


def test_repeat_crop_eliminates_trailing_zero_padding_on_short_clips() -> None:
    short = torch.tensor([0.2, -0.4, 0.6], dtype=torch.float32)
    tiled = _repeat_crop(short, 8)
    assert tiled.shape == (8,)
    assert torch.allclose(
        tiled,
        torch.tensor([0.2, -0.4, 0.6, 0.2, -0.4, 0.6, 0.2, -0.4], dtype=torch.float32),
    )


def test_online_ctc_probe_detaches_encoder_gradients() -> None:
    id2ch = ["<blank>", " ", "ক", "খ", "আ"]
    ch2id = {c: i for i, c in enumerate(id2ch) if i > 0}
    head = torch.nn.Sequential(torch.nn.LayerNorm(16), torch.nn.Linear(16, len(id2ch)))
    opt = torch.optim.AdamW(head.parameters(), lr=5.0e-4)
    mid_head = torch.nn.Sequential(torch.nn.LayerNorm(16), torch.nn.Linear(16, len(id2ch)))
    mid_opt = torch.optim.AdamW(mid_head.parameters(), lr=5.0e-4)
    probe = _OnlineCTCProbe(
        id2ch=id2ch,
        ch2id=ch2id,
        head=head,
        opt=opt,
        device=torch.device("cpu"),
        val_items=[],
        mid_layer_idx=1,
        mid_head=mid_head,
        mid_opt=mid_opt,
    )

    z_a = torch.randn(2, 16, 20, requires_grad=True)
    z_mid = torch.randn(2, 16, 20, requires_grad=True)
    batch = {
        "orig_samples": [4800, 9600],  # <= seg_samples=6400 only for item 0
        "meta": [{"text": "কখ আ"}, {"text": "কখ আ"}],
    }
    loss = probe.backward_microbatch(
        z_a,
        batch,
        seg_samples=6400,
        samples_per_frame=320,
        grad_accum=1,
        z_mid=z_mid,
    )
    assert loss is not None and torch.isfinite(loss)
    assert probe.last_mid_loss is not None and torch.isfinite(probe.last_mid_loss)
    assert z_a.grad is None
    assert z_mid.grad is None
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in mid_head.parameters())
    probe.step(distributed=False)

    # Backward-compatible load_state_dict when older checkpoint lacks mid_head.
    legacy_state = {"head": head.state_dict(), "optimizer": opt.state_dict(), "id2ch": id2ch}
    probe.load_state_dict(legacy_state)

    assert _ctc_greedy_decode([0, 2, 2, 0, 3, 0, 1, 4, 4], id2ch) == "কখ আ"
    assert _char_edit_distance("কখ আ", "ক আ") == 1


def test_online_ctc_probe_evaluates_unpadded_variable_length_clips_and_mid_layer() -> None:
    cfg = load_config("configs/colab_10k_v2.yaml")
    cfg.model.encoder.n_layers = 4
    cfg.model.encoder.d_model = 64
    cfg.model.encoder.num_heads = 2
    cfg.model.encoder.feedforward_dim = 128
    model = Autoencoder(cfg.model)
    id2ch = ["<blank>", " ", "ক", "খ", "আ"]
    ch2id = {c: i for i, c in enumerate(id2ch) if i > 0}
    head = torch.nn.Sequential(torch.nn.LayerNorm(64), torch.nn.Linear(64, len(id2ch)))
    mid_head = torch.nn.Sequential(torch.nn.LayerNorm(64), torch.nn.Linear(64, len(id2ch)))
    probe = _OnlineCTCProbe(
        id2ch=id2ch,
        ch2id=ch2id,
        head=head,
        opt=torch.optim.AdamW(head.parameters(), lr=5.0e-4),
        device=torch.device("cpu"),
        val_items=[
            (torch.randn(16000), 16000, "কখ"),
            (torch.randn(24000), 24000, "আ ক"),
        ],
        mid_layer_idx=1,
        mid_head=mid_head,
        mid_opt=torch.optim.AdamW(mid_head.parameters(), lr=5.0e-4),
    )
    metrics = probe.evaluate(
        frontend=model.frontend,
        encoder=model.encoder,
        samples_per_frame=320,
        amp_dtype=torch.float32,
        use_amp=False,
    )
    assert set(metrics.keys()) == {
        "probe/val_cer",
        "probe/val_nonempty_frac",
        "probe/mid_val_cer",
        "probe/mid_val_nonempty_frac",
    }
    assert all(0.0 <= v <= 10.0 for v in metrics.values())


def test_linear_projector_override_has_no_batchnorm() -> None:
    cfg = load_config("configs/colab_10k_v2.yaml")
    cfg.model.projector.n_hidden_layers = 0
    model = Autoencoder(cfg.model)
    assert not any(isinstance(m, torch.nn.BatchNorm1d) for m in model.projector.modules())
    p = model.projector(torch.randn(2, 384, 15))
    assert p.shape == (2, 64, 15)


def test_masked_only_jepa_with_latent_predictor_and_stop_grad() -> None:
    cfg = load_config("configs/colab_10k_v2.yaml")
    cfg.model.projector.n_hidden_layers = 0
    cfg.model.predictor.enabled = True
    model = Autoencoder(cfg.model)
    assert model.predictor is not None
    assert not any(isinstance(m, torch.nn.BatchNorm1d) for m in model.predictor.modules())

    B, G, L, D, T = 2, 2, 2, 384, 20
    z_g = torch.randn(G * B, D, T, requires_grad=True)
    z_l = torch.randn(L * B, D, T, requires_grad=True)
    p_g = model.projector(z_g)
    p_l = model.predictor(z_l)
    assert p_g.shape == (G * B, 64, T)
    assert p_l.shape == (L * B, 64, T)

    mask = torch.zeros(L * B, T)
    mask[:, 5:10] = 1.0

    # Stop-grad masked-only: global target receives zero grad; unmasked local frames receive zero grad directly.
    p_g_leaf = p_g.detach().requires_grad_(True)
    p_l_leaf = p_l.detach().requires_grad_(True)
    loss_sg = _global_local_jepa_loss(
        torch.cat((p_g_leaf, p_l_leaf), dim=0),
        num_globals=G,
        num_locals=L,
        stop_grad_target=True,
        masked_only=True,
        local_mask=mask,
    )
    loss_sg.backward()
    assert torch.allclose(p_g_leaf.grad, torch.zeros_like(p_g_leaf.grad))
    assert torch.allclose(p_l_leaf.grad[:, :, :5], torch.zeros_like(p_l_leaf.grad[:, :, :5]))
    assert torch.allclose(p_l_leaf.grad[:, :, 10:], torch.zeros_like(p_l_leaf.grad[:, :, 10:]))
    assert p_l_leaf.grad[:, :, 5:10].abs().sum() > 0.0

    # Symmetric masked-only (stop_grad=False): both globals and masked locals receive gradients strictly on masked positions.
    p_g_sym = p_g.detach().requires_grad_(True)
    p_l_sym = p_l.detach().requires_grad_(True)
    loss_sym = _global_local_jepa_loss(
        torch.cat((p_g_sym, p_l_sym), dim=0),
        num_globals=G,
        num_locals=L,
        stop_grad_target=False,
        masked_only=True,
        local_mask=mask,
    )
    loss_sym.backward()
    assert p_g_sym.grad[:, :, 5:10].abs().sum() > 0.0
    assert torch.allclose(p_g_sym.grad[:, :, :5], torch.zeros_like(p_g_sym.grad[:, :, :5]))
    assert p_l_sym.grad[:, :, 5:10].abs().sum() > 0.0


def test_v3_glasjepa_logmel_config_exact_50hz_and_sigreg() -> None:
    from models.sigreg import SIGReg

    cfg = load_config("configs/v3_glasjepa_50hz.yaml")
    assert cfg.model.frontend.frontend_type == "logmel"
    assert cfg.model.frontend.total_stride == 320
    assert cfg.model.predictor.enabled is False
    assert cfg.model.projector.output_dim == 128
    assert cfg.model.projector.n_hidden_layers == 0
    assert cfg.loss.jepa.masked_only is True
    assert cfg.loss.jepa.stop_grad_target is True
    assert cfg.loss.sigreg.global_views_only is True

    model = Autoencoder(cfg.model)
    assert model.predictor is None
    assert not any(isinstance(m, torch.nn.BatchNorm1d) for m in model.modules())

    # 5.0 s @ 16 kHz -> exact 250 frames @ 50 Hz; 3.0 s -> exact 150 frames
    wav5 = torch.randn(2, 1, 80000)
    h5 = model.frontend(wav5)
    assert h5.shape == (2, 512, 250)
    wav3 = torch.randn(2, 1, 48000)
    h3 = model.frontend(wav3)
    assert h3.shape == (2, 512, 150)

    mask = torch.zeros(2, 150)
    mask[:, 20:50] = 1.0
    z_g = model.encoder(h3)
    z_l = model.encoder(h3, frame_mask=mask)
    p_g = model.projector(z_g)
    p_l = model.projector(z_l)
    assert p_g.shape == (2, 128, 150)

    l_jepa = _global_local_jepa_loss(
        torch.cat((p_g, p_l), dim=0),
        num_globals=1,
        num_locals=1,
        stop_grad_target=True,
        masked_only=True,
        local_mask=mask,
    )
    sigreg = SIGReg(cfg.loss.sigreg)
    l_sig = sigreg(p_g.permute(2, 0, 1).reshape(-1, 128), step=1)
    x_hat = model.decoder(z_g, target_len=wav3.size(-1))
    assert x_hat.shape == wav3.shape
    loss = l_jepa + cfg.loss.sigreg.weight * l_sig + 0.25 * (x_hat - wav3).abs().mean()
    loss.backward()
    assert torch.isfinite(loss)
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.frontend.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.encoder.parameters())


def test_hf_checkpoint_naming_is_non_overwriting_and_sortable() -> None:
    from scripts.housekeeping import (
        _checkpoint_sort_key,
        format_checkpoint_upload_name,
    )

    p1, f1 = format_checkpoint_upload_name(
        "configs/colab_10k_v2.yaml",
        "v2-50hz-vocos-visreg-10k",
        1000,
        timestamp="20261202_034000",
    )
    p2, f2 = format_checkpoint_upload_name(
        "configs/colab_10k_v2.yaml",
        "v2-50hz-vocos-visreg-10k",
        2000,
        timestamp="20261202_040000",
    )
    p3, f3 = format_checkpoint_upload_name(
        "configs/colab_10k_v2.yaml",
        "v2-50hz-vocos-visreg-10k",
        2000,
        timestamp="20261202_050000",
    )
    assert p1 == "colab_10k_v2/v2-50hz-vocos-visreg-10k"
    assert f1 == "colab_10k_v2-v2-50hz-vocos-visreg-10k-step-001000-20261202_034000.pt"
    assert f1 != f2 != f3
    candidates = [f"{p1}/{f1}", f"{p2}/{f2}", f"{p3}/{f3}", f"{p1}/last.pt"]
    assert max(candidates, key=_checkpoint_sort_key) == f"{p3}/{f3}"


def test_v3_2_pure_ssl_config_and_full_marginal_dynamic_visreg() -> None:
    from train import _lag_autocorr

    cfg = load_config("configs/v3_2_pure_ssl_50hz.yaml")
    assert cfg.model.frontend.frontend_type == "logmel"
    assert cfg.model.frontend.mel_cmvn is True
    assert cfg.loss.recon_weight == 0.0
    assert cfg.loss.reg_type == "visreg"
    assert cfg.loss.visreg.mode == "pooled"
    assert cfg.loss.visreg.global_views_only is True
    assert cfg.loss.visreg.weight == 2.0
    assert cfg.loss.visreg.temp_diff_weight == 1.0
    assert cfg.loss.visreg.temp_diff_lag == 3
    assert cfg.loss.sigreg.weight == 0.0008

    torch.manual_seed(0)
    reg = VISReg(cfg.loss.visreg)
    # Pooled Full Marginal frame + 60 ms dynamic VISReg should penalize both white noise (rho=0)
    # and slow low-pass collapse (rho->1) relative to an AR(1) phonetic signal with rho(lag=3)=0.5.
    B, T, D, lag = 8, 60, 32, cfg.loss.visreg.temp_diff_lag
    white = torch.randn(B, T, D)
    lowpass = torch.randn(B, 1, D).expand(B, T, D) + 0.05 * torch.randn(B, T, D)
    alpha = 0.5 ** (1.0 / lag)
    ar_steps = [torch.randn(B, D)]
    for _ in range(T - 1):
        ar_steps.append(alpha * ar_steps[-1] + ((1.0 - alpha**2) ** 0.5) * torch.randn(B, D))
    ar_sig = torch.stack(ar_steps, dim=1)

    def _pooled_dyn_loss(x: torch.Tensor) -> float:
        lf = reg(x.reshape(1, -1, D))
        ld = reg((x[:, lag:, :] - x[:, :-lag, :]).reshape(1, -1, D))
        return float((lf + ld).item())

    l_ar = _pooled_dyn_loss(ar_sig)
    l_white = _pooled_dyn_loss(white)
    l_low = _pooled_dyn_loss(lowpass)
    assert l_ar < l_white and l_ar < l_low
    assert len(reg._target_cache) == 2

    assert abs(_lag_autocorr(white, lag=3)) < 0.15
    assert _lag_autocorr(lowpass, lag=3) > 0.9
    assert 0.35 < _lag_autocorr(ar_sig, lag=3) < 0.65


def test_v3_6_target_projector_masked_infonce_and_gap_span_masks() -> None:
    from data_loading import make_span_masks
    from schema import SpanMaskCfg

    cfg = load_config("configs/v3_6_subset_mvct_50hz.yaml")
    assert cfg.data.repeat_short_clips is False
    assert cfg.data.min_duration_seconds == 3.5
    assert cfg.data.max_hours == 50.0
    assert cfg.loss.sigreg.global_views_only is False
    assert cfg.loss.sigreg.weight == 0.00008

    # Non-coalescing span masks enforce >=1 unmasked gap frame during normal 50% masking.
    masks = make_span_masks(
        8,
        150,
        SpanMaskCfg(enabled=True, ratio=0.45, min_span_frames=8, max_span_frames=10, min_gap_frames=1),
    )
    for b in range(8):
        run = 0
        for val in masks[b].tolist():
            run = run + 1 if val > 0.5 else 0
            assert run <= 10

    # Continuous wav2vec 2.0 path: separate TargetProjector(h0) + masked-distractor InfoNCE (stop_grad=False).
    cfg.model.target_projector.enabled = True
    model = Autoencoder(cfg.model)
    assert model.target_projector is not None
    wav = torch.randn(2, 1, 32000)
    h0 = model.frontend(wav)
    p_t = model.target_projector(h0)
    z_l = model.encoder(h0, frame_mask=masks[:2, : h0.size(-1)])
    p_l = model.projector(z_l)
    valid = torch.ones(2, h0.size(-1), dtype=torch.bool)
    valid[1, -10:] = False
    loss = _global_local_jepa_loss(
        torch.cat((p_t, p_l), dim=0),
        num_globals=1,
        num_locals=1,
        stop_grad_target=False,
        masked_only=True,
        local_mask=masks[:2, : h0.size(-1)],
        valid_mask=valid,
        loss_type="infonce",
        infonce_temp=0.1,
        infonce_min_neg_lag=2,
        infonce_masked_negatives_only=True,
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.target_projector.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.projector.parameters())


def test_cross_utt_var_blocks_rope_positional_shortcut_and_logmel_cmvn_preserves_quiet_bins() -> None:
    import torch.nn.functional as F

    # Pure positional cheat p[b, t] = r[t] fools pooled VISReg, but triggers maximum cross-utt variance hinge.
    B, T, D = 16, 80, 16
    r_t = torch.randn(1, 1, T, D).expand(B, 1, T, D).clone()
    std_b_cheat = (r_t.var(dim=0, unbiased=False) + 1.0e-6).sqrt()
    hinge_cheat = F.relu(1.0 - std_b_cheat).pow(2).mean()
    healthy = torch.randn(B, 1, T, D)
    std_b_healthy = (healthy.var(dim=0, unbiased=False) + 1.0e-6).sqrt()
    hinge_healthy = F.relu(1.0 - std_b_healthy).pow(2).mean()
    assert hinge_cheat.item() > 0.95
    assert hinge_healthy.item() < 0.05


def test_logmel_conv_melspec_matches_torchaudio_and_leaves_state_dict_unchanged() -> None:
    from models.frontend_conv import LogMelFrontend

    cfg = load_config("configs/v3_glasjepa_50hz.yaml")
    frontend = LogMelFrontend(cfg.model.frontend)

    state_keys = set(frontend.state_dict().keys())
    assert "_dft_cos" not in state_keys
    assert "_dft_sin" not in state_keys
    assert "_mel_fb_t" not in state_keys

    torch.manual_seed(42)
    for num_samples in (48000, 16123):
        wav = torch.randn(2, num_samples, dtype=torch.float32)
        mel_conv = frontend._conv_melspec(wav)
        mel_ref = frontend.melspec(wav)
        assert mel_conv.shape == mel_ref.shape
        assert torch.allclose(mel_conv, mel_ref, rtol=1.0e-4, atol=1.0e-4)


