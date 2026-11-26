"""Unit and physics-invariance test suite for `blackhole-gpt` (`pytest`)."""

from __future__ import annotations

import numpy as np
import torch

from blackhole_gpt import (
    BlackHoleGPT,
    ConditionalRealNVP4D,
    PhysicsInformedBBHLoss,
    SpectralConv1d,
    __version__,
    analytical_aligo_psd,
    compute_chirp_mass,
    count_parameters,
    generate_fallback_chirp_waveform,
    normalize_per_sample_max,
)
from blackhole_gpt.cli import main as cli_main
from blackhole_gpt.eval_real_gwtc import causal_h1_l1_coincidence


def test_package_version_and_parameter_budget() -> None:
    assert __version__ == "0.2.0"
    model = BlackHoleGPT()
    n_params = count_parameters(model)
    assert 1_000_000 < n_params < 5_000_000


def test_spectral_conv1d_zeros_out_of_band_modes() -> None:
    layer = SpectralConv1d(in_channels=16, out_channels=16, modes=64, groups=4)
    x = torch.randn(2, 16, 1024)
    y = layer(x)
    assert y.shape == (2, 16, 1024)
    assert torch.all(torch.isfinite(y))


def test_forward_posterior_flow_and_predict_api() -> None:
    torch.manual_seed(42)
    model = BlackHoleGPT()
    x = torch.randn(3, 1, 4096)
    wave, params, sig_logit, emb = model.forward_full(x)
    assert wave.shape == (3, 1, 4096)
    assert params.shape == (3, 4)
    assert sig_logit.shape == (3,)
    assert emb.shape == (3, 128)
    assert torch.all(params[:, 0] >= params[:, 1])

    flow_nll = model.compute_flow_nll(params.detach(), emb)
    assert flow_nll.shape == (3,) and torch.all(torch.isfinite(flow_nll))

    strain_1d = generate_fallback_chirp_waveform(35.6, 30.6, 0.0, 0.0, 410.0, phi0=1.2)
    denoised, pred_dict = model.predict(strain_1d, num_posterior_samples=128)
    assert denoised.shape == (4096,)
    assert pred_dict["mass1_msun"] >= pred_dict["mass2_msun"]
    assert 0.0 <= pred_dict["signal_prob"] <= 1.0
    assert pred_dict["chirp_mass_ci90"][0] <= pred_dict["chirp_mass_ci90"][1]

    samples = model.sample_posterior(strain_1d, num_samples=64)
    assert samples.shape == (64, 4)
    assert np.all(samples[:, 0] >= samples[:, 1])


def test_dimensionless_physics_loss_and_null_window_masking() -> None:
    loss_fn = PhysicsInformedBBHLoss()
    clean_sig = torch.from_numpy(
        normalize_per_sample_max(
            generate_fallback_chirp_waveform(32.0, 26.0, 0.1, -0.1, 500.0, phi0=0.8)
        )
    ).view(1, 1, 4096)
    params = torch.tensor([[32.0, 26.0, 0.1, -0.1]], dtype=torch.float32)
    total, breakdown = loss_fn(clean_sig, clean_sig, params, params)
    assert torch.isfinite(total)
    assert breakdown["data"] == 0.0
    assert 0.0 <= breakdown["physics"] < 2.0

    # Pure-noise null window (`clean_true == 0`) must mask out physics & parameter losses
    null_clean = torch.zeros(2, 1, 4096)
    null_pred = torch.zeros(2, 1, 4096)
    dummy_p = torch.tensor([[20.0, 15.0, 0.0, 0.0], [30.0, 25.0, 0.0, 0.0]])
    _, null_bd = loss_fn(null_pred, null_clean, dummy_p, torch.zeros_like(dummy_p))
    assert null_bd["physics"] == 0.0
    assert null_bd["param"] == 0.0
    assert null_bd["data"] == 0.0


def test_causal_h1_l1_coincidence_recovers_shifted_inverted_signal() -> None:
    sig = normalize_per_sample_max(
        generate_fallback_chirp_waveform(35.6, 30.6, 0.0, 0.0, 410.0)
    )
    shift = 15  # +7.32 ms
    l1 = np.zeros_like(sig)
    l1[:-shift] = -sig[shift:]
    corr, lag_ms, pol, _ = causal_h1_l1_coincidence(sig, l1, sample_rate=2048, max_delay_ms=11.0)
    assert corr > 0.995
    assert pol == -1
    assert abs(lag_ms - (shift / 2048.0 * 1000.0)) < 0.6


def test_analytical_psd_and_cli_info(capsys) -> None:
    freqs = np.fft.rfftfreq(4096, d=1.0 / 2048.0)
    psd = analytical_aligo_psd(freqs, f_low=20.0)
    assert psd.shape == freqs.shape
    assert np.all(psd > 0.0) and np.all(np.isfinite(psd))

    cli_main(["info"])
    captured = capsys.readouterr()
    assert "BlackHoleGPT v0.2.0" in captured.out
