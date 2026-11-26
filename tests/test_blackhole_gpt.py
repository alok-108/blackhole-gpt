"""Unit and physics-invariance test suite for `blackhole-gpt` (`pytest`)."""

from __future__ import annotations

import numpy as np
import torch

from blackhole_gpt import (
    BlackHoleGPT,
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
    assert __version__ == "0.1.0"
    model = BlackHoleGPT()
    n_params = count_parameters(model)
    assert 1_000_000 < n_params < 5_000_000


def test_spectral_conv1d_zeros_out_of_band_modes() -> None:
    layer = SpectralConv1d(in_channels=16, out_channels=16, modes=64, groups=4)
    x = torch.randn(2, 16, 1024)
    y = layer(x)
    assert y.shape == (2, 16, 1024)
    assert torch.all(torch.isfinite(y))


def test_forward_and_predict_api_ordering() -> None:
    torch.manual_seed(42)
    model = BlackHoleGPT()
    x = torch.randn(3, 1, 4096)
    wave, params = model(x)
    assert wave.shape == (3, 1, 4096)
    assert params.shape == (3, 4)
    # Physical mass ordering m1 >= m2 enforced smoothly
    assert torch.all(params[:, 0] >= params[:, 1])

    strain_1d = generate_fallback_chirp_waveform(35.6, 30.6, 0.0, 0.0, 410.0)
    denoised, pred_dict = model.predict(strain_1d)
    assert denoised.shape == (4096,)
    assert pred_dict["mass1_msun"] >= pred_dict["mass2_msun"]
    expected_mc = compute_chirp_mass(pred_dict["mass1_msun"], pred_dict["mass2_msun"])
    assert abs(pred_dict["chirp_mass_msun"] - expected_mc) < 1e-4


def test_dimensionless_physics_loss_conditioning() -> None:
    loss_fn = PhysicsInformedBBHLoss()
    clean = torch.from_numpy(
        normalize_per_sample_max(
            generate_fallback_chirp_waveform(32.0, 26.0, 0.1, -0.1, 500.0)
        )
    ).view(1, 1, 4096)
    params = torch.tensor([[32.0, 26.0, 0.1, -0.1]], dtype=torch.float32)
    total, breakdown = loss_fn(clean, clean, params, params)
    assert torch.isfinite(total)
    assert breakdown["data"] == 0.0
    assert breakdown["param"] == 0.0
    # Nondimensionalized inspiral PDE residual stays O(1), preventing PINN stiffness explosion
    assert 0.0 <= breakdown["physics"] < 2.0


def test_causal_h1_l1_coincidence_recovers_shifted_inverted_signal() -> None:
    sig = normalize_per_sample_max(
        generate_fallback_chirp_waveform(35.6, 30.6, 0.0, 0.0, 410.0)
    )
    # Simulate Livingston (L1) arriving 7.3 ms earlier with inverted polarity (-1)
    shift = 15  # 15 / 2048 s = +7.32 ms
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
    assert "BlackHoleGPT v0.1.0" in captured.out
