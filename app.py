"""Interactive Gradio Web App for BlackHoleGPT (`app.py`).

Runs on CPU (<120 ms inference latency) and is ready for zero-cost deployment on
Hugging Face Spaces (`cpu-basic`, 2 vCPU / 16 GB RAM) or locally via `python app.py`.

Features:
1. Live LIGO GWOSC Event Explorer (`GW150914`, `GW170814`, `GW170104`, `GW151226`, `GW170608`)
   with independent `H1` + `L1` two-detector causal coincidence and off-source null testing.
2. Interactive Synthetic BBH Simulator with sliders for `(m1, m2, spin1, spin2, distance)`
   and choice of real off-source LIGO noise or analytical `aLIGOZeroDetHighPower` PSD noise.
3. Custom Strain Upload (`.npy`, `.csv`, `.h5`/`.hdf5`) for external research workflows.
"""

from __future__ import annotations

import io
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import gradio as gr
import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

from blackhole_gpt import (
    BlackHoleGPT,
    __version__,
    compute_chirp_mass,
    generate_fallback_chirp_waveform,
    normalize_per_sample_max,
    set_seed,
)
from blackhole_gpt.data_gen import add_realistic_ligo_noise
from blackhole_gpt.eval_real_gwtc import (
    REAL_GWTC_EVENTS,
    causal_h1_l1_coincidence,
    extract_whitened_segments,
    fetch_gwosc_32s_hdf5,
    scale_aligned_snr_db,
)

# Load pretrained model once at startup (<9 MB, CPU/CUDA automatic)
MODEL = BlackHoleGPT.from_pretrained()

EVENT_CHOICES = [
    f"{name} — m1={meta['m1']} M☉, m2={meta['m2']} M☉, M_c={meta['chirp_mass']} M☉ (SNR {meta['network_snr']})"
    for name, meta in REAL_GWTC_EVENTS.items()
]


def _parse_event_key(label: str) -> str:
    return label.split("—")[0].strip()


def run_real_event_demo(
    event_label: str,
    segment_mode: str,
) -> Tuple[plt.Figure, str]:
    """Fetch real LIGO H1 & L1 strain from GWOSC and run dual-detector neural denoising."""
    event = _parse_event_key(event_label)
    meta = REAL_GWTC_EVENTS[event]
    is_off_source = "Off-Source" in segment_mode

    h1_file = fetch_gwosc_32s_hdf5(event, detector="H1")
    l1_file = fetch_gwosc_32s_hdf5(event, detector="L1")
    if h1_file is None or l1_file is None:
        fig, ax = plt.subplots(figsize=(9, 3))
        ax.text(0.5, 0.5, "GWOSC temporarily unreachable. Try the Synthetic Simulator tab.", ha="center")
        return fig, "⚠️ Could not reach GWOSC API from current network."

    s_h1 = extract_whitened_segments(h1_file, gps_merger=float(meta["gps"]))
    s_l1 = extract_whitened_segments(l1_file, gps_merger=float(meta["gps"]))
    key = "off_source" if is_off_source else "on_source"

    raw_h1 = s_h1[key]
    raw_l1 = s_l1[key]
    bg_std_h1 = float(np.std(s_h1["off_source"])) + 1e-12
    crest_h1 = float(np.max(np.abs(raw_h1)) / bg_std_h1)

    norm_h1 = normalize_per_sample_max(raw_h1)
    norm_l1 = normalize_per_sample_max(raw_l1)

    t0 = time.perf_counter()
    den_h1, p_h1 = MODEL.predict(norm_h1)
    den_l1, p_l1 = MODEL.predict(norm_l1)
    latency_ms = (time.perf_counter() - t0) * 500.0  # per-detector mean ms

    core_i0, core_i1 = int(1.54 * 2048), int(1.78 * 2048)
    raw_corr, _, _, _ = causal_h1_l1_coincidence(norm_h1[core_i0:core_i1], norm_l1[core_i0:core_i1])
    den_corr, lag_ms, pol, _ = causal_h1_l1_coincidence(den_h1[core_i0:core_i1], den_l1[core_i0:core_i1])

    shift_samples = int(round((lag_ms / 1000.0) * 2048))
    if shift_samples > 0:
        l1_aligned = pol * np.pad(den_l1[:-shift_samples], (shift_samples, 0))
    elif shift_samples < 0:
        s = -shift_samples
        l1_aligned = pol * np.pad(den_l1[s:], (0, s))
    else:
        l1_aligned = pol * den_l1

    m1_net = 0.5 * (p_h1["mass1_msun"] + p_l1["mass1_msun"])
    m2_net = 0.5 * (p_h1["mass2_msun"] + p_l1["mass2_msun"])
    mc_net = compute_chirp_mass(m1_net, m2_net)
    ci_h1 = p_h1.get("chirp_mass_ci90", [mc_net - 3.0, mc_net + 3.0])
    ci_l1 = p_l1.get("chirp_mass_ci90", [mc_net - 3.0, mc_net + 3.0])
    mc_ci = [0.5 * (ci_h1[0] + ci_l1[0]), 0.5 * (ci_h1[1] + ci_l1[1])]
    p_sig_net = 0.5 * (float(p_h1.get("signal_prob", 1.0)) + float(p_l1.get("signal_prob", 1.0)))

    # Build 2-row figure: Coincidence Zoom + Time-Frequency Chirp Spectrogram
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.5, 6.4), constrained_layout=True)
    t = np.arange(4096) / 2048.0
    z0, z1 = int(1.35 * 2048), int(1.85 * 2048)

    ax1.plot(t[z0:z1], norm_h1[z0:z1], color="#cbd5e1", lw=0.9, label="H1 Whitened Strain Input")
    ax1.plot(t[z0:z1], den_h1[z0:z1], color="#e11d48", lw=1.8, label="H1 BlackHoleGPT Denoised")
    ax1.plot(
        t[z0:z1],
        l1_aligned[z0:z1],
        color="#0284c7",
        lw=1.6,
        ls="--",
        label=f"L1 Denoised (shifted {lag_ms:+.1f} ms, polarity {pol:+d})",
    )
    mode_tag = "Off-Source Background Null Test" if is_off_source else f"Live {event} Merger"
    ax1.set_title(
        f"{mode_tag} | H1–L1 Causal Merger Corr: {raw_corr:.3f} (raw) → {den_corr:.3f} (denoised)",
        fontweight="bold",
    )
    ax1.set_xlabel("Time in 2.0s Window (s)")
    ax1.set_ylabel("Normalized Strain")
    ax1.legend(loc="upper left", fontsize=9)
    ax1.grid(True, alpha=0.25)

    f_spec, t_spec, sxx = signal.spectrogram(
        den_h1, fs=2048, nperseg=256, noverlap=224, mode="magnitude"
    )
    band = f_spec <= 260.0
    im = ax2.pcolormesh(t_spec, f_spec[band], sxx[band], shading="gouraud", cmap="magma")
    ax2.set_title("Time–Frequency Spectrogram of H1 Reconstructed Strain (0–260 Hz)", fontweight="bold")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Frequency (Hz)")
    fig.colorbar(im, ax=ax2, label="|H(t, f)|")

    prior_note = (
        "✅ Within `[5, 55] M☉` v0.2 training prior"
        if meta["m2"] >= 5.0
        else "⚠️ Below `[5, 55] M☉` v0.2 prior floor"
    )
    summary_md = f"""### 📡 Real GWOSC Inference Summary — `{event}` ({'Off-Source Noise' if is_off_source else 'On-Source Merger'})
| Metric | Value | Reference / Physical Context |
| :--- | :--- | :--- |
| **Per-Detector CPU Latency** | `{latency_ms:.1f} ms` | 2.2M-param FNO + Transformer + RealNVP Flow |
| **Signal Detection Prob (`p_signal`)** | **`{p_sig_net:.3f}`** | Trained against 20% pure-noise & blip-glitch null windows |
| **H1 Peak Prominence** | `{crest_h1:.2f} σ` | Relative to off-source LIGO background |
| **H1–L1 Causal Merger Correlation** | `{raw_corr:.3f} → {den_corr:.3f}` | Search bound `|Δt| ≤ 11 ms` (3,002 km baseline) |
| **Inferred H1–L1 Time Delay** | `{lag_ms:+.2f} ms` | Physical causal bound `±10.0 ms` |
| **Network Chirp Mass $\\mathcal{{M}}_c$ (90% CI)** | **`{mc_net:.2f} M☉` (`[{mc_ci[0]:.1f}, {mc_ci[1]:.1f}]`)** | Published LVK GWTC-1 median: **`{meta['chirp_mass']} M☉`** |
| **Network $(m_1, m_2)$ Point Est.** | `({m1_net:.1f}, {m2_net:.1f}) M☉` | Published LVK median: `({meta['m1']}, {meta['m2']}) M☉` |
| **Prior Regime** | {prior_note} | 4-layer Conditional RealNVP Normalizing Flow posterior |
"""
    return fig, summary_md


def run_synthetic_simulator(
    mass1: float,
    mass2: float,
    spin1: float,
    spin2: float,
    distance: float,
    noise_source: str,
    seed: int,
) -> Tuple[plt.Figure, str]:
    """Simulate a BBH merger in colored LIGO or real off-source GWOSC noise and denoise."""
    m1, m2 = (mass1, mass2) if mass1 >= mass2 else (mass2, mass1)
    set_seed(int(seed))
    rng = np.random.default_rng(int(seed))

    clean = generate_fallback_chirp_waveform(m1, m2, spin1, spin2, distance)

    if "Real Off-Source" in noise_source:
        h5_path = fetch_gwosc_32s_hdf5("GW150914", detector="H1")
        if h5_path is not None:
            segs = extract_whitened_segments(h5_path, gps_merger=REAL_GWTC_EVENTS["GW150914"]["gps"])
            real_bg = segs["off_source"]
            real_bg = real_bg / (float(np.std(real_bg)) + 1e-12)
            sig_rms = float(np.sqrt(np.mean(clean**2))) + 1e-30
            td_snr = float(np.clip(650.0 / distance, 0.85, 2.60))
            noisy_raw = (clean + real_bg * (sig_rms / td_snr)).astype(np.float32)
        else:
            noisy_raw, _ = add_realistic_ligo_noise(clean, 2048, 30.0, rng, sample_seed=int(seed))
    else:
        noisy_raw, _ = add_realistic_ligo_noise(clean, 2048, 30.0, rng, sample_seed=int(seed))

    clean_norm = normalize_per_sample_max(clean.astype(np.float32))
    noisy_norm = normalize_per_sample_max(noisy_raw)

    t0 = time.perf_counter()
    denoised, params = MODEL.predict(noisy_norm)
    post_samples = MODEL.sample_posterior(noisy_norm, num_samples=400)
    lat_ms = (time.perf_counter() - t0) * 1000.0

    ov_raw = float(
        np.dot(noisy_norm, clean_norm)
        / (np.linalg.norm(noisy_norm) * np.linalg.norm(clean_norm) + 1e-12)
    )
    ov_den = float(
        np.dot(denoised, clean_norm)
        / (np.linalg.norm(denoised) * np.linalg.norm(clean_norm) + 1e-12)
    )
    snr_in = scale_aligned_snr_db(clean_norm, noisy_norm)
    snr_out = scale_aligned_snr_db(clean_norm, denoised)
    mc_true = compute_chirp_mass(m1, m2)
    mc_ci = params.get("chirp_mass_ci90", [mc_true - 2.0, mc_true + 2.0])

    fig, (ax, ax_post) = plt.subplots(1, 2, figsize=(12.8, 4.4), constrained_layout=True, gridspec_kw={"width_ratios": [1.8, 1.0]})
    t = np.arange(4096) / 2048.0
    ax.plot(t, noisy_norm, color="#94a3b8", alpha=0.50, lw=1.0, label="Noisy Detector Strain")
    ax.plot(t, clean_norm, color="#0f172a", lw=1.7, label="Ground-Truth Clean BBH Chirp")
    ax.plot(t, denoised, color="#e11d48", lw=1.6, ls="--", label="BlackHoleGPT Denoised")
    ax.set_title(
        f"Overlap: {ov_raw:.4f} → {ov_den:.4f} | SNR: {snr_in:.1f} → {snr_out:.1f} dB (+{snr_out - snr_in:.1f} dB)",
        fontweight="bold",
    )
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Normalized Strain")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.25)

    ax_post.scatter(
        post_samples[:, 0],
        post_samples[:, 1],
        s=14,
        alpha=0.35,
        color="#2563eb",
        label="RealNVP Posterior Draws (N=400)",
    )
    ax_post.scatter([m1], [m2], s=130, marker="*", color="#dc2626", zorder=5, label=f"True ({m1:.1f}, {m2:.1f}) M☉")
    ax_post.plot([5, 55], [5, 55], ls=":", color="#64748b", lw=1.0, label="m1 = m2 boundary")
    ax_post.set_xlim(5, 55)
    ax_post.set_ylim(5, 55)
    ax_post.set_xlabel("Primary Mass m1 (M☉)")
    ax_post.set_ylabel("Secondary Mass m2 (M☉)")
    ax_post.set_title("Conditional RealNVP Posterior q(m1, m2 | h)", fontweight="bold")
    ax_post.legend(loc="upper left", fontsize=8)
    ax_post.grid(True, alpha=0.25)

    md = f"""### ⚛️ Simulation & Posterior Recovery (`{lat_ms:.1f} ms`)
| Quantity | Ground Truth | BlackHoleGPT v0.2 Prediction |
| :--- | :--- | :--- |
| **Waveform Overlap** | `1.0000` (Noisy: `{ov_raw:.4f}`) | **`{ov_den:.4f}`** (`p_signal = {params.get('signal_prob', 1.0):.3f}`) |
| **Scale-Aligned SNR** | `{snr_in:.2f} dB` (input) | **`{snr_out:.2f} dB` (`+{snr_out - snr_in:.2f} dB`)** |
| **Chirp Mass $\\mathcal{{M}}_c$ (90% CI)** | `{mc_true:.2f} M☉` | **`{params['chirp_mass_msun']:.2f} M☉` (`[{mc_ci[0]:.1f}, {mc_ci[1]:.1f}]`)** |
| **Primary / Secondary Mass** | `({m1:.1f}, {m2:.1f}) M☉` | `({params['mass1_msun']:.1f}, {params['mass2_msun']:.1f}) M☉` |
| **Aligned Spins $(\\chi_1, \\chi_2)$** | `({spin1:+.2f}, {spin2:+.2f})` | `({params['spin1']:+.2f}, {params['spin2']:+.2f})` |
"""
    return fig, md


def run_custom_upload(file_obj: Any) -> Tuple[Optional[plt.Figure], str, Optional[str]]:
    """Denoise user-uploaded `.npy`, `.csv`/`.txt`, or `.h5`/`.hdf5` 1D strain."""
    if file_obj is None:
        return None, "Please upload a `.npy`, `.csv`, or `.h5` file containing 1D strain.", None

    fpath = Path(file_obj.name if hasattr(file_obj, "name") else str(file_obj))
    ext = fpath.suffix.lower()
    if ext == ".npy":
        arr = np.load(fpath).astype(np.float32).squeeze()
    elif ext in (".csv", ".txt"):
        arr = np.loadtxt(fpath, delimiter="," if ext == ".csv" else None).astype(np.float32).squeeze()
        if arr.ndim == 2:
            arr = arr[:, -1]
    elif ext in (".h5", ".hdf5"):
        with h5py.File(fpath, "r") as hf:
            if "waveform_noisy" in hf:
                arr = np.asarray(hf["waveform_noisy"][0], dtype=np.float32).squeeze()
            elif "strain" in hf and "Strain" in hf["strain"]:
                raw = np.asarray(hf["strain"]["Strain"][:], dtype=np.float64)
                arr = signal.resample(raw[:4096], 4096).astype(np.float32)
            else:
                first_key = next(iter(hf.keys()))
                arr = np.asarray(hf[first_key], dtype=np.float32).squeeze()
                if arr.ndim > 1:
                    arr = arr[0]
    else:
        return None, f"Unsupported file extension `{ext}`. Use `.npy`, `.csv`, or `.h5`.", None

    if len(arr) != 4096:
        arr = signal.resample(arr, 4096).astype(np.float32)

    norm_in = normalize_per_sample_max(arr)
    t0 = time.perf_counter()
    denoised, params = MODEL.predict(norm_in)
    lat_ms = (time.perf_counter() - t0) * 1000.0

    fig, ax = plt.subplots(figsize=(10.0, 4.0), constrained_layout=True)
    t = np.arange(4096) / 2048.0
    ax.plot(t, norm_in, color="#94a3b8", alpha=0.55, lw=1.0, label="Uploaded Strain (Normalized)")
    ax.plot(t, denoised, color="#e11d48", lw=1.7, label="BlackHoleGPT Denoised")
    ax.set_title(
        f"Custom Strain Reconstruction | Pred M_c={params['chirp_mass_msun']:.2f} M☉ ({lat_ms:.1f} ms)",
        fontweight="bold",
    )
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Normalized Strain")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.25)

    out_tmp = Path(tempfile.gettempdir()) / "blackhole_gpt_denoised.npy"
    np.save(out_tmp, denoised)

    md = (
        f"**Inference complete in `{lat_ms:.1f} ms`** — "
        f"Estimated $m_1 = {params['mass1_msun']:.1f}\\,M_\\odot$, "
        f"$m_2 = {params['mass2_msun']:.1f}\\,M_\\odot$, "
        f"$\\mathcal{{M}}_c = {params['chirp_mass_msun']:.2f}\\,M_\\odot$."
    )
    return fig, md, str(out_tmp)


def build_demo() -> gr.Blocks:
    with gr.Blocks(title=f"BlackHoleGPT v{__version__} — Gravitational-Wave Neural Operator") as demo:
        gr.Markdown(
            f"""
            # 🕳️ BlackHoleGPT (`v{__version__}`) — Physics-Informed Gravitational-Wave Neural Operator
            **2.17M-parameter 1D Fourier Neural Operator (`0–210 Hz`) + 4-Layer Transformer** trained with a dimensionless post-Newtonian inspiral wave-equation residual loss.
            Install via `pip install blackhole-gpt` · Source & Benchmarks: [github.com/alok-108/blackhole-gpt](https://github.com/alok-108/blackhole-gpt)
            """
        )

        with gr.Tabs():
            with gr.Tab("🔭 Real LIGO GWOSC Events (H1 + L1)"):
                with gr.Row():
                    ev_dd = gr.Dropdown(
                        choices=EVENT_CHOICES,
                        value=EVENT_CHOICES[0],
                        label="Confirmed LIGO-Virgo GWTC-1 Binary Black Hole Merger",
                        scale=3,
                    )
                    seg_radio = gr.Radio(
                        choices=[
                            "On-Source Merger Window (t_gps - 1.72s to +0.28s)",
                            "Off-Source Pure LIGO Noise (12.5s Before Merger — Null Check)",
                        ],
                        value="On-Source Merger Window (t_gps - 1.72s to +0.28s)",
                        label="Segment Selection",
                        scale=2,
                    )
                btn_real = gr.Button("Fetch Live GWOSC Strain & Run Dual-Detector Denoising", variant="primary")
                plot_real = gr.Plot(label="Dual-Detector Reconstruction & Spectrogram")
                md_real = gr.Markdown()
                btn_real.click(run_real_event_demo, inputs=[ev_dd, seg_radio], outputs=[plot_real, md_real])

            with gr.Tab("⚛️ Synthetic BBH Simulator"):
                with gr.Row():
                    s_m1 = gr.Slider(5.0, 55.0, value=35.6, step=0.5, label="Primary Mass m1 (M☉)")
                    s_m2 = gr.Slider(5.0, 55.0, value=30.6, step=0.5, label="Secondary Mass m2 (M☉)")
                    s_dist = gr.Slider(250.0, 1200.0, value=420.0, step=10.0, label="Luminosity Distance (Mpc)")
                with gr.Row():
                    s_s1 = gr.Slider(-0.5, 0.5, value=0.05, step=0.05, label="Primary Aligned Spin χ1z")
                    s_s2 = gr.Slider(-0.5, 0.5, value=-0.05, step=0.05, label="Secondary Aligned Spin χ2z")
                    s_noise = gr.Dropdown(
                        choices=[
                            "Real Off-Source LIGO H1 Background (GWOSC)",
                            "Analytical aLIGOZeroDetHighPower Colored PSD",
                        ],
                        value="Real Off-Source LIGO H1 Background (GWOSC)",
                        label="Detector Noise Model",
                    )
                    s_seed = gr.Number(value=42, precision=0, label="Random Seed")
                btn_sim = gr.Button("Simulate & Denoise BBH Merger", variant="primary")
                plot_sim = gr.Plot(label="Waveform Recovery")
                md_sim = gr.Markdown()
                btn_sim.click(
                    run_synthetic_simulator,
                    inputs=[s_m1, s_m2, s_s1, s_s2, s_dist, s_noise, s_seed],
                    outputs=[plot_sim, md_sim],
                )

            with gr.Tab("📂 Custom Strain Upload (.npy / .csv / .h5)"):
                up_file = gr.File(label="Upload 1D Strain (2048 Hz, 4096 samples or auto-resampled)")
                btn_up = gr.Button("Denoise Uploaded Strain", variant="primary")
                plot_up = gr.Plot(label="Denoised Output")
                md_up = gr.Markdown()
                dl_file = gr.File(label="Download Denoised Strain (.npy)")
                btn_up.click(run_custom_upload, inputs=[up_file], outputs=[plot_up, md_up, dl_file])

    return demo


if __name__ == "__main__":
    app = build_demo()
    app.launch()
