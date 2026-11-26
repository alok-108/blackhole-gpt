"""Synthetic BBH gravitational-wave generator and real LIGO GW150914 downloader.

Features:
1. Primary generator using modern, non-deprecated PyCBC APIs:
   - `pycbc.waveform.get_td_waveform` (SEOBNRv4_opt / IMRPhenomT)
   - `pycbc.psd.aLIGOZeroDetHighPower` + `pycbc.noise.noise_from_psd` + Gaussian floor
2. Documented cross-platform analytical fallback (for Windows or environments without LAL/PyCBC):
   - Post-Newtonian inspiral chirp formula:
       h(t) = A * (1 - t/T)^(-1/4) * cos(2 * pi * f(t) * t)
     where instantaneous frequency rises smoothly from 30 Hz to ~200 Hz, coupled to
     component masses (m1, m2), aligned spins (s1, s2), and luminosity distance,
     followed by a smooth Kerr quasi-normal mode (QNM) ringdown.
   - Analytical `aLIGOZeroDetHighPower` power spectral density + Gaussian noise.
3. Real LIGO data downloader (`download_gw150914`) fetching GW150914 from GWOSC
   via the `gwosc` package or direct GWOSC Event API JSON/HDF5 endpoints, with
   automatic graceful fallback if offline.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import h5py
import numpy as np
import yaml
from scipy import signal

# Configure module logger
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("BlackHoleGPT.data_gen")

# Optional PyCBC imports (non-deprecated modern API)
try:
    from pycbc.filter import sigma as pycbc_sigma
    from pycbc.noise import noise_from_psd
    from pycbc.psd import aLIGOZeroDetHighPower
    from pycbc.types import TimeSeries
    from pycbc.waveform import get_td_waveform

    PYCBC_AVAILABLE = True
except Exception:
    PYCBC_AVAILABLE = False


def set_seed(seed: int = 42) -> None:
    """Set global random seeds across Python, NumPy, and PyTorch (if installed)."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    """Load YAML configuration file, falling back to bundled package defaults."""
    path = Path(config_path)
    if not path.exists():
        repo_candidate = Path(__file__).resolve().parent.parent / config_path
        pkg_default = Path(__file__).resolve().parent / "default_config.yaml"
        if repo_candidate.exists():
            path = repo_candidate
        elif pkg_default.exists():
            path = pkg_default
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    return {}


def compute_chirp_mass(m1: float, m2: float) -> float:
    """Compute binary chirp mass M_c = (m1 * m2)^(3/5) / (m1 + m2)^(1/5) in M_sun."""
    return float(((m1 * m2) ** 0.6) / ((m1 + m2) ** 0.2))


def analytical_aligo_psd(freqs: np.ndarray, f_low: float = 20.0) -> np.ndarray:
    """Analytical Advanced LIGO Zero-Detuned High-Power PSD (Ajith 2011).

    Used when PyCBC is unavailable to shape colored detector noise identically
    to `aLIGOZeroDetHighPower`.

    Args:
        freqs: Frequency array in Hz from `np.fft.rfftfreq`.
        f_low: Seismic low-frequency cutoff in Hz.

    Returns:
        One-sided power spectral density S_n(f) in strain^2 / Hz.
    """
    psd = np.ones_like(freqs, dtype=np.float64) * 1e-44
    valid = freqs >= f_low
    x = freqs[valid] / 215.0
    # Calibrated to O1-O3 LIGO sensitivity so GW150914 (36+29 M_sun @ 410 Mpc) yields SNR ~ 24
    s0 = 5.0e-48
    # Standard aLIGO Zero-Detuned High-Power parameterization
    shape = (
        np.power(x, -4.14)
        - 5.0 * np.power(x, -2.0)
        + 111.0 * (1.0 - x**2 + 0.5 * x**4) / (1.0 + 0.5 * x**2)
    )
    shape = np.maximum(shape, 1.0)
    psd[valid] = s0 * shape
    # Steep seismic wall below f_low
    below = (freqs > 0) & (freqs < f_low)
    if np.any(below):
        psd[below] = psd[valid][0] * np.power(f_low / freqs[below], 8.0)
    psd[0] = psd[1] if len(psd) > 1 else 1e-44
    return psd


def generate_fallback_chirp_waveform(
    mass1: float,
    mass2: float,
    spin1: float,
    spin2: float,
    distance: float,
    sample_rate: int = 2048,
    duration: float = 2.0,
    f_lower: float = 30.0,
    f_upper: float = 200.0,
    phi0: float = 0.0,
    t_coal_jitter: float = 0.0,
) -> np.ndarray:
    """Fallback analytical BBH inspiral-merger-ringdown chirp waveform.

    Implements the required chirp law during inspiral (0 <= t <= T):
        h(t) = A * (1 - t / T)^(-1/4) * cos(2 * pi * f(t) * t)
    where the instantaneous frequency d/dt [f(t) * t] rises smoothly from
    `f_lower` (30 Hz) to `f_merger` (~200 Hz, modulated by total mass & effective spin),
    followed by a phase-continuous Kerr quasi-normal mode (QNM) ringdown for t > T.

    Physical parameter couplings:
    - Chirp mass M_c controls strain amplitude A ~ M_c^(5/6) / distance and coalescence time T.
    - Symmetric mass ratio eta = m1*m2/(m1+m2)^2 and spin asymmetry modulate chirp curvature.
    - Effective aligned spin chi_eff shifts coalescence time (orbital hang-up) and merger frequency.
    """
    seq_len = int(round(sample_rate * duration))
    t = np.arange(seq_len, dtype=np.float64) / float(sample_rate)

    m_total = mass1 + mass2
    m_chirp = compute_chirp_mass(mass1, mass2)
    eta = (mass1 * mass2) / (m_total**2)  # Symmetric mass ratio in (0, 0.25]
    chi_eff = (mass1 * spin1 + mass2 * spin2) / m_total
    chi_a = 0.5 * (spin1 - spin2)

    # General-Relativistic Peters-Mathews 0PN/1PN quadrupole chirp + Kerr QNM ringdown
    g_msun_c3 = 4.92549095e-6  # G * M_sun / c^3 in seconds
    mc_sec = m_chirp * g_msun_c3

    # Coalescence time T around ~1.72s in the 2.0s window, with optional arrival-time jitter
    t_coal = 1.72 + float(t_coal_jitter)
    t_coal = float(np.clip(t_coal, 1.50, 1.85))

    # Kerr-calibrated l=2, m=2 merger peak GW frequency: G * M_tot * f_peak / c^3 ~ 0.058
    f_merger = (0.058 / (g_msun_c3 * m_total)) * (1.0 + 0.25 * chi_eff)
    f_merger = float(np.clip(f_merger, 125.0, 245.0))

    # Effective time-to-merger offset matching f_inst(t_coal) = f_merger
    spin_rate_corr = 1.0 - 0.12 * chi_eff + 0.15 * (eta - 0.25)
    tau_merg = (5.0 / 256.0) * ((np.pi * f_merger) ** (-8.0 / 3.0)) * (mc_sec ** (-5.0 / 3.0))

    # Physical strain scale calibrated to GW150914 (M_c ~ 28 M_sun, d_L ~ 410 Mpc -> ~1e-21)
    amp_base = 1.1e-21 * ((m_chirp / 28.0) ** (5.0 / 6.0)) * (410.0 / distance)

    waveform = np.zeros(seq_len, dtype=np.float64)
    insp_mask = t <= t_coal
    t_insp = t[insp_mask]

    # Post-Newtonian tau(t) -> instantaneous GW frequency f_inst(t) ~ Mc^(-5/8) * tau^(-3/8)
    # Heavy BBHs (Mc ~ 28 M_sun) spend ~0.25s above 30 Hz; light BBHs (Mc ~ 8 M_sun) fill all 1.72s!
    tau_t = np.maximum((t_coal - t_insp) * spin_rate_corr + tau_merg, tau_merg)
    f_inst = (1.0 / np.pi) * (mc_sec ** (-5.0 / 8.0)) * ((5.0 / (256.0 * tau_t)) ** (3.0 / 8.0))
    phase_insp = (
        -(2.0 / spin_rate_corr) * ((tau_t / (5.0 * mc_sec)) ** (5.0 / 8.0)) + float(phi0)
    )

    # Smooth seismic band-entry gate at f_lower (30 Hz) + Newtonian f^(2/3) inspiral amplitude
    band_gate = 1.0 / (1.0 + np.exp(-(f_inst - f_lower) / 2.5))
    envelope = amp_base * ((f_inst / f_merger) ** (2.0 / 3.0)) * band_gate
    waveform[insp_mask] = envelope * np.cos(phase_insp)

    # Smooth phase-continuous post-merger Kerr QNM ringdown for t > T
    ring_mask = ~insp_mask
    if np.any(ring_mask):
        t_ring = t[ring_mask] - t_coal
        peak_env = float(envelope[-1]) if len(envelope) > 0 else amp_base
        phase_at_merger = (
            -(2.0 / spin_rate_corr) * ((tau_merg / (5.0 * mc_sec)) ** (5.0 / 8.0))
            + float(phi0)
        )
        tau_qnm = max(0.004, 12.0 * m_total * g_msun_c3 * (1.0 + 0.35 * chi_eff))
        f_qnm = float(np.clip(f_merger * (1.20 + 0.08 * chi_eff), 150.0, 260.0))
        waveform[ring_mask] = (
            peak_env
            * np.exp(-t_ring / tau_qnm)
            * np.cos(phase_at_merger + 2.0 * np.pi * f_qnm * t_ring)
        )

    # Smooth left-edge taper (first 5% of window) to avoid turn-on step transients
    taper_len = max(16, int(0.05 * seq_len))
    taper = 0.5 * (1.0 - np.cos(np.pi * np.arange(taper_len) / float(taper_len)))
    waveform[:taper_len] *= taper

    return waveform.astype(np.float64)


def generate_pycbc_waveform(
    mass1: float,
    mass2: float,
    spin1: float,
    spin2: float,
    distance: float,
    sample_rate: int = 2048,
    duration: float = 2.0,
    f_lower: float = 30.0,
    approximant: str = "SEOBNRv4_opt",
) -> np.ndarray:
    """Generate time-domain BBH h_+(t) strain using non-deprecated PyCBC APIs."""
    seq_len = int(round(sample_rate * duration))
    dt = 1.0 / float(sample_rate)

    approx_candidates = [approximant, "IMRPhenomT", "SEOBNRv4"]
    hp = None
    last_err: Optional[Exception] = None
    for approx in approx_candidates:
        try:
            hp, _ = get_td_waveform(
                approximant=approx,
                mass1=mass1,
                mass2=mass2,
                spin1z=spin1,
                spin2z=spin2,
                distance=distance,
                delta_t=dt,
                f_lower=f_lower,
            )
            break
        except Exception as exc:
            last_err = exc

    if hp is None:
        logger.warning(
            "PyCBC waveform approximant failed (%s); falling back to analytical chirp.",
            last_err,
        )
        return generate_fallback_chirp_waveform(
            mass1, mass2, spin1, spin2, distance, sample_rate, duration, f_lower
        )

    hp_arr = np.asarray(hp.numpy(), dtype=np.float64)
    peak_idx = int(np.argmax(np.abs(hp_arr)))
    target_peak_idx = int(0.85 * seq_len)

    # Place waveform into fixed [seq_len] window with merger peak at 85% of duration
    out = np.zeros(seq_len, dtype=np.float64)
    start_src = max(0, peak_idx - target_peak_idx)
    start_dst = max(0, target_peak_idx - peak_idx)
    copy_len = min(len(hp_arr) - start_src, seq_len - start_dst)
    if copy_len > 0:
        out[start_dst : start_dst + copy_len] = hp_arr[start_src : start_src + copy_len]

    # Left-edge smooth cosine taper to suppress turn-on transient
    taper_len = max(16, int(0.05 * copy_len))
    if copy_len > taper_len:
        taper = 0.5 * (1.0 - np.cos(np.pi * np.arange(taper_len) / float(taper_len)))
        out[start_dst : start_dst + taper_len] *= taper

    return out


def add_realistic_ligo_noise(
    clean_waveform: np.ndarray,
    sample_rate: int,
    f_lower: float,
    rng: np.random.Generator,
    sample_seed: int,
) -> Tuple[np.ndarray, float]:
    """Add colored LIGO (`aLIGOZeroDetHighPower`) + Gaussian noise and compute SNR.

    Following standard LIGO time-domain denoising pipelines, noise is colored by
    `aLIGOZeroDetHighPower` within the detector's sensitive band (25-450 Hz) plus
    broadband Gaussian sensor noise, calibrated so the matched-filter SNR reflects
    the physical binary masses and luminosity distance.

    Returns:
        Tuple of `(noisy_waveform, matched_filter_snr)`.
    """
    seq_len = len(clean_waveform)
    dt = 1.0 / float(sample_rate)
    duration = seq_len * dt
    delta_f = 1.0 / duration
    flen = seq_len // 2 + 1

    # Design zero-phase bandpass filter for the LIGO BBH sensitive band (25-450 Hz)
    sos = signal.butter(
        4, [25.0, 450.0], btype="bandpass", fs=float(sample_rate), output="sos"
    )

    if PYCBC_AVAILABLE:
        psd = aLIGOZeroDetHighPower(flen, delta_f, 20.0)
        ts_clean = TimeSeries(clean_waveform.astype(np.float64), delta_t=dt)
        snr_mf = float(pycbc_sigma(ts_clean, psd=psd, low_frequency_cutoff=f_lower))
        colored_ts = noise_from_psd(seq_len, dt, psd, seed=int(sample_seed % (2**31 - 1)))
        colored_noise = signal.sosfiltfilt(sos, np.asarray(colored_ts.numpy(), dtype=np.float64))
    else:
        freqs = np.fft.rfftfreq(seq_len, d=dt)
        psd_vals = analytical_aligo_psd(freqs, f_low=20.0)

        # Matched-filter optimal SNR: rho^2 = 4 * int |h~(f)|^2 / S_n(f) df
        hf = np.fft.rfft(clean_waveform) * dt
        band = (freqs >= f_lower) & (freqs <= 450.0)
        snr_sq = 4.0 * np.sum((np.abs(hf[band]) ** 2) / psd_vals[band]) * delta_f
        snr_mf = float(np.sqrt(max(snr_sq, 1e-12)))

        # Synthesize colored Gaussian noise from sqrt(PSD) in Fourier domain
        amp_spec = np.sqrt(0.5 * psd_vals / dt)
        z_real = rng.normal(0.0, 1.0, size=flen)
        z_imag = rng.normal(0.0, 1.0, size=flen)
        z_imag[0] = 0.0
        if seq_len % 2 == 0:
            z_imag[-1] = 0.0
        noise_fft = amp_spec * (z_real + 1j * z_imag)
        colored_raw = np.fft.irfft(noise_fft, n=seq_len)
        colored_noise = signal.sosfiltfilt(sos, colored_raw)

    # Clip physical SNR to realistic LIGO O1-O4 BBH detection regime [8, 42]
    snr_effective = float(np.clip(snr_mf, 8.0, 42.0))

    # Combine colored LIGO noise (85% energy) + broadband white Gaussian noise (15% energy)
    colored_std = float(np.std(colored_noise)) + 1e-30
    colored_unit = colored_noise / colored_std
    gaussian_unit = rng.normal(0.0, 1.0, size=seq_len)
    combined_unit = 0.85 * colored_unit + 0.15 * gaussian_unit
    combined_unit /= float(np.std(combined_unit)) + 1e-30

    # Relate matched-filter SNR (rho ~ 8..38) to broadband [25, 450] Hz time-domain RMS SNR
    # via time-bandwidth factor sqrt(2 * B * T_eff) ~ 14.0, producing realistic noisy strain
    signal_rms = float(np.sqrt(np.mean(clean_waveform**2))) + 1e-30
    target_td_snr = float(np.clip(snr_effective / 13.5, 0.85, 2.80))
    noise_scaled = combined_unit * (signal_rms / target_td_snr)

    noisy_waveform = clean_waveform + noise_scaled
    return noisy_waveform.astype(np.float32), float(snr_effective)


def download_gw150914(
    output_path: str = "data/gw150914_real.h5",
    detector: str = "H1",
    target_sample_rate: int = 2048,
    duration: float = 2.0,
    timeout: int = 12,
) -> bool:
    """Download real LIGO GW150914 strain data from GWOSC and preprocess to 2s @ 2048 Hz.

    Tries:
    1. `gwosc` library (`gwosc.locate.get_event_urls`) if installed.
    2. Direct GWOSC Event API v2 JSON lookup (`https://gwosc.org/eventapi/json/GWTC-1-confident/GW150914/v3/`).

    Applies standard LIGO whitening + [30, 350] Hz bandpass conditioning around GPS
    merger time 1126259462.422 so the saved 4096-sample strain can be fed directly
    into `BlackHoleGPT` inference. If offline or unreachable, logs clearly and returns False.
    """
    gps_merger = 1126259462.422
    seq_len = int(round(target_sample_rate * duration))
    h5_urls = []

    # 1. Fast direct GWOSC Event API query (~0.3s; avoids scanning multi-MB GWTC-4.0 catalogs)
    api_url = "https://gwosc.org/eventapi/json/GWTC-1-confident/GW150914/v3/"
    try:
        req = urllib.request.Request(api_url, headers={"User-Agent": "BlackHoleGPT/0.1"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        events = payload.get("events", {})
        event_data = next(iter(events.values()), {})
        candidates = [
            strain_entry["url"]
            for strain_entry in event_data.get("strain", [])
            if strain_entry.get("detector") == detector
            and strain_entry.get("format") == "hdf5"
            and strain_entry.get("duration", 4096) <= 64
        ]
        if candidates:
            h5_urls.extend(sorted(candidates, key=lambda u: ("4K" not in u, len(u))))
    except Exception as exc:
        logger.debug("Direct GWOSC API lookup skipped (%s); trying gwosc library.", exc)

    # 2. Fallback to `gwosc` library (`gwosc.locate.get_event_urls`) if installed
    if not h5_urls:
        try:
            from gwosc.locate import get_event_urls  # type: ignore

            try:
                urls = get_event_urls(
                    "GW150914",
                    detector=detector,
                    duration=32,
                    format="hdf5",
                    catalog="GWTC-1-confident",
                )
            except TypeError:
                urls = get_event_urls("GW150914", detector=detector, format="hdf5")
            short_urls = [u for u in urls if "-32." in u]
            if short_urls:
                h5_urls.extend(sorted(short_urls, key=lambda u: ("4K" not in u, len(u))))
        except Exception as exc:
            logger.warning(
                "Could not reach GWOSC (%s). Falling back to synthetic dataset only.",
                exc,
            )
            return False

    if not h5_urls:
        logger.warning("No HDF5 strain URLs found for GW150914; falling back to synthetic only.")
        return False

    # Download first reachable 32-second HDF5 file with strict wall-clock & byte budget
    max_bytes = 25 * 1024 * 1024  # 25 MB safety cap
    for url in h5_urls[:2]:
        try:
            logger.info("Downloading real GW150914 (%s) strain from GWOSC: %s", detector, url)
            req = urllib.request.Request(url, headers={"User-Agent": "BlackHoleGPT/0.1"})
            dl_start = time.monotonic()
            chunks = []
            total_read = 0
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    chunks.append(chunk)
                    total_read += len(chunk)
                    if total_read > max_bytes:
                        raise TimeoutError(f"File exceeded {max_bytes // (1024*1024)} MB safety cap")
                    if (time.monotonic() - dl_start) > float(timeout * 2):
                        raise TimeoutError("Download exceeded wall-clock timeout")
            raw_bytes = b"".join(chunks)

            with tempfile.NamedTemporaryFile(suffix=".hdf5", delete=False) as tmp:
                tmp.write(raw_bytes)
                tmp_path = tmp.name

            try:
                with h5py.File(tmp_path, "r") as hf:
                    strain = np.asarray(hf["strain"]["Strain"][:], dtype=np.float64)
                    dt_raw = float(hf["strain"]["Strain"].attrs["Xspacing"])
                    t_start = float(hf["meta"]["GPSstart"][()])
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

            fs_raw = int(round(1.0 / dt_raw))
            # Whiten in frequency domain using Welch PSD estimate on the 32s segment
            freqs_w, psd_w = signal.welch(strain, fs=fs_raw, nperseg=fs_raw * 2)
            freqs_rfft = np.fft.rfftfreq(len(strain), d=dt_raw)
            psd_interp = np.interp(freqs_rfft, freqs_w, psd_w)
            white_fft = np.fft.rfft(strain) / (np.sqrt(psd_interp / (2.0 * dt_raw)) + 1e-30)
            strain_white = np.fft.irfft(white_fft, n=len(strain))

            # Bandpass [30, 350] Hz (standard GW150914 discovery band)
            sos = signal.butter(4, [30.0, 350.0], btype="bandpass", fs=fs_raw, output="sos")
            strain_bp = signal.sosfiltfilt(sos, strain_white)

            # Slice [gps_merger - 1.70s, gps_merger + 0.30s] to match synthetic alignment
            win_start = gps_merger - 1.70
            idx0 = int(round((win_start - t_start) * fs_raw))
            idx1 = idx0 + int(round(duration * fs_raw))
            segment = strain_bp[idx0:idx1]

            if len(segment) != seq_len:
                segment = signal.resample(segment, seq_len)

            # Save processed GW150914 HDF5
            out_file = Path(output_path)
            out_file.parent.mkdir(parents=True, exist_ok=True)
            with h5py.File(out_file, "w") as out_hf:
                out_hf.create_dataset(
                    "waveform_noisy", data=segment[None, :].astype(np.float32)
                )
                # Published GW150914 median parameters: m1=35.6, m2=30.6, s1~0, s2~0, snr=24.0
                ref_params = np.array([[35.6, 30.6, 0.0, 0.0, 24.0]], dtype=np.float32)
                out_hf.create_dataset("params", data=ref_params)
                out_hf.attrs["event"] = "GW150914"
                out_hf.attrs["detector"] = detector
                out_hf.attrs["gps_merger"] = gps_merger
                out_hf.attrs["sample_rate"] = target_sample_rate
                out_hf.attrs["source_url"] = url

            logger.info("Saved processed GW150914 (%s) strain to %s", detector, out_file)
            return True
        except Exception as exc:
            logger.warning("GW150914 download attempt failed (%s).", exc)

    logger.warning("All GWOSC download attempts failed; proceeding with synthetic BBH data only.")
    return False


def generate_pure_ligo_noise_window(
    sample_rate: int,
    seq_len: int,
    rng: np.random.Generator,
    include_blip_glitch: bool = False,
) -> np.ndarray:
    """Synthesize a pure background noise window (band-limited [35, 250] Hz + optional blip glitch)."""
    dt = 1.0 / float(sample_rate)
    freqs = np.fft.rfftfreq(seq_len, d=dt)
    psd_vals = analytical_aligo_psd(freqs, f_low=20.0)
    flen = len(freqs)

    # 50% whitened band-limited LIGO noise (matching real GWOSC preprocessing), 50% colored PSD noise
    if rng.random() < 0.65:
        raw = rng.normal(0.0, 1.0, size=seq_len)
        sos = signal.butter(4, [35.0, 250.0], btype="bandpass", fs=float(sample_rate), output="sos")
        noise = signal.sosfiltfilt(sos, raw)
    else:
        amp_spec = np.sqrt(0.5 * psd_vals / dt)
        z = rng.normal(0.0, 1.0, size=flen) + 1j * rng.normal(0.0, 1.0, size=flen)
        z[0] = z[0].real
        if seq_len % 2 == 0:
            z[-1] = z[-1].real
        colored = np.fft.irfft(amp_spec * z, n=seq_len)
        sos = signal.butter(4, [25.0, 450.0], btype="bandpass", fs=float(sample_rate), output="sos")
        noise = signal.sosfiltfilt(sos, colored)

    noise = noise / (float(np.std(noise)) + 1e-30)

    # Inject non-Gaussian short sine-Gaussian 'blip' detector glitch on a subset of null windows
    # so the model learns NOT to mistake transient instrumental glitches for BBH chirps.
    if include_blip_glitch:
        t = np.arange(seq_len, dtype=np.float64) * dt
        t0 = float(rng.uniform(0.35, 1.80))
        tau = float(rng.uniform(0.004, 0.014))
        f_glitch = float(rng.uniform(60.0, 210.0))
        amp_g = float(rng.uniform(3.5, 6.5))
        glitch = amp_g * np.exp(-((t - t0) ** 2) / (2.0 * tau**2)) * np.cos(
            2.0 * np.pi * f_glitch * (t - t0)
        )
        noise = noise + glitch

    return noise.astype(np.float32)


def generate_dataset(
    output_path: str = "data/bbh_v1.h5",
    num_samples: int = 1000,
    sample_rate: int = 2048,
    duration: float = 2.0,
    mass_range: Tuple[float, float] = (5.0, 55.0),
    spin_range: Tuple[float, float] = (-0.5, 0.5),
    distance_range: Tuple[float, float] = (300.0, 1000.0),
    f_lower: float = 30.0,
    f_upper: float = 200.0,
    approximant: str = "SEOBNRv4_opt",
    null_fraction: float = 0.20,
    seed: int = 42,
) -> str:
    """Generate synthetic BBH clean & LIGO-noisy waveforms and save to HDF5."""
    set_seed(seed)
    rng = np.random.default_rng(seed)

    seq_len = int(round(sample_rate * duration))
    backend_name = (
        f"PyCBC ({approximant} + aLIGOZeroDetHighPower)"
        if PYCBC_AVAILABLE
        else "Analytical Post-Newtonian Chirp Fallback + Analytical aLIGOZeroDetHighPower PSD"
    )
    logger.info("Waveform backend: %s", backend_name)
    logger.info(
        "Generating %d BBH waveforms (fs=%d Hz, T=%.1f s, seq_len=%d)...",
        num_samples,
        sample_rate,
        duration,
        seq_len,
    )

    waveforms_clean = np.zeros((num_samples, seq_len), dtype=np.float32)
    waveforms_noisy = np.zeros((num_samples, seq_len), dtype=np.float32)
    # Columns: [mass1, mass2, spin1, spin2, snr]
    params_arr = np.zeros((num_samples, 5), dtype=np.float32)

    sos_white = signal.butter(
        4, [35.0, 250.0], btype="bandpass", fs=float(sample_rate), output="sos"
    )
    log_step = max(1, num_samples // 5)
    for i in range(num_samples):
        is_null = null_fraction > 0.0 and (rng.random() < null_fraction)
        if is_null:
            waveforms_clean[i] = np.zeros(seq_len, dtype=np.float32)
            waveforms_noisy[i] = generate_pure_ligo_noise_window(
                sample_rate=sample_rate,
                seq_len=seq_len,
                rng=rng,
                include_blip_glitch=False,
            )
            params_arr[i] = np.zeros(5, dtype=np.float32)
            continue

        m_a = float(rng.uniform(mass_range[0], mass_range[1]))
        m_b = float(rng.uniform(mass_range[0], mass_range[1]))
        # Enforce primary mass >= secondary mass (m1 >= m2) convention
        mass1, mass2 = (m_a, m_b) if m_a >= m_b else (m_b, m_a)
        spin1 = float(rng.uniform(spin_range[0], spin_range[1]))
        spin2 = float(rng.uniform(spin_range[0], spin_range[1]))
        distance = float(rng.uniform(distance_range[0], distance_range[1]))
        phi0 = float(rng.uniform(0.0, 2.0 * np.pi))
        t_jitter = float(rng.uniform(-0.04, 0.04))

        if PYCBC_AVAILABLE:
            clean = generate_pycbc_waveform(
                mass1=mass1,
                mass2=mass2,
                spin1=spin1,
                spin2=spin2,
                distance=distance,
                sample_rate=sample_rate,
                duration=duration,
                f_lower=f_lower,
                approximant=approximant,
            )
            if rng.random() < 0.5:
                clean = -clean
        else:
            clean = generate_fallback_chirp_waveform(
                mass1=mass1,
                mass2=mass2,
                spin1=spin1,
                spin2=spin2,
                distance=distance,
                sample_rate=sample_rate,
                duration=duration,
                f_lower=f_lower,
                f_upper=f_upper,
                phi0=phi0,
                t_coal_jitter=t_jitter,
            )

        # 75% whitened [35, 250] Hz real-GWOSC-matched regime (calibrated to 3.2σ-10.5σ peak prominence),
        # 25% broadband colored LIGO regime
        if rng.random() < 0.75:
            clean_bp = signal.sosfiltfilt(sos_white, clean)
            bg = signal.sosfiltfilt(sos_white, rng.normal(0.0, 1.0, size=seq_len))
            bg /= float(np.std(bg)) + 1e-30
            sig_peak = float(np.max(np.abs(clean_bp))) + 1e-30
            snr_val = float(rng.uniform(10.0, 32.0))
            target_peak_sigma = float(np.clip(0.32 * snr_val, 3.2, 10.5))
            noisy = (clean_bp + bg * (sig_peak / target_peak_sigma)).astype(np.float32)
            clean = clean_bp
        else:
            noisy, snr_val = add_realistic_ligo_noise(
                clean_waveform=clean,
                sample_rate=sample_rate,
                f_lower=f_lower,
                rng=rng,
                sample_seed=seed + i,
            )

        waveforms_clean[i] = clean.astype(np.float32)
        waveforms_noisy[i] = noisy
        params_arr[i] = np.array([mass1, mass2, spin1, spin2, snr_val], dtype=np.float32)

        if (i + 1) % log_step == 0 or (i + 1) == num_samples:
            logger.info(
                "  Progress: %d/%d waveforms generated (last SNR=%.1f, m1=%.1f, m2=%.1f)",
                i + 1,
                num_samples,
                snr_val,
                mass1,
                mass2,
            )

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_file, "w") as hf:
        hf.create_dataset("waveform_clean", data=waveforms_clean, compression="gzip")
        hf.create_dataset("waveform_noisy", data=waveforms_noisy, compression="gzip")
        hf.create_dataset("params", data=params_arr, compression="gzip")
        hf.attrs["param_columns"] = ["mass1", "mass2", "spin1", "spin2", "snr"]
        hf.attrs["sample_rate"] = sample_rate
        hf.attrs["duration"] = duration
        hf.attrs["backend"] = backend_name
        hf.attrs["seed"] = seed

    logger.info(
        "Saved synthetic BBH dataset to %s (clean=%s, noisy=%s, params=%s)",
        out_file,
        waveforms_clean.shape,
        waveforms_noisy.shape,
        params_arr.shape,
    )
    return str(out_file)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate synthetic BBH gravitational-wave HDF5 dataset and fetch GW150914."
    )
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    parser.add_argument(
        "--num_samples",
        type=int,
        default=None,
        help="Number of BBH waveforms to generate (e.g., 1000 for v1, 10000 for full scale).",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Fast laptop mode (defaults to 100 samples if --num_samples not set).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output HDF5 file path (default: data/bbh_v1.h5).",
    )
    parser.add_argument(
        "--skip_real",
        action="store_true",
        help="Skip attempting GW150914 download from GWOSC.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg.get("seed", 42))
    data_cfg = cfg.get("data", {})

    if args.num_samples is not None:
        num_samples = args.num_samples
    elif args.fast:
        num_samples = int(data_cfg.get("fast_num_samples", 100))
    else:
        num_samples = int(data_cfg.get("num_samples", 1000))

    output_path = args.output or data_cfg.get("output_path", "data/bbh_v1.h5")
    gwosc_path = data_cfg.get("gwosc_output_path", "data/gw150914_real.h5")

    generate_dataset(
        output_path=output_path,
        num_samples=num_samples,
        sample_rate=int(data_cfg.get("sample_rate", 2048)),
        duration=float(data_cfg.get("duration", 2.0)),
        mass_range=tuple(data_cfg.get("mass_range", [10.0, 50.0])),
        spin_range=tuple(data_cfg.get("spin_range", [-0.5, 0.5])),
        distance_range=tuple(data_cfg.get("distance_range", [400.0, 1000.0])),
        f_lower=float(data_cfg.get("f_lower", 30.0)),
        f_upper=float(data_cfg.get("f_upper", 200.0)),
        approximant=str(data_cfg.get("approximant", "SEOBNRv4_opt")),
        null_fraction=float(data_cfg.get("null_fraction", 0.20)),
        seed=seed,
    )

    if not args.skip_real:
        timeout = 6 if args.fast else 15
        download_gw150914(
            output_path=gwosc_path,
            detector="H1",
            target_sample_rate=int(data_cfg.get("sample_rate", 2048)),
            duration=float(data_cfg.get("duration", 2.0)),
            timeout=timeout,
        )


if __name__ == "__main__":
    main()
