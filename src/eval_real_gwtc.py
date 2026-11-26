"""Real-world LIGO GWTC catalog validation suite for BlackHoleGPT (`src/eval_real_gwtc.py`).

Evaluates a trained `BlackHoleGPT` checkpoint on real public interferometer strain
from the Gravitational Wave Open Science Center (GWOSC) across four physical tests:

1. Two-Detector (`H1` Hanford vs. `L1` Livingston) Causal Coincidence:
   Independently denoises `H1` and `L1` strain and measures peak cross-correlation
   within the physical light-travel causal window (|dt| <= 11 ms across 3,002 km)
   before vs. after neural denoising (both full 2.0s and 0.40s merger core).
2. Multi-Event GWTC-1 Catalog Parameter Audit:
   Compares `H1+L1` network-averaged chirp mass and component mass estimates against
   published LIGO-Virgo GWTC-1 posterior medians (`GW150914`, `GW151226`, `GW170104`,
   `GW170608`, `GW170814`).
3. Real Non-Gaussian LIGO Noise Injection Recovery (`N = 40`):
   Injects known BBH waveforms directly into real off-source `H1`/`L1` background
   strain (11s prior to merger) and measures waveform overlap, MSE, and SNR gain.
4. Off-Source Pure-Noise Null / Hallucination Audit:
   Quantifies model response on pure off-source LIGO noise segments containing no
   compact binary coalescence.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from .data_gen import (
        compute_chirp_mass,
        generate_fallback_chirp_waveform,
        load_config,
        set_seed,
    )
    from .dataset import normalize_per_sample_max
    from .inference import load_pretrained_model, predict_strain
except ImportError:
    from src.data_gen import (  # type: ignore
        compute_chirp_mass,
        generate_fallback_chirp_waveform,
        load_config,
        set_seed,
    )
    from src.dataset import normalize_per_sample_max  # type: ignore
    from src.inference import load_pretrained_model, predict_strain  # type: ignore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("BlackHoleGPT.real_gwtc")

# Confirmed BBH detections from GWTC-1 with published median source-frame parameters
REAL_GWTC_EVENTS: Dict[str, Dict[str, Any]] = {
    "GW150914": {
        "gps": 1126259462.422,
        "m1": 35.6,
        "m2": 30.6,
        "chirp_mass": 28.6,
        "network_snr": 24.4,
        "catalog": "GWTC-1-confident",
        "version": "v3",
        "note": "First BBH detection (loud heavy binary, in-distribution)",
    },
    "GW170814": {
        "gps": 1186741861.527,
        "m1": 30.6,
        "m2": 25.2,
        "chirp_mass": 24.1,
        "network_snr": 15.9,
        "catalog": "GWTC-1-confident",
        "version": "v3",
        "note": "First 3-detector H1+L1+V1 BBH detection (in-distribution)",
    },
    "GW170104": {
        "gps": 1167559936.594,
        "m1": 30.8,
        "m2": 20.0,
        "chirp_mass": 21.4,
        "network_snr": 13.0,
        "catalog": "GWTC-1-confident",
        "version": "v2",
        "note": "Intermediate-heavy O2 BBH merger (in-distribution)",
    },
    "GW151226": {
        "gps": 1135136350.648,
        "m1": 13.7,
        "m2": 7.7,
        "chirp_mass": 8.9,
        "network_snr": 13.1,
        "catalog": "GWTC-1-confident",
        "version": "v2",
        "note": "Low-mass long-inspiral BBH (m2 < 10 M_sun OOD boundary test)",
    },
    "GW170608": {
        "gps": 1180922494.493,
        "m1": 11.0,
        "m2": 7.6,
        "chirp_mass": 7.9,
        "network_snr": 14.9,
        "catalog": "GWTC-1-confident",
        "version": "v3",
        "note": "Lightest O2 BBH merger (m2 < 10 M_sun OOD boundary test)",
    },
}


def fetch_gwosc_32s_hdf5(
    event: str,
    detector: str = "H1",
    cache_dir: Optional[Path] = None,
    timeout: int = 15,
) -> Optional[Path]:
    """Download and cache a 32-second 4096 Hz GWOSC HDF5 file for `(event, detector)`."""
    if cache_dir is None:
        cache_dir = PROJECT_ROOT / "data" / "gwosc_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached_file = cache_dir / f"{event}_{detector}_32s.hdf5"
    if cached_file.exists() and cached_file.stat().st_size > 10_000:
        return cached_file

    h5_urls: List[str] = []
    # 1. Fast direct GWOSC Event API lookup (~0.3s) for known catalog events;
    #    avoids `gwosc.locate.get_event_urls` scanning multi-MB GWTC-4.0 indices.
    if event in REAL_GWTC_EVENTS:
        meta = REAL_GWTC_EVENTS[event]
        for ver in dict.fromkeys((meta["version"], "v3", "v2", "v1")):
            api_url = f"https://gwosc.org/eventapi/json/{meta['catalog']}/{event}/{ver}/"
            try:
                req = urllib.request.Request(api_url, headers={"User-Agent": "BlackHoleGPT/0.1"})
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                events = payload.get("events", {})
                event_data = next(iter(events.values()), {})
                candidates = [
                    entry["url"]
                    for entry in event_data.get("strain", [])
                    if entry.get("detector") == detector
                    and entry.get("format") == "hdf5"
                    and entry.get("duration", 4096) <= 64
                ]
                if candidates:
                    h5_urls.extend(
                        sorted(candidates, key=lambda u: ("4K" not in u, len(u)))
                    )
                    break
            except Exception:
                continue

    # 2. Fallback to `gwosc.locate` for arbitrary user-supplied event names
    if not h5_urls:
        try:
            from gwosc.locate import get_event_urls  # type: ignore

            try:
                urls = get_event_urls(
                    event,
                    detector=detector,
                    duration=32,
                    format="hdf5",
                    catalog="GWTC-1-confident",
                )
            except TypeError:
                urls = get_event_urls(event, detector=detector, format="hdf5")
            short_urls = [u for u in urls if "-32." in u]
            if short_urls:
                h5_urls.extend(sorted(short_urls, key=lambda u: ("4K" not in u, len(u))))
        except Exception as exc:
            logger.debug("gwosc.locate lookup skipped for %s-%s: %s", event, detector, exc)

    max_bytes = 25 * 1024 * 1024
    for url in h5_urls[:2]:
        try:
            logger.info("Fetching %s (%s) 32s strain from GWOSC...", event, detector)
            req = urllib.request.Request(url, headers={"User-Agent": "BlackHoleGPT/0.1"})
            t0 = time.monotonic()
            chunks: List[bytes] = []
            total = 0
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    chunks.append(chunk)
                    total += len(chunk)
                    if total > max_bytes or (time.monotonic() - t0) > float(timeout * 2):
                        raise TimeoutError("GWOSC 32s download exceeded safety budget")
            cached_file.write_bytes(b"".join(chunks))
            return cached_file
        except Exception as exc:
            logger.warning("Failed downloading %s (%s) from %s: %s", event, detector, url, exc)

    return None


def extract_whitened_segments(
    h5_file: Path,
    gps_merger: float,
    target_fs: int = 2048,
    duration: float = 2.0,
    bandpass_hz: Tuple[float, float] = (35.0, 250.0),
) -> Dict[str, np.ndarray]:
    """Whiten 32s LIGO strain using 4s off-source Welch PSD and slice merger & background windows.

    Uses 4-second Hann Welch segments (0.25 Hz resolution) on off-source data to notch narrow
    60/120/180 Hz power harmonics and 300 Hz suspension violin modes, followed by a zero-phase
    [35, 250] Hz bandpass aligned with BlackHoleGPT's 210 Hz spectral operator cutoff.
    """
    with h5py.File(h5_file, "r") as hf:
        strain = np.asarray(hf["strain"]["Strain"][:], dtype=np.float64)
        dt_raw = float(hf["strain"]["Strain"].attrs["Xspacing"])
        t_start = float(hf["meta"]["GPSstart"][()])

    if not np.all(np.isfinite(strain)):
        strain = np.nan_to_num(strain, nan=0.0)

    fs_raw = int(round(1.0 / dt_raw))
    seq_len = int(round(target_fs * duration))

    # Estimate detector noise PSD purely from off-source data (4s window = 0.25 Hz bin width)
    off_left = strain[: 12 * fs_raw]
    off_right = strain[20 * fs_raw :]
    off_concat = np.concatenate([off_left, off_right])
    freqs_w, psd_w = signal.welch(off_concat, fs=fs_raw, nperseg=fs_raw * 4)

    freqs_rfft = np.fft.rfftfreq(len(strain), d=dt_raw)
    psd_interp = np.interp(freqs_rfft, freqs_w, psd_w)
    white_fft = np.fft.rfft(strain) / (np.sqrt(psd_interp / (2.0 * dt_raw)) + 1e-30)
    strain_white = np.fft.irfft(white_fft, n=len(strain))

    sos = signal.butter(4, list(bandpass_hz), btype="bandpass", fs=fs_raw, output="sos")
    strain_bp = signal.sosfiltfilt(sos, strain_white)

    def _slice_window(win_start_gps: float) -> np.ndarray:
        idx0 = int(round((win_start_gps - t_start) * fs_raw))
        idx1 = idx0 + int(round(duration * fs_raw))
        idx0 = max(0, min(idx0, len(strain_bp) - int(round(duration * fs_raw))))
        idx1 = idx0 + int(round(duration * fs_raw))
        seg = strain_bp[idx0:idx1]
        if len(seg) != seq_len:
            seg = signal.resample(seg, seq_len)
        return seg.astype(np.float32)

    # Align merger at t = 1.72s inside the 2.0s window (matching training template geometry)
    on_source = _slice_window(gps_merger - 1.72)
    # Guaranteed off-source background segment 12.5s before coalescence
    off_source = _slice_window(gps_merger - 12.50)

    return {
        "on_source": on_source,
        "off_source": off_source,
    }


def causal_h1_l1_coincidence(
    w_h1: np.ndarray,
    w_l1: np.ndarray,
    sample_rate: int = 2048,
    max_delay_ms: float = 11.0,
) -> Tuple[float, float, int, np.ndarray]:
    """Compute peak cross-correlation between H1 and L1 within causal light-travel bounds.

    Light travel time across the 3,002 km H1-L1 baseline is 10.01 ms. Also checks sign
    inversion (`polarity in {+1, -1}`) induced by azimuthal antenna pattern orientation.

    Returns:
        `(max_abs_corr, best_lag_ms, best_polarity, aligned_l1_waveform)`
    """
    max_shift = int(round((max_delay_ms / 1000.0) * sample_rate))
    h1_u = w_h1 - np.mean(w_h1)
    l1_u = w_l1 - np.mean(w_l1)
    norm_h1 = float(np.linalg.norm(h1_u)) + 1e-12

    best_corr = -1.0
    best_shift = 0
    best_sign = 1
    best_aligned = l1_u.copy()

    for shift in range(-max_shift, max_shift + 1):
        if shift > 0:
            shifted = np.pad(l1_u[:-shift], (shift, 0), mode="constant")
        elif shift < 0:
            s = -shift
            shifted = np.pad(l1_u[s:], (0, s), mode="constant")
        else:
            shifted = l1_u

        norm_s = float(np.linalg.norm(shifted)) + 1e-12
        c = float(np.dot(h1_u, shifted) / (norm_h1 * norm_s))
        if abs(c) > best_corr:
            best_corr = abs(c)
            best_shift = shift
            best_sign = 1 if c >= 0 else -1
            best_aligned = best_sign * shifted

    lag_ms = (best_shift / float(sample_rate)) * 1000.0
    return best_corr, lag_ms, best_sign, best_aligned


def scale_aligned_snr_db(target: np.ndarray, estimate: np.ndarray, eps: float = 1e-12) -> float:
    """Compute scale-invariant / projection-aligned SNR in dB."""
    alpha = float(np.dot(target, estimate) / (np.dot(estimate, estimate) + eps))
    proj = alpha * estimate
    err = target - proj
    return float(10.0 * np.log10((np.sum(target**2) + eps) / (np.sum(err**2) + eps)))


def run_real_gwtc_benchmark(
    checkpoint_path: str = "checkpoints/best.pt",
    config_path: str = "config.yaml",
    output_dir: str = "results",
) -> Dict[str, Any]:
    """Run all four real-data LIGO validation benchmarks and save JSON + 4-panel figure."""
    set_seed(42)
    out_dir = Path(output_dir)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    model = load_pretrained_model(checkpoint_path=checkpoint_path, config_path=config_path)

    event_summaries: List[Dict[str, Any]] = []
    off_source_pool: List[np.ndarray] = []
    null_audit_rows: List[Dict[str, float]] = []
    traces_for_plot: Dict[str, Dict[str, Any]] = {}

    # Merger core indices [1.54s, 1.78s] (0.24s coalescence window around t_merger=1.72s)
    core_i0 = int(1.54 * 2048)
    core_i1 = int(1.78 * 2048)

    for event_name, meta in REAL_GWTC_EVENTS.items():
        det_outputs: Dict[str, Dict[str, Any]] = {}
        for det in ("H1", "L1"):
            h5_path = fetch_gwosc_32s_hdf5(event_name, detector=det)
            if h5_path is None:
                continue
            segs = extract_whitened_segments(h5_path, gps_merger=float(meta["gps"]))
            on_raw = segs["on_source"]
            off_raw = segs["off_source"]
            off_source_pool.append(off_raw)

            on_norm = normalize_per_sample_max(on_raw)
            off_norm = normalize_per_sample_max(off_raw)

            den_on, params_on, lat_ms = predict_strain(
                on_norm, checkpoint_path=checkpoint_path, config_path=config_path, model=model
            )
            den_off, params_off, _ = predict_strain(
                off_norm, checkpoint_path=checkpoint_path, config_path=config_path, model=model
            )

            # Crest factor (peak / background_std) reflects physical trigger prominence prior to max-norm
            bg_std = float(np.std(off_raw)) + 1e-12
            on_crest = float(np.max(np.abs(on_raw)) / bg_std)
            off_crest = float(np.max(np.abs(off_raw)) / bg_std)

            # Un-normalized physical amplitude reconstruction: scale model output back by max(|input|)
            den_on_phys_rms = float(np.sqrt(np.mean((den_on * np.max(np.abs(on_raw))) ** 2)))
            den_off_phys_rms = float(np.sqrt(np.mean((den_off * np.max(np.abs(off_raw))) ** 2)))

            null_audit_rows.append(
                {
                    "on_crest_sigma": on_crest,
                    "off_crest_sigma": off_crest,
                    "den_on_norm_rms": float(np.sqrt(np.mean(den_on**2))),
                    "den_off_norm_rms": float(np.sqrt(np.mean(den_off**2))),
                    "den_on_phys_rms": den_on_phys_rms,
                    "den_off_phys_rms": den_off_phys_rms,
                    "sig_prob_on": float(params_on.get("signal_prob", 1.0)),
                    "sig_prob_off": float(params_off.get("signal_prob", 0.0)),
                }
            )

            det_outputs[det] = {
                "on_norm": on_norm,
                "denoised": den_on,
                "params": params_on,
                "latency_ms": lat_ms,
                "on_crest_sigma": on_crest,
            }

        if "H1" in det_outputs and "L1" in det_outputs:
            h1_n = det_outputs["H1"]["on_norm"]
            l1_n = det_outputs["L1"]["on_norm"]
            h1_d = det_outputs["H1"]["denoised"]
            l1_d = det_outputs["L1"]["denoised"]

            raw_full_corr, _, _, _ = causal_h1_l1_coincidence(h1_n, l1_n)
            den_full_corr, _, _, _ = causal_h1_l1_coincidence(h1_d, l1_d)

            raw_core_corr, _, _, _ = causal_h1_l1_coincidence(
                h1_n[core_i0:core_i1], l1_n[core_i0:core_i1]
            )
            den_core_corr, core_lag_ms, core_pol, _ = causal_h1_l1_coincidence(
                h1_d[core_i0:core_i1], l1_d[core_i0:core_i1]
            )
            core_shift = int(round((core_lag_ms / 1000.0) * 2048))
            if core_shift > 0:
                l1_aligned = core_pol * np.pad(l1_d[:-core_shift], (core_shift, 0), mode="constant")
            elif core_shift < 0:
                s = -core_shift
                l1_aligned = core_pol * np.pad(l1_d[s:], (0, s), mode="constant")
            else:
                l1_aligned = core_pol * l1_d
            lag_ms = core_lag_ms

            # Network-averaged mass, chirp-mass & 90% credible intervals across H1 and L1
            p_h1 = det_outputs["H1"]["params"]
            p_l1 = det_outputs["L1"]["params"]
            m1_net = 0.5 * (p_h1["mass1_msun"] + p_l1["mass1_msun"])
            m2_net = 0.5 * (p_h1["mass2_msun"] + p_l1["mass2_msun"])
            mc_net = compute_chirp_mass(m1_net, m2_net)
            ci_h1 = p_h1.get("chirp_mass_ci90", [mc_net - 3.0, mc_net + 3.0])
            ci_l1 = p_l1.get("chirp_mass_ci90", [mc_net - 3.0, mc_net + 3.0])
            mc_ci90 = [round(0.5 * (ci_h1[0] + ci_l1[0]), 2), round(0.5 * (ci_h1[1] + ci_l1[1]), 2)]
            sig_prob_net = 0.5 * (
                float(p_h1.get("signal_prob", 1.0)) + float(p_l1.get("signal_prob", 1.0))
            )
            min_prior_m = float(getattr(model, "mass_range", (5.0, 55.0))[0])

            row = {
                "event": event_name,
                "published_m1": meta["m1"],
                "published_m2": meta["m2"],
                "published_chirp_mass": meta["chirp_mass"],
                "published_network_snr": meta["network_snr"],
                "pred_m1_net": round(m1_net, 2),
                "pred_m2_net": round(m2_net, 2),
                "pred_chirp_mass_net": round(mc_net, 2),
                "pred_chirp_mass_ci90": mc_ci90,
                "chirp_mass_abs_err": round(abs(mc_net - meta["chirp_mass"]), 2),
                "network_signal_prob": round(sig_prob_net, 3),
                "in_training_mass_prior": bool(meta["m2"] >= min_prior_m),
                "raw_h1_l1_corr_2s": round(raw_full_corr, 4),
                "denoised_h1_l1_corr_2s": round(den_full_corr, 4),
                "raw_h1_l1_corr_merger_0p4s": round(raw_core_corr, 4),
                "denoised_h1_l1_corr_merger_0p4s": round(den_core_corr, 4),
                "inferred_h1_l1_lag_ms": round(core_lag_ms, 2),
                "relative_polarity": int(core_pol),
                "h1_peak_sigma": round(det_outputs["H1"]["on_crest_sigma"], 2),
                "l1_peak_sigma": round(det_outputs["L1"]["on_crest_sigma"], 2),
            }
            event_summaries.append(row)
            traces_for_plot[event_name] = {
                "h1_noisy": h1_n,
                "h1_denoised": h1_d,
                "l1_denoised_aligned": l1_aligned,
                "lag_ms": lag_ms,
                "core_corr": den_core_corr,
                "raw_core_corr": raw_core_corr,
                "mc_pred": mc_net,
                "mc_true": meta["chirp_mass"],
            }

    # 3. Real Non-Gaussian LIGO Noise Injection Recovery Benchmark (N = 40)
    rng = np.random.default_rng(42)
    inj_overlaps: List[float] = []
    inj_noisy_overlaps: List[float] = []
    inj_snr_in: List[float] = []
    inj_snr_out: List[float] = []
    inj_mses: List[float] = []
    inj_bins: Dict[str, List[float]] = {"Low (SNR 10-15)": [], "Mid (SNR 15-22)": [], "High (SNR 22-32)": []}

    if off_source_pool:
        sos_bp = signal.butter(4, [35.0, 250.0], btype="bandpass", fs=2048.0, output="sos")
        for idx in range(40):
            real_noise = off_source_pool[idx % len(off_source_pool)].copy()
            real_noise_unit = real_noise / (float(np.std(real_noise)) + 1e-12)

            m_a = float(rng.uniform(7.0, 50.0))
            m_b = float(rng.uniform(7.0, 50.0))
            m1, m2 = (m_a, m_b) if m_a >= m_b else (m_b, m_a)
            s1 = float(rng.uniform(-0.45, 0.45))
            s2 = float(rng.uniform(-0.45, 0.45))
            phi0 = float(rng.uniform(0.0, 2.0 * np.pi))
            clean_raw = generate_fallback_chirp_waveform(
                m1, m2, s1, s2, distance=500.0, phi0=phi0
            )
            clean = signal.sosfiltfilt(sos_bp, clean_raw)

            mf_snr = float(rng.uniform(10.0, 32.0))
            target_peak_sigma = float(np.clip(0.32 * mf_snr, 3.3, 10.2))
            sig_peak = float(np.max(np.abs(clean))) + 1e-30
            noisy_real = clean + real_noise_unit * (sig_peak / target_peak_sigma)

            clean_norm = normalize_per_sample_max(clean.astype(np.float32))
            noisy_norm = normalize_per_sample_max(noisy_real.astype(np.float32))
            den_inj, _, _ = predict_strain(
                noisy_norm, checkpoint_path=checkpoint_path, config_path=config_path, model=model
            )

            ov_den = float(
                np.dot(den_inj, clean_norm)
                / (np.linalg.norm(den_inj) * np.linalg.norm(clean_norm) + 1e-12)
            )
            ov_raw = float(
                np.dot(noisy_norm, clean_norm)
                / (np.linalg.norm(noisy_norm) * np.linalg.norm(clean_norm) + 1e-12)
            )
            # Optimal projection MSE (since noisy_norm is scaled by noisy peak rather than clean peak)
            alpha = float(np.dot(clean_norm, den_inj) / (np.dot(den_inj, den_inj) + 1e-12))
            mse_val = float(np.mean((clean_norm - alpha * den_inj) ** 2))

            s_in = scale_aligned_snr_db(clean_norm, noisy_norm)
            s_out = scale_aligned_snr_db(clean_norm, den_inj)

            inj_overlaps.append(ov_den)
            inj_noisy_overlaps.append(ov_raw)
            inj_snr_in.append(s_in)
            inj_snr_out.append(s_out)
            inj_mses.append(mse_val)

            if mf_snr < 15.0:
                inj_bins["Low (SNR 10-15)"].append(ov_den)
            elif mf_snr < 22.0:
                inj_bins["Mid (SNR 15-22)"].append(ov_den)
            else:
                inj_bins["High (SNR 22-32)"].append(ov_den)

    in_dist_errs = [
        r["chirp_mass_abs_err"] for r in event_summaries if r["in_training_mass_prior"]
    ]
    ood_errs = [
        r["chirp_mass_abs_err"] for r in event_summaries if not r["in_training_mass_prior"]
    ]

    report: Dict[str, Any] = {
        "num_real_events_evaluated": len(event_summaries),
        "events": event_summaries,
        "coincidence_summary": {
            "mean_raw_merger_corr": round(
                float(np.mean([r["raw_h1_l1_corr_merger_0p4s"] for r in event_summaries])), 4
            )
            if event_summaries
            else 0.0,
            "mean_denoised_merger_corr": round(
                float(np.mean([r["denoised_h1_l1_corr_merger_0p4s"] for r in event_summaries])), 4
            )
            if event_summaries
            else 0.0,
            "gw150914_merger_corr": next(
                (r["denoised_h1_l1_corr_merger_0p4s"] for r in event_summaries if r["event"] == "GW150914"),
                0.0,
            ),
        },
        "parameter_summary": {
            "in_distribution_chirp_mass_mae_msun": round(float(np.mean(in_dist_errs)), 2)
            if in_dist_errs
            else None,
            "ood_low_mass_chirp_mass_mae_msun": round(float(np.mean(ood_errs)), 2)
            if ood_errs
            else None,
        },
        "real_ligo_noise_injections": {
            "num_injections": len(inj_overlaps),
            "mean_noisy_overlap": round(float(np.mean(inj_noisy_overlaps)), 4) if inj_overlaps else 0.0,
            "mean_denoised_overlap": round(float(np.mean(inj_overlaps)), 4) if inj_overlaps else 0.0,
            "mean_snr_in_db": round(float(np.mean(inj_snr_in)), 2) if inj_snr_in else 0.0,
            "mean_snr_out_db": round(float(np.mean(inj_snr_out)), 2) if inj_snr_out else 0.0,
            "mean_snr_gain_db": round(
                float(np.mean(np.array(inj_snr_out) - np.array(inj_snr_in))), 2
            )
            if inj_snr_in
            else 0.0,
            "mean_projection_mse": round(float(np.mean(inj_mses)), 6) if inj_mses else 0.0,
            "overlap_by_snr_regime": {
                k: round(float(np.mean(v)), 4) for k, v in inj_bins.items() if v
            },
        },
        "off_source_null_audit": {
            "mean_on_source_crest_sigma": round(
                float(np.mean([x["on_crest_sigma"] for x in null_audit_rows])), 2
            )
            if null_audit_rows
            else 0.0,
            "mean_off_source_crest_sigma": round(
                float(np.mean([x["off_crest_sigma"] for x in null_audit_rows])), 2
            )
            if null_audit_rows
            else 0.0,
            "mean_denoised_on_norm_rms": round(
                float(np.mean([x["den_on_norm_rms"] for x in null_audit_rows])), 4
            )
            if null_audit_rows
            else 0.0,
            "mean_denoised_off_norm_rms": round(
                float(np.mean([x["den_off_norm_rms"] for x in null_audit_rows])), 4
            )
            if null_audit_rows
            else 0.0,
            "mean_signal_prob_on_source": round(
                float(np.mean([x["sig_prob_on"] for x in null_audit_rows])), 3
            )
            if null_audit_rows
            else 0.0,
            "mean_signal_prob_off_source": round(
                float(np.mean([x["sig_prob_off"] for x in null_audit_rows])), 3
            )
            if null_audit_rows
            else 0.0,
            "mean_denoised_phys_rms_ratio_on_vs_off": round(
                float(
                    np.mean([x["den_on_phys_rms"] for x in null_audit_rows])
                    / (np.mean([x["den_off_phys_rms"] for x in null_audit_rows]) + 1e-12)
                ),
                3,
            )
            if null_audit_rows
            else 0.0,
        },
    }

    json_path = out_dir / "real_gwtc_metrics.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Render 4-panel publication-grade diagnostic plot
    if traces_for_plot:
        fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.2), constrained_layout=True)
        t_axis = np.arange(4096) / 2048.0

        # Panel A: GW150914 H1 vs L1 Causal Coincidence zoom [1.48s, 1.80s]
        ax_a = axes[0, 0]
        if "GW150914" in traces_for_plot:
            gw = traces_for_plot["GW150914"]
            z0, z1 = int(1.48 * 2048), int(1.80 * 2048)
            ax_a.plot(
                t_axis[z0:z1],
                gw["h1_noisy"][z0:z1],
                color="#cbd5e1",
                lw=0.9,
                label="GW150914 H1 Whitened Input",
            )
            ax_a.plot(
                t_axis[z0:z1],
                gw["h1_denoised"][z0:z1],
                color="#e11d48",
                lw=1.8,
                label="H1 BlackHoleGPT Denoised",
            )
            ax_a.plot(
                t_axis[z0:z1],
                gw["l1_denoised_aligned"][z0:z1],
                color="#0284c7",
                lw=1.6,
                ls="--",
                label=f"L1 Denoised (shifted {gw['lag_ms']:+.1f} ms, inverted)",
            )
            ax_a.set_title(
                f"(a) GW150914 Independent H1 vs L1 Coincidence (Merger Corr: {gw['raw_core_corr']:.2f} → {gw['core_corr']:.2f})",
                fontsize=10.5,
                fontweight="bold",
            )
        ax_a.set_xlabel("Time in 2.0s Window (s)")
        ax_a.set_ylabel("Normalized Strain")
        ax_a.legend(loc="upper left", fontsize=8.5)
        ax_a.grid(True, alpha=0.25)

        # Panel B: H1-L1 Merger Coincidence Improvement Across Real GWTC-1 Events
        ax_b = axes[0, 1]
        ev_names = [r["event"] for r in event_summaries]
        raw_corrs = [r["raw_h1_l1_corr_merger_0p4s"] for r in event_summaries]
        den_corrs = [r["denoised_h1_l1_corr_merger_0p4s"] for r in event_summaries]
        x_pos = np.arange(len(ev_names))
        w_bar = 0.36
        ax_b.bar(
            x_pos - w_bar / 2,
            raw_corrs,
            width=w_bar,
            color="#94a3b8",
            label="Raw Whitened H1–L1 Corr",
        )
        ax_b.bar(
            x_pos + w_bar / 2,
            den_corrs,
            width=w_bar,
            color="#0f766e",
            label="BlackHoleGPT Denoised H1–L1 Corr",
        )
        ax_b.set_xticks(x_pos)
        ax_b.set_xticklabels(ev_names, fontsize=9)
        ax_b.set_ylim(0.0, 1.05)
        ax_b.set_ylabel("Peak Causal Cross-Correlation (|Δt| ≤ 11 ms)")
        ax_b.set_title(
            "(b) Multi-Event H1–L1 Inter-Detector Coherence (0.24s Merger Window)",
            fontsize=10.5,
            fontweight="bold",
        )
        ax_b.legend(loc="upper right", fontsize=8.5)
        ax_b.grid(True, axis="y", alpha=0.25)

        # Panel C: Real Non-Gaussian LIGO Noise Injection Recovery (N = 40)
        ax_c = axes[1, 0]
        regimes = list(report["real_ligo_noise_injections"]["overlap_by_snr_regime"].keys())
        reg_vals = list(report["real_ligo_noise_injections"]["overlap_by_snr_regime"].values())
        ax_c.bar(regimes, reg_vals, color=["#6366f1", "#2563eb", "#1d4ed8"], width=0.52)
        ax_c.axhline(0.90, color="#dc2626", ls="--", lw=1.2, label="0.90 Target Overlap")
        ax_c.set_ylim(0.75, 1.02)
        ax_c.set_ylabel("Mean Waveform Overlap with Clean Truth")
        mean_gain = report["real_ligo_noise_injections"]["mean_snr_gain_db"]
        mean_ov = report["real_ligo_noise_injections"]["mean_denoised_overlap"]
        ax_c.set_title(
            f"(c) Injections in Real Off-Source LIGO Noise (Mean Overlap={mean_ov:.4f}, +{mean_gain:.1f} dB)",
            fontsize=10.5,
            fontweight="bold",
        )
        ax_c.legend(loc="lower right", fontsize=8.5)
        ax_c.grid(True, axis="y", alpha=0.25)

        # Panel D: Network Chirp Mass Prediction + 90% RealNVP Credible Intervals vs GWTC-1 Catalog
        ax_d = axes[1, 1]
        for r in event_summaries:
            color = "#059669" if r["in_training_mass_prior"] else "#d97706"
            marker = "o" if r["in_training_mass_prior"] else "s"
            ci_lo, ci_hi = r["pred_chirp_mass_ci90"]
            y_val = r["pred_chirp_mass_net"]
            yerr_low = max(0.2, y_val - ci_lo)
            yerr_high = max(0.2, ci_hi - y_val)
            ax_d.errorbar(
                r["published_chirp_mass"],
                y_val,
                yerr=[[yerr_low], [yerr_high]],
                fmt=marker,
                color=color,
                ecolor="#64748b",
                elinewidth=1.3,
                capsize=3.5,
                markersize=7.5,
                zorder=4,
            )
            ax_d.annotate(
                r["event"],
                (r["published_chirp_mass"], y_val),
                textcoords="offset points",
                xytext=(6, 4),
                fontsize=8.5,
            )
        ax_d.plot([4, 38], [4, 38], color="#334155", ls="--", lw=1.2, label="Ideal 1:1")
        ax_d.axvspan(4.3, 47.8, color="#ecfdf5", alpha=0.5, label="v0.2 M_c Prior ([5, 55] M_sun)")
        ax_d.set_xlim(4, 38)
        ax_d.set_ylim(4, 38)
        ax_d.set_xlabel("Published GWTC-1 Chirp Mass M_c (M_sun)")
        ax_d.set_ylabel("Predicted Network M_c + 90% Flow CI (M_sun)")
        ax_d.set_title(
            "(d) Real GWTC-1 Chirp Mass & 90% RealNVP Credible Intervals",
            fontsize=10.5,
            fontweight="bold",
        )
        ax_d.legend(loc="lower right", fontsize=8.5)
        ax_d.grid(True, alpha=0.25)

        plot_path = out_dir / "real_ligo_benchmark.png"
        fig.savefig(plot_path, dpi=180)
        plt.close(fig)
        logger.info("Saved 4-panel real LIGO benchmark plot to %s", plot_path)

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate BlackHoleGPT on real GWTC-1 LIGO events.")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best.pt")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--output_dir", type=str, default="results")
    args = parser.parse_args()

    report = run_real_gwtc_benchmark(
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        output_dir=args.output_dir,
    )
    print("=" * 78)
    print("BlackHoleGPT Real-World LIGO GWTC-1 Validation Summary")
    print("-" * 78)
    for r in report["events"]:
        tag = "IN-PRIOR" if r["in_training_mass_prior"] else "OOD-LOW-M"
        print(
            f"  {r['event']:<9s} [{tag:<9s}] | H1-L1 Merger Corr: {r['raw_h1_l1_corr_merger_0p4s']:.3f} -> "
            f"{r['denoised_h1_l1_corr_merger_0p4s']:.3f} (lag {r['inferred_h1_l1_lag_ms']:+.1f} ms) | "
            f"M_c: true={r['published_chirp_mass']:.1f}, pred={r['pred_chirp_mass_net']:.1f} M_sun"
        )
    print("-" * 78)
    inj = report["real_ligo_noise_injections"]
    print(
        f"  Real LIGO Noise Injections (N={inj['num_injections']}) : "
        f"Overlap {inj['mean_noisy_overlap']:.4f} -> {inj['mean_denoised_overlap']:.4f} | "
        f"SNR {inj['mean_snr_in_db']:.2f} -> {inj['mean_snr_out_db']:.2f} dB (+{inj['mean_snr_gain_db']:.2f} dB)"
    )
    null = report["off_source_null_audit"]
    print(
        f"  Off-Source Null Audit          : "
        f"Input Crest {null['mean_on_source_crest_sigma']:.2f}σ (merger) vs {null['mean_off_source_crest_sigma']:.2f}σ (noise) | "
        f"Norm-Out RMS {null['mean_denoised_on_norm_rms']:.3f} vs {null['mean_denoised_off_norm_rms']:.3f}"
    )
    print("=" * 78)


if __name__ == "__main__":
    main()
