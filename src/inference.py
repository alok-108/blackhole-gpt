"""Single-event & real-strain inference pipeline for BlackHoleGPT (`src/inference.py`).

Supports running inference on:
1. Real LIGO GW150914 strain (`data/gw150914_real.h5`) if downloaded,
2. Any HDF5 strain file (`--input data/bbh_v1.h5 --sample_idx 0`), or
3. An on-the-fly synthetic BBH merger with custom `(mass1, mass2, spin1, spin2, distance)`.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from .data_gen import (
        PYCBC_AVAILABLE,
        add_realistic_ligo_noise,
        generate_fallback_chirp_waveform,
        generate_pycbc_waveform,
        load_config,
        set_seed,
    )
    from .dataset import normalize_per_sample_max
    from .model import BlackHoleGPT, build_model_from_config
except ImportError:
    from src.data_gen import (  # noqa: E402
        PYCBC_AVAILABLE,
        add_realistic_ligo_noise,
        generate_fallback_chirp_waveform,
        generate_pycbc_waveform,
        load_config,
        set_seed,
    )
    from src.dataset import normalize_per_sample_max  # noqa: E402
    from src.model import BlackHoleGPT, build_model_from_config  # noqa: E402


def load_pretrained_model(
    checkpoint_path: Optional[str] = "checkpoints/best.pt",
    config_path: str = "config.yaml",
    device: Optional[torch.device] = None,
) -> BlackHoleGPT:
    """Load `BlackHoleGPT` from a local checkpoint or auto-fetch default remote weights."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if checkpoint_path is not None:
        ckpt_file = Path(checkpoint_path)
        if not ckpt_file.is_absolute() and not ckpt_file.exists():
            candidate = PROJECT_ROOT / checkpoint_path
            if candidate.exists():
                ckpt_file = candidate
        if ckpt_file.exists():
            ckpt = torch.load(ckpt_file, map_location=device, weights_only=False)
            cfg = ckpt.get("config", load_config(config_path))
            model = build_model_from_config(cfg).to(device)
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()
            return model

    # Fall back to remote pretrained download if available on BlackHoleGPT
    if hasattr(BlackHoleGPT, "from_pretrained"):
        return BlackHoleGPT.from_pretrained(device=str(device))

    raise FileNotFoundError(
        f"Checkpoint '{checkpoint_path}' not found. Train a model first or use BlackHoleGPT.from_pretrained()."
    )


@torch.no_grad()
def predict_strain(
    noisy_strain: np.ndarray,
    checkpoint_path: str = "checkpoints/best.pt",
    config_path: str = "config.yaml",
    model: Optional[BlackHoleGPT] = None,
) -> Tuple[np.ndarray, Dict[str, float], float]:
    """Denoise a single 1D 4096-sample strain array and estimate BBH source parameters.

    Returns:
        Tuple of `(denoised_waveform, predicted_params_dict, latency_ms)`.
    """
    device = (
        next(model.parameters()).device
        if model is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    if model is None:
        model = load_pretrained_model(
            checkpoint_path=checkpoint_path, config_path=config_path, device=device
        )
    else:
        model.eval()

    norm_strain = normalize_per_sample_max(np.asarray(noisy_strain, dtype=np.float32))
    tensor_in = torch.from_numpy(norm_strain).view(1, 1, -1).to(device)

    t0 = time.perf_counter()
    clean_pred, params_pred = model(tensor_in)
    if device.type == "cuda":
        torch.cuda.synchronize()
    latency_ms = (time.perf_counter() - t0) * 1000.0

    denoised = clean_pred.squeeze().cpu().numpy()
    p = params_pred.squeeze().cpu().numpy()
    pred_dict = {
        "mass1_msun": float(p[0]),
        "mass2_msun": float(p[1]),
        "chirp_mass_msun": float(((p[0] * p[1]) ** 0.6) / ((p[0] + p[1]) ** 0.2)),
        "spin1": float(p[2]),
        "spin2": float(p[3]),
    }
    return denoised, pred_dict, latency_ms


def main() -> None:
    parser = argparse.ArgumentParser(description="Run BlackHoleGPT inference on GW strain.")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best.pt")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Optional HDF5 input file (defaults to GW150914 if present, else synthetic GW150914-like event).",
    )
    parser.add_argument("--sample_idx", type=int, default=0, help="Sample index in HDF5 file.")
    parser.add_argument("--mass1", type=float, default=36.0, help="Synthetic demo primary mass (M_sun).")
    parser.add_argument("--mass2", type=float, default=29.0, help="Synthetic demo secondary mass (M_sun).")
    parser.add_argument("--spin1", type=float, default=0.05, help="Synthetic demo primary spin.")
    parser.add_argument("--spin2", type=float, default=-0.05, help="Synthetic demo secondary spin.")
    parser.add_argument("--distance", type=float, default=420.0, help="Synthetic demo luminosity distance (Mpc).")
    parser.add_argument(
        "--output_plot",
        type=str,
        default="results/inference_demo.png",
        help="Path to save single-event inference plot.",
    )
    args = parser.parse_args()

    set_seed(42)
    gw150914_default = PROJECT_ROOT / "data" / "gw150914_real.h5"
    clean_ref = None

    if args.input is not None:
        in_path = Path(args.input)
        if not in_path.is_absolute() and not in_path.exists():
            in_path = PROJECT_ROOT / args.input
        with h5py.File(in_path, "r") as hf:
            noisy = np.asarray(hf["waveform_noisy"][args.sample_idx], dtype=np.float32)
            if "waveform_clean" in hf:
                clean_ref = normalize_per_sample_max(
                    np.asarray(hf["waveform_clean"][args.sample_idx], dtype=np.float32)
                )
            source_label = f"{in_path.name}[{args.sample_idx}]"
    elif gw150914_default.exists():
        with h5py.File(gw150914_default, "r") as hf:
            noisy = np.asarray(hf["waveform_noisy"][0], dtype=np.float32)
        source_label = "Real LIGO GW150914 (H1)"
    else:
        rng = np.random.default_rng(42)
        if PYCBC_AVAILABLE:
            clean_raw = generate_pycbc_waveform(
                args.mass1, args.mass2, args.spin1, args.spin2, args.distance
            )
        else:
            clean_raw = generate_fallback_chirp_waveform(
                args.mass1, args.mass2, args.spin1, args.spin2, args.distance
            )
        noisy, _ = add_realistic_ligo_noise(clean_raw, 2048, 30.0, rng, sample_seed=42)
        clean_ref = normalize_per_sample_max(clean_raw.astype(np.float32))
        source_label = f"Synthetic GW150914-like ({args.mass1:.1f} + {args.mass2:.1f} M_sun)"

    noisy_norm = normalize_per_sample_max(noisy)
    denoised, pred_params, latency_ms = predict_strain(
        noisy_norm, checkpoint_path=args.checkpoint, config_path=args.config
    )

    print("=" * 68)
    print(f"BlackHoleGPT Single-Event Inference | Source: {source_label}")
    print("-" * 68)
    print(f"  Inference Latency : {latency_ms:.2f} ms")
    print(f"  Predicted Mass 1  : {pred_params['mass1_msun']:.2f} M_sun")
    print(f"  Predicted Mass 2  : {pred_params['mass2_msun']:.2f} M_sun")
    print(f"  Chirp Mass M_c    : {pred_params['chirp_mass_msun']:.2f} M_sun")
    print(f"  Predicted Spins   : s1={pred_params['spin1']:+.3f}, s2={pred_params['spin2']:+.3f}")
    if clean_ref is not None:
        ov = float(
            np.dot(denoised, clean_ref)
            / (np.linalg.norm(denoised) * np.linalg.norm(clean_ref) + 1e-12)
        )
        print(f"  Clean Overlap     : {ov:.4f}")
    print("=" * 68)

    out_plot = (
        PROJECT_ROOT / args.output_plot
        if not Path(args.output_plot).is_absolute()
        else Path(args.output_plot)
    )
    out_plot.parent.mkdir(parents=True, exist_ok=True)

    t = np.arange(len(denoised)) / 2048.0
    fig, ax = plt.subplots(figsize=(10.5, 4.2), constrained_layout=True)
    ax.plot(t, noisy_norm, color="#94a3b8", alpha=0.55, lw=1.0, label="Noisy Strain Input")
    if clean_ref is not None:
        ax.plot(t, clean_ref, color="#0f172a", lw=1.7, label="Ground-Truth Clean Strain")
    ax.plot(t, denoised, color="#e11d48", lw=1.6, ls="--", label="BlackHoleGPT Denoised")
    ax.set_title(
        f"{source_label} | Pred: m1={pred_params['mass1_msun']:.1f}, m2={pred_params['mass2_msun']:.1f} M_sun ({latency_ms:.1f} ms)",
        fontsize=11,
        fontweight="bold",
    )
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Normalized Strain")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", frameon=True)
    fig.savefig(out_plot, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
