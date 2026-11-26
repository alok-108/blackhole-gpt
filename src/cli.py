"""Command-line interface (`bhgpt`) for the `blackhole-gpt` Python package.

Examples:
    bhgpt info
    bhgpt denoise --event GW150914 --detector H1 --out gw150914_h1.png
    bhgpt denoise --synthetic --mass1 35.6 --mass2 30.6 --out synth.png
    bhgpt benchmark-real --out results
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Optional

import numpy as np
import torch

from . import __version__
from .data_gen import (
    add_realistic_ligo_noise,
    generate_fallback_chirp_waveform,
    set_seed,
)
from .dataset import normalize_per_sample_max
from .model import BlackHoleGPT, count_parameters


def _cmd_info(_args: argparse.Namespace) -> None:
    model = BlackHoleGPT()
    n_params = count_parameters(model)
    print("=" * 68)
    print(f"BlackHoleGPT v{__version__} — Physics-Informed GW Neural Operator")
    print("-" * 68)
    print(f"  Trainable Parameters : {n_params:,d} ({n_params / 1e6:.2f}M)")
    print(f"  Spectral Modes       : 420 (0–210 Hz Nyquist-preserving FNO)")
    print(f"  Transformer Backbone : 4 layers, d_model=128, nhead=8")
    print(f"  PyTorch Version      : {torch.__version__}")
    print(f"  CUDA Available       : {torch.cuda.is_available()}")
    print("=" * 68)


def _cmd_denoise(args: argparse.Namespace) -> None:
    set_seed(42)
    model = BlackHoleGPT.from_pretrained(source=args.weights, device=args.device)
    clean_ref: Optional[np.ndarray] = None

    if args.synthetic or not args.event:
        rng = np.random.default_rng(42)
        clean_raw = generate_fallback_chirp_waveform(
            args.mass1, args.mass2, args.spin1, args.spin2, args.distance
        )
        noisy_raw, _ = add_realistic_ligo_noise(clean_raw, 2048, 30.0, rng, sample_seed=42)
        noisy = normalize_per_sample_max(noisy_raw)
        clean_ref = normalize_per_sample_max(clean_raw.astype(np.float32))
        label = f"Synthetic BBH ({args.mass1:.1f} + {args.mass2:.1f} M_sun)"
    else:
        from .eval_real_gwtc import REAL_GWTC_EVENTS, extract_whitened_segments, fetch_gwosc_32s_hdf5

        ev = args.event.upper()
        if ev not in REAL_GWTC_EVENTS:
            raise SystemExit(
                f"Unknown preset event '{ev}'. Supported presets: {', '.join(REAL_GWTC_EVENTS)}"
            )
        h5_path = fetch_gwosc_32s_hdf5(ev, detector=args.detector)
        if h5_path is None:
            raise SystemExit(f"Could not download {ev} ({args.detector}) from GWOSC.")
        segs = extract_whitened_segments(h5_path, gps_merger=float(REAL_GWTC_EVENTS[ev]["gps"]))
        noisy = normalize_per_sample_max(segs["on_source"])
        label = f"Real LIGO {ev} ({args.detector})"

    t0 = time.perf_counter()
    denoised, params = model.predict(noisy)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    payload = {
        "source": label,
        "latency_ms": round(latency_ms, 2),
        **{
            k: ([round(x, 3) for x in v] if isinstance(v, list) else round(float(v), 4))
            for k, v in params.items()
        },
    }
    if clean_ref is not None:
        ov = float(
            np.dot(denoised, clean_ref)
            / (np.linalg.norm(denoised) * np.linalg.norm(clean_ref) + 1e-12)
        )
        payload["clean_overlap"] = round(ov, 4)

    print(json.dumps(payload, indent=2))

    if args.out:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        t = np.arange(len(denoised)) / 2048.0
        fig, ax = plt.subplots(figsize=(10.0, 4.0), constrained_layout=True)
        ax.plot(t, noisy, color="#94a3b8", alpha=0.55, lw=1.0, label="Whitened Strain Input")
        if clean_ref is not None:
            ax.plot(t, clean_ref, color="#0f172a", lw=1.6, label="Ground-Truth Clean Strain")
        ax.plot(t, denoised, color="#e11d48", lw=1.6, ls="--", label="BlackHoleGPT Denoised")
        ax.set_title(
            f"{label} | Pred M_c={params['chirp_mass_msun']:.1f} M_sun ({latency_ms:.1f} ms)",
            fontweight="bold",
        )
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Normalized Strain")
        ax.legend(loc="upper left")
        ax.grid(True, alpha=0.25)
        fig.savefig(args.out, dpi=180)
        plt.close(fig)
        print(f"Saved plot to {args.out}")


def _cmd_benchmark_real(args: argparse.Namespace) -> None:
    from .eval_real_gwtc import run_real_gwtc_benchmark

    report = run_real_gwtc_benchmark(output_dir=args.out)
    print(json.dumps(report["coincidence_summary"], indent=2))
    print(json.dumps(report["real_ligo_noise_injections"], indent=2))


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        prog="bhgpt",
        description="BlackHoleGPT CLI — Physics-Informed Neural Operator for Gravitational Waves",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Show model architecture and environment summary.")
    p_info.set_defaults(func=_cmd_info)

    p_den = sub.add_parser("denoise", help="Denoise a real GWOSC event or synthetic BBH merger.")
    p_den.add_argument("--event", type=str, default="GW150914", help="GWOSC event name (e.g., GW150914).")
    p_den.add_argument("--detector", type=str, default="H1", choices=["H1", "L1"])
    p_den.add_argument("--synthetic", action="store_true", help="Run on synthetic post-Newtonian BBH chirp.")
    p_den.add_argument("--mass1", type=float, default=35.6)
    p_den.add_argument("--mass2", type=float, default=30.6)
    p_den.add_argument("--spin1", type=float, default=0.0)
    p_den.add_argument("--spin2", type=float, default=0.0)
    p_den.add_argument("--distance", type=float, default=420.0)
    p_den.add_argument("--weights", type=str, default="default", help="Checkpoint path, URL, or HF repo ID.")
    p_den.add_argument("--device", type=str, default=None, help="Device override ('cpu' or 'cuda').")
    p_den.add_argument("--out", type=str, default=None, help="Optional PNG plot path.")
    p_den.set_defaults(func=_cmd_denoise)

    p_bench = sub.add_parser("benchmark-real", help="Run multi-event real LIGO GWTC-1 benchmark.")
    p_bench.add_argument("--out", type=str, default="results", help="Output directory for JSON & plots.")
    p_bench.set_defaults(func=_cmd_benchmark_real)

    parsed = parser.parse_args(argv)
    parsed.func(parsed)


if __name__ == "__main__":
    main(sys.argv[1:])
