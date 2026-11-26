"""Evaluation and visualization suite for BlackHoleGPT (`src/evaluate.py`).

Loads `checkpoints/best.pt`, evaluates on the held-out 10% test set, computes:
- Waveform MSE and MAE
- SNR Improvement (SNR(noisy) vs SNR(denoised) in dB)
- Gravitational-Wave Overlap / Match (PyCBC `match` if available, else cosine similarity)
- Component Mass Parameter Estimation Error (`MAE(mass1)`, `MAE(mass2)` in M_sun)

Generates and saves 3 publication-quality figures in `results/`:
1. `results/waveform_overlay.png` : Noisy vs Clean vs Predicted waveform overlay
2. `results/loss_curve.png`       : Training & validation loss curves across epochs
3. `results/mass_scatter.png`     : Predicted vs True component masses (m1, m2)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from .data_gen import PYCBC_AVAILABLE, load_config, set_seed
    from .dataset import create_dataloaders
    from .model import build_model_from_config
except ImportError:
    from src.data_gen import PYCBC_AVAILABLE, load_config, set_seed  # noqa: E402
    from src.dataset import create_dataloaders  # noqa: E402
    from src.model import build_model_from_config  # noqa: E402

if PYCBC_AVAILABLE:
    from pycbc.filter import match as pycbc_match
    from pycbc.psd import aLIGOZeroDetHighPower
    from pycbc.types import TimeSeries

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("BlackHoleGPT.evaluate")


def compute_scale_aligned_snr_db(est: np.ndarray, ref: np.ndarray, eps: float = 1e-12) -> float:
    """Compute scale-aligned Signal-to-Noise Ratio (dB) between `est` and `ref`.

    Projects `est` onto `ref` (`alpha * ref`) to remove arbitrary per-sample peak
    normalization differences between noisy and clean signals before measuring
    in-band noise power.
    """
    dot = float(np.dot(est, ref))
    ref_energy = float(np.dot(ref, ref)) + eps
    alpha = dot / ref_energy
    proj = alpha * ref
    noise = est - proj
    snr_ratio = (float(np.dot(proj, proj)) + eps) / (float(np.dot(noise, noise)) + eps)
    return float(10.0 * np.log10(max(snr_ratio, eps)))


def compute_waveform_overlap(
    pred: np.ndarray,
    true: np.ndarray,
    sample_rate: int = 2048,
    f_lower: float = 30.0,
) -> float:
    """Compute GW overlap/match using PyCBC `match` if installed, else cosine similarity."""
    if PYCBC_AVAILABLE:
        try:
            dt = 1.0 / float(sample_rate)
            flen = len(true) // 2 + 1
            delta_f = 1.0 / (len(true) * dt)
            psd = aLIGOZeroDetHighPower(flen, delta_f, 20.0)
            hp_pred = TimeSeries(pred.astype(np.float64), delta_t=dt)
            hp_true = TimeSeries(true.astype(np.float64), delta_t=dt)
            m_val, _ = pycbc_match(hp_pred, hp_true, psd=psd, low_frequency_cutoff=f_lower)
            return float(m_val)
        except Exception:
            pass

    denom = (np.linalg.norm(pred) * np.linalg.norm(true)) + 1e-12
    return float(np.dot(pred, true) / denom)


def plot_waveform_overlay(
    noisy: np.ndarray,
    clean: np.ndarray,
    pred: np.ndarray,
    overlap_val: float,
    snr_noisy: float,
    snr_denoised: float,
    sample_rate: int,
    out_path: Path,
) -> None:
    """Save 2-panel waveform comparison (full 2s strain + merger zoom & residual)."""
    t = np.arange(len(clean)) / float(sample_rate)
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), constrained_layout=True)

    # Panel 1: Full 2-second inspiral-merger-ringdown strain
    ax0 = axes[0]
    ax0.plot(t, noisy, color="#94a3b8", alpha=0.55, lw=1.0, label=f"Noisy Input ({snr_noisy:.1f} dB)")
    ax0.plot(t, clean, color="#0f172a", lw=1.8, label="Ground-Truth Clean BBH")
    ax0.plot(
        t,
        pred,
        color="#e11d48",
        lw=1.5,
        ls="--",
        label=f"BlackHoleGPT Predicted ({snr_denoised:.1f} dB, Overlap={overlap_val:.3f})",
    )
    ax0.set_title("Gravitational-Wave Strain Reconstruction (Full 2.0 s Window)", fontsize=12, fontweight="bold")
    ax0.set_xlabel("Time (s)")
    ax0.set_ylabel("Normalized Strain")
    ax0.set_xlim(t[0], t[-1])
    ax0.grid(True, alpha=0.25)
    ax0.legend(loc="upper left", frameon=True)

    # Panel 2: Zoom around merger peak (+/- 0.20s) + pointwise error
    peak_idx = int(np.argmax(np.abs(clean)))
    t_peak = t[peak_idx]
    t_min = max(0.0, t_peak - 0.25)
    t_max = min(float(t[-1]), t_peak + 0.12)
    mask = (t >= t_min) & (t <= t_max)

    ax1 = axes[1]
    ax1.plot(t[mask], noisy[mask], color="#94a3b8", alpha=0.45, lw=1.0, label="Noisy Input")
    ax1.plot(t[mask], clean[mask], color="#0f172a", lw=2.0, label="Clean True")
    ax1.plot(t[mask], pred[mask], color="#e11d48", lw=1.8, ls="--", label="Predicted Clean")
    ax1.plot(
        t[mask],
        pred[mask] - clean[mask],
        color="#0284c7",
        lw=1.2,
        alpha=0.85,
        label="Residual (Pred - True)",
    )
    ax1.set_title("Merger & Ringdown Zoom + Pointwise Residual", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Normalized Strain")
    ax1.set_xlim(t_min, t_max)
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper left", ncol=2, frameon=True)

    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_loss_curve(history: Dict[str, List[float]], out_path: Path) -> None:
    """Save training & validation total loss + component losses plot."""
    epochs = history.get("epoch", list(range(1, len(history.get("train_loss", [])) + 1)))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)

    ax0 = axes[0]
    ax0.plot(epochs, history.get("train_loss", []), "o-", color="#2563eb", lw=2.0, label="Train Total Loss")
    ax0.plot(epochs, history.get("val_loss", []), "s-", color="#dc2626", lw=2.0, label="Val Total Loss")
    ax0.set_title("Total Physics-Informed Loss Curve", fontsize=12, fontweight="bold")
    ax0.set_xlabel("Epoch")
    ax0.set_ylabel("Weighted Total Loss")
    ax0.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax0.grid(True, alpha=0.3)
    ax0.legend(frameon=True)

    ax1 = axes[1]
    if "val_data_loss" in history:
        ax1.plot(epochs, history["val_data_loss"], "o-", color="#059669", lw=1.8, label="Val Data MSE")
    if "val_physics_loss" in history:
        ax1.plot(epochs, history["val_physics_loss"], "^-", color="#d97706", lw=1.8, label="Val Physics Residual")
    if "val_param_loss" in history:
        ax1.plot(epochs, history["val_param_loss"], "d-", color="#7c3aed", lw=1.8, label="Val Param MSE")
    ax1.set_title("Validation Sub-Loss Components", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Unweighted Component Loss")
    ax1.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax1.grid(True, alpha=0.3)
    ax1.legend(frameon=True)

    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_mass_scatter(
    params_true: np.ndarray,
    params_pred: np.ndarray,
    mae_m1: float,
    mae_m2: float,
    out_path: Path,
) -> None:
    """Save Predicted vs True scatter plot for component masses m1 and m2."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), constrained_layout=True)

    configs = [
        (0, "Primary Mass $m_1$ ($M_\\odot$)", mae_m1, "#2563eb"),
        (1, "Secondary Mass $m_2$ ($M_\\odot$)", mae_m2, "#059669"),
    ]

    for ax, (idx, title, mae_val, color) in zip(axes, configs):
        y_true = params_true[:, idx]
        y_pred = params_pred[:, idx]
        lo = min(10.0, float(np.min(y_true)) - 2.0, float(np.min(y_pred)) - 2.0)
        hi = max(50.0, float(np.max(y_true)) + 2.0, float(np.max(y_pred)) + 2.0)

        ax.plot([lo, hi], [lo, hi], ls="--", color="#334155", lw=1.5, label="Ideal $y = x$")
        ax.scatter(
            y_true,
            y_pred,
            color=color,
            alpha=0.78,
            edgecolors="white",
            linewidth=0.6,
            s=52,
            label=f"Test Events (MAE = {mae_val:.2f} $M_\\odot$)",
        )
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("True Mass ($M_\\odot$)")
        ax.set_ylabel("Predicted Mass ($M_\\odot$)")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, alpha=0.28)
        ax.legend(loc="upper left", frameon=True)

    fig.savefig(out_path, dpi=180)
    plt.close(fig)


@torch.no_grad()
def evaluate_checkpoint(
    checkpoint_path: str = "checkpoints/best.pt",
    config_path: str = "config.yaml",
    data_path_override: Optional[str] = None,
    results_dir_override: Optional[str] = None,
    fast_mode: Optional[bool] = None,
) -> Dict[str, float]:
    """Load best checkpoint, compute test metrics, and export all 3 diagnostic plots."""
    cfg_fallback = load_config(config_path)
    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.is_absolute() and not ckpt_file.exists():
        candidate = PROJECT_ROOT / checkpoint_path
        if candidate.exists():
            ckpt_file = candidate

    if not ckpt_file.exists():
        raise FileNotFoundError(
            f"Checkpoint not found at '{checkpoint_path}'. Run `python src/train.py` first."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_file, map_location=device, weights_only=False)
    cfg = ckpt.get("config", cfg_fallback)
    set_seed(int(cfg.get("seed", 42)))

    is_fast = ckpt.get("fast_mode", False) if fast_mode is None else bool(fast_mode)
    _, _, test_loader = create_dataloaders(
        cfg, fast_mode=is_fast, h5_path_override=data_path_override
    )

    model = build_model_from_config(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.eval()

    noisy_list, clean_list, pred_list = [], [], []
    p_true_list, p_pred_list = [], []
    sig_prob_list = []

    for noisy, clean, params in test_loader:
        noisy_dev = noisy.to(device)
        clean_pred, params_pred, sig_logit, _ = model.forward_full(noisy_dev)

        noisy_list.append(noisy.squeeze(1).numpy())
        clean_list.append(clean.squeeze(1).numpy())
        pred_list.append(clean_pred.squeeze(1).cpu().numpy())
        p_true_list.append(params.numpy())
        p_pred_list.append(params_pred.cpu().numpy())
        sig_prob_list.append(torch.sigmoid(sig_logit).cpu().numpy())

    noisy_all = np.concatenate(noisy_list, axis=0)
    clean_all = np.concatenate(clean_list, axis=0)
    pred_all = np.concatenate(pred_list, axis=0)
    p_true_all = np.concatenate(p_true_list, axis=0)
    p_pred_all = np.concatenate(p_pred_list, axis=0)
    sig_prob_all = np.concatenate(sig_prob_list, axis=0)

    sample_rate = int(cfg.get("data", {}).get("sample_rate", 2048))
    f_lower = float(cfg.get("data", {}).get("f_lower", 30.0))

    mse = float(np.mean((pred_all - clean_all) ** 2))
    mae = float(np.mean(np.abs(pred_all - clean_all)))

    # Separate signal-present BBH windows from pure-noise null windows
    sig_mask = np.max(np.abs(clean_all), axis=-1) > 1e-4
    null_mask = ~sig_mask
    sig_indices = np.where(sig_mask)[0]

    snr_noisy_vals = [
        compute_scale_aligned_snr_db(noisy_all[i], clean_all[i]) for i in sig_indices
    ]
    snr_denoised_vals = [
        compute_scale_aligned_snr_db(pred_all[i], clean_all[i]) for i in sig_indices
    ]
    overlaps = [
        compute_waveform_overlap(pred_all[i], clean_all[i], sample_rate=sample_rate, f_lower=f_lower)
        for i in sig_indices
    ]
    noisy_overlaps = [
        compute_waveform_overlap(noisy_all[i], clean_all[i], sample_rate=sample_rate, f_lower=f_lower)
        for i in sig_indices
    ]

    mean_snr_noisy = float(np.mean(snr_noisy_vals))
    mean_snr_denoised = float(np.mean(snr_denoised_vals))
    snr_improvement = mean_snr_denoised - mean_snr_noisy
    mean_overlap = float(np.mean(overlaps))
    mean_noisy_overlap = float(np.mean(noisy_overlaps))

    p_true_sig = p_true_all[sig_mask]
    p_pred_sig = p_pred_all[sig_mask]
    mae_mass1 = float(np.mean(np.abs(p_pred_sig[:, 0] - p_true_sig[:, 0])))
    mae_mass2 = float(np.mean(np.abs(p_pred_sig[:, 1] - p_true_sig[:, 1])))
    mae_spin1 = float(np.mean(np.abs(p_pred_sig[:, 2] - p_true_sig[:, 2])))
    mae_spin2 = float(np.mean(np.abs(p_pred_sig[:, 3] - p_true_sig[:, 3])))

    null_rms = (
        float(np.mean(np.sqrt(np.mean(pred_all[null_mask] ** 2, axis=-1))))
        if np.any(null_mask)
        else 0.0
    )
    det_acc = float(np.mean((sig_prob_all >= 0.5) == sig_mask))

    res_rel = results_dir_override or cfg.get("evaluation", {}).get("results_dir", "results")
    res_dir = PROJECT_ROOT / res_rel if not Path(res_rel).is_absolute() else Path(res_rel)
    res_dir.mkdir(parents=True, exist_ok=True)

    # Select representative median-overlap signal test event for visual waveform overlay
    rel_med = int(np.argsort(overlaps)[len(overlaps) // 2])
    best_demo_idx = int(sig_indices[rel_med])
    overlay_path = res_dir / "waveform_overlay.png"
    plot_waveform_overlay(
        noisy=noisy_all[best_demo_idx],
        clean=clean_all[best_demo_idx],
        pred=pred_all[best_demo_idx],
        overlap_val=overlaps[rel_med],
        snr_noisy=snr_noisy_vals[rel_med],
        snr_denoised=snr_denoised_vals[rel_med],
        sample_rate=sample_rate,
        out_path=overlay_path,
    )

    # Load training history from checkpoint or JSON
    history = ckpt.get("history", {})
    hist_json = PROJECT_ROOT / cfg.get("training", {}).get(
        "history_path", "results/train_history.json"
    )
    if not history and hist_json.exists():
        with open(hist_json, "r", encoding="utf-8") as f:
            history = json.load(f)

    loss_plot_path = res_dir / "loss_curve.png"
    plot_loss_curve(history=history, out_path=loss_plot_path)

    scatter_path = res_dir / "mass_scatter.png"
    plot_mass_scatter(
        params_true=p_true_sig,
        params_pred=p_pred_sig,
        mae_m1=mae_mass1,
        mae_m2=mae_mass2,
        out_path=scatter_path,
    )

    metrics = {
        "num_test_samples": int(len(clean_all)),
        "num_signal_samples": int(np.sum(sig_mask)),
        "num_null_samples": int(np.sum(null_mask)),
        "mse": mse,
        "mae": mae,
        "null_noise_rms": null_rms,
        "signal_detection_accuracy": det_acc,
        "snr_noisy_db": mean_snr_noisy,
        "snr_denoised_db": mean_snr_denoised,
        "snr_improvement_db": snr_improvement,
        "overlap_noisy": mean_noisy_overlap,
        "overlap_denoised": mean_overlap,
        "mae_mass1_msun": mae_mass1,
        "mae_mass2_msun": mae_mass2,
        "mae_spin1": mae_spin1,
        "mae_spin2": mae_spin2,
    }

    with open(res_dir / "eval_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    target_ov = float(cfg.get("evaluation", {}).get("target_overlap", 0.90))
    ov_status = "PASS (>= {:.2f})".format(target_ov) if mean_overlap >= target_ov else "WARMUP (< {:.2f})".format(target_ov)

    print("=" * 68)
    print("BlackHoleGPT Test-Set Evaluation Summary")
    print("-" * 68)
    print(f"  Test Samples           : {metrics['num_test_samples']}")
    print(f"  Waveform MSE           : {mse:.6f}")
    print(f"  Waveform MAE           : {mae:.6f}")
    print(
        f"  SNR (Noisy -> Denoised): {mean_snr_noisy:.2f} dB -> {mean_snr_denoised:.2f} dB "
        f"(+{snr_improvement:.2f} dB)"
    )
    print(
        f"  Waveform Overlap/Match : {mean_overlap:.4f} (noisy baseline: {mean_noisy_overlap:.4f}) [{ov_status}]"
    )
    print(f"  Mass1 MAE              : {mae_mass1:.2f} M_sun")
    print(f"  Mass2 MAE              : {mae_mass2:.2f} M_sun")
    print(f"  Spin1 / Spin2 MAE      : {mae_spin1:.3f} / {mae_spin2:.3f}")
    print("-" * 68)
    print(f"  Saved Plots            : {overlay_path}")
    print(f"                           {loss_plot_path}")
    print(f"                           {scatter_path}")
    print("=" * 68)

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate BlackHoleGPT on held-out test set.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/best.pt",
        help="Path to saved model checkpoint.",
    )
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    parser.add_argument(
        "--data_path", type=str, default=None, help="Optional override for HDF5 dataset path."
    )
    parser.add_argument(
        "--results_dir", type=str, default=None, help="Optional directory for output plots."
    )
    args = parser.parse_args()

    evaluate_checkpoint(
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        data_path_override=args.data_path,
        results_dir_override=args.results_dir,
    )


if __name__ == "__main__":
    main()
