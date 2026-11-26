"""Training script for BlackHoleGPT (`src/train.py`).

Features:
- Optimizer: AdamW (`lr=1e-3`, `weight_decay=1e-4`) + CosineAnnealingLR scheduler
- Automatic Mixed Precision (`torch.amp`) when CUDA GPU (e.g., Colab T4) is available
- Early stopping (`patience=5`) monitoring validation total loss
- Saves best model checkpoint to `checkpoints/best.pt` and history to `results/train_history.json`
- Supports `--mode fast` (trains on up to 200 samples for 2 epochs for rapid CPU verification)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn.functional as F

# Ensure repo root is on sys.path when invoked as `python src/train.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from .data_gen import generate_dataset, load_config, set_seed
    from .dataset import create_dataloaders
    from .model import build_model_from_config, print_model_summary
    from .physics_loss import build_loss_from_config
except ImportError:
    from src.data_gen import generate_dataset, load_config, set_seed  # noqa: E402
    from src.dataset import create_dataloaders  # noqa: E402
    from src.model import build_model_from_config, print_model_summary  # noqa: E402
    from src.physics_loss import build_loss_from_config  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("BlackHoleGPT.train")


def compute_batch_overlap(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Compute mean normalized inner product (cosine overlap) across signal-present samples."""
    p = pred.squeeze(1).float()
    t = target.squeeze(1).float()
    sig_mask = torch.amax(torch.abs(t), dim=-1) > 1e-4
    if not torch.any(sig_mask):
        return 1.0
    p_s = p[sig_mask]
    t_s = t[sig_mask]
    num = torch.sum(p_s * t_s, dim=-1)
    den = torch.linalg.norm(p_s, dim=-1) * torch.linalg.norm(t_s, dim=-1) + 1e-12
    return float(torch.mean(num / den).item())


def train_one_epoch(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
    grad_clip_norm: float = 1.0,
) -> Dict[str, float]:
    """Run one training epoch and return sample-averaged metrics."""
    model.train()
    totals = {"total": 0.0, "data": 0.0, "physics": 0.0, "param": 0.0, "overlap": 0.0}
    n_samples = 0

    for noisy, clean, params in loader:
        batch_sz = noisy.size(0)
        optimizer.zero_grad(set_to_none=True)

        # On CPU, split large batches (e.g. 32 -> 2x16) via gradient accumulation to keep
        # Transformer attention activations inside L3/physical RAM without swap thrashing.
        micro_sz = 16 if (device.type == "cpu" and batch_sz > 16) else batch_sz
        batch_metrics = {"total": 0.0, "data": 0.0, "physics": 0.0, "param": 0.0}
        batch_ov = 0.0

        for start in range(0, batch_sz, micro_sz):
            end = min(start + micro_sz, batch_sz)
            weight = float(end - start) / float(batch_sz)
            n_sub = noisy[start:end].to(device, non_blocking=True)
            c_sub = clean[start:end].to(device, non_blocking=True)
            p_sub = params[start:end].to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                clean_pred, params_pred, sig_logit, emb = model.forward_full(n_sub)
                flow_nll = model.compute_flow_nll(p_sub, emb)
                loss, loss_dict = criterion(
                    clean_pred,
                    c_sub,
                    params_pred,
                    p_sub,
                    signal_logit=sig_logit,
                    flow_nll=flow_nll,
                )
                scaled_sub_loss = loss * weight

            scaler.scale(scaled_sub_loss).backward()

            with torch.no_grad():
                ov_sub = compute_batch_overlap(clean_pred.detach(), c_sub)
            for k in ("total", "data", "physics", "param"):
                batch_metrics[k] += loss_dict[k] * weight
            batch_ov += ov_sub * weight

        if grad_clip_norm > 0.0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
        scaler.step(optimizer)
        scaler.update()

        for k in ("total", "data", "physics", "param"):
            totals[k] += batch_metrics[k] * batch_sz
        totals["overlap"] += batch_ov * batch_sz
        n_samples += batch_sz

    return {k: v / max(1, n_samples) for k, v in totals.items()}


@torch.no_grad()
def validate(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
    use_amp: bool,
) -> Dict[str, float]:
    """Evaluate model on validation split without gradient updates."""
    model.eval()
    totals = {
        "total": 0.0,
        "data": 0.0,
        "physics": 0.0,
        "param": 0.0,
        "overlap": 0.0,
        "mass_mae": 0.0,
    }
    n_samples = 0

    for noisy, clean, params in loader:
        batch_sz = noisy.size(0)
        noisy = noisy.to(device, non_blocking=True)
        clean = clean.to(device, non_blocking=True)
        params = params.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            clean_pred, params_pred, sig_logit, emb = model.forward_full(noisy)
            flow_nll = model.compute_flow_nll(params, emb)
            _, loss_dict = criterion(
                clean_pred,
                clean,
                params_pred,
                params,
                signal_logit=sig_logit,
                flow_nll=flow_nll,
            )

        ov = compute_batch_overlap(clean_pred, clean)
        sig_mask = torch.amax(torch.abs(clean.squeeze(1)), dim=-1) > 1e-4
        if torch.any(sig_mask):
            mass_mae = float(
                F.l1_loss(params_pred[sig_mask, :2], params[sig_mask, :2]).item()
            )
        else:
            mass_mae = 0.0

        for k in ("total", "data", "physics", "param"):
            totals[k] += loss_dict[k] * batch_sz
        totals["overlap"] += ov * batch_sz
        totals["mass_mae"] += mass_mae * batch_sz
        n_samples += batch_sz

    return {k: v / max(1, n_samples) for k, v in totals.items()}


def run_training(
    cfg: Dict[str, Any],
    fast_mode: bool = False,
    epochs_override: int | None = None,
    batch_size_override: int | None = None,
    data_path_override: str | None = None,
    init_checkpoint: str | None = None,
) -> Dict[str, Any]:
    """Execute full or fast training pipeline and save best checkpoint + history."""
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    data_cfg = cfg.get("data", {})
    train_cfg = cfg.get("training", {})

    h5_rel = data_path_override or data_cfg.get("output_path", "data/bbh_v1.h5")
    h5_path = Path(h5_rel)
    if not h5_path.is_absolute() and not h5_path.exists():
        candidate = PROJECT_ROOT / h5_rel
        if candidate.exists():
            h5_path = candidate

    # Auto-generate dataset if missing so Colab / fresh clones work out of the box
    if not h5_path.exists():
        default_n = (
            int(train_cfg.get("fast", {}).get("max_samples", 200))
            if fast_mode
            else int(data_cfg.get("num_samples", 1000))
        )
        logger.info("Dataset %s not found; auto-generating %d samples...", h5_rel, default_n)
        h5_resolved = PROJECT_ROOT / h5_rel if not Path(h5_rel).is_absolute() else Path(h5_rel)
        generate_dataset(
            output_path=str(h5_resolved),
            num_samples=default_n,
            sample_rate=int(data_cfg.get("sample_rate", 2048)),
            duration=float(data_cfg.get("duration", 2.0)),
            mass_range=tuple(data_cfg.get("mass_range", [10.0, 50.0])),
            spin_range=tuple(data_cfg.get("spin_range", [-0.5, 0.5])),
            distance_range=tuple(data_cfg.get("distance_range", [400.0, 1000.0])),
            f_lower=float(data_cfg.get("f_lower", 30.0)),
            f_upper=float(data_cfg.get("f_upper", 200.0)),
            approximant=str(data_cfg.get("approximant", "SEOBNRv4_opt")),
            seed=seed,
        )
        h5_path = h5_resolved

    if batch_size_override is not None:
        if fast_mode:
            cfg.setdefault("training", {}).setdefault("fast", {})["batch_size"] = batch_size_override
        else:
            cfg.setdefault("training", {})["batch_size"] = batch_size_override

    train_loader, val_loader, test_loader = create_dataloaders(
        cfg, fast_mode=fast_mode, h5_path_override=str(h5_path)
    )

    total_loaded = len(train_loader.dataset) + len(val_loader.dataset) + len(test_loader.dataset)
    epochs = (
        epochs_override
        if epochs_override is not None
        else (
            int(train_cfg.get("fast", {}).get("epochs", 2))
            if fast_mode
            else int(train_cfg.get("epochs", 30))
        )
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(train_cfg.get("mixed_precision", True)) and (device.type == "cuda")

    logger.info(
        "Mode: %s | Device: %s | Mixed Precision (AMP): %s",
        "FAST" if fast_mode else "FULL",
        device,
        use_amp,
    )
    logger.info(
        "Dataset splits (total=%d): train=%d, val=%d, test=%d | epochs=%d",
        total_loaded,
        len(train_loader.dataset),
        len(val_loader.dataset),
        len(test_loader.dataset),
        epochs,
    )

    model = build_model_from_config(cfg).to(device)
    if init_checkpoint is not None:
        init_p = Path(init_checkpoint)
        if not init_p.is_absolute() and not init_p.exists():
            init_p = PROJECT_ROOT / init_checkpoint
        if init_p.exists():
            init_ckpt = torch.load(init_p, map_location=device, weights_only=False)
            raw_sd = init_ckpt.get("model_state_dict", init_ckpt)
            filtered_sd = {
                k: v
                for k, v in raw_sd.items()
                if k not in ("param_center", "param_half_span")
            }
            model.load_state_dict(filtered_sd, strict=False)
            logger.info("Warm-started backbone weights from %s", init_p)

    total_params = print_model_summary(model)
    criterion = build_loss_from_config(cfg).to(device)

    lr = float(train_cfg.get("lr", 1e-3))
    min_lr = float(train_cfg.get("min_lr", 1e-5))
    weight_decay = float(train_cfg.get("weight_decay", 1e-4))
    grad_clip_norm = float(train_cfg.get("grad_clip_norm", 1.0))
    patience = int(train_cfg.get("early_stopping_patience", 5))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs), eta_min=min_lr
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_rel = train_cfg.get("best_checkpoint", "checkpoints/best.pt")
    ckpt_path = PROJECT_ROOT / ckpt_rel if not Path(ckpt_rel).is_absolute() else Path(ckpt_rel)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    hist_rel = train_cfg.get("history_path", "results/train_history.json")
    hist_path = PROJECT_ROOT / hist_rel if not Path(hist_rel).is_absolute() else Path(hist_rel)
    hist_path.parent.mkdir(parents=True, exist_ok=True)

    history: Dict[str, List[float]] = {
        "epoch": [],
        "train_loss": [],
        "train_data_loss": [],
        "train_physics_loss": [],
        "train_param_loss": [],
        "train_overlap": [],
        "val_loss": [],
        "val_data_loss": [],
        "val_physics_loss": [],
        "val_param_loss": [],
        "val_overlap": [],
        "val_mass_mae": [],
        "lr": [],
    }

    best_val_loss = float("inf")
    best_epoch = 0
    epochs_no_improve = 0
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        ep_start = time.perf_counter()
        current_lr = float(optimizer.param_groups[0]["lr"])

        train_metrics = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            use_amp=use_amp,
            grad_clip_norm=grad_clip_norm,
        )
        val_metrics = validate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            use_amp=use_amp,
        )
        scheduler.step()

        history["epoch"].append(epoch)
        history["train_loss"].append(train_metrics["total"])
        history["train_data_loss"].append(train_metrics["data"])
        history["train_physics_loss"].append(train_metrics["physics"])
        history["train_param_loss"].append(train_metrics["param"])
        history["train_overlap"].append(train_metrics["overlap"])
        history["val_loss"].append(val_metrics["total"])
        history["val_data_loss"].append(val_metrics["data"])
        history["val_physics_loss"].append(val_metrics["physics"])
        history["val_param_loss"].append(val_metrics["param"])
        history["val_overlap"].append(val_metrics["overlap"])
        history["val_mass_mae"].append(val_metrics["mass_mae"])
        history["lr"].append(current_lr)

        elapsed_ep = time.perf_counter() - ep_start
        improved = val_metrics["total"] < best_val_loss
        marker = " *BEST*" if improved else ""

        logger.info(
            "Epoch [%02d/%02d] (%.1fs) | Train: %.4f (data=%.4f, phys=%.4f, param=%.4f) | "
            "Val: %.4f (overlap=%.4f, mass_MAE=%.2f M_sun) | lr=%.2e%s",
            epoch,
            epochs,
            elapsed_ep,
            train_metrics["total"],
            train_metrics["data"],
            train_metrics["physics"],
            train_metrics["param"],
            val_metrics["total"],
            val_metrics["overlap"],
            val_metrics["mass_mae"],
            current_lr,
            marker,
        )

        if improved:
            best_val_loss = val_metrics["total"]
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "best_val_loss": best_val_loss,
                    "val_metrics": val_metrics,
                    "total_params": total_params,
                    "fast_mode": fast_mode,
                    "config": cfg,
                    "history": history,
                },
                ckpt_path,
            )
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                logger.info(
                    "Early stopping triggered at epoch %d (no val improvement for %d epochs).",
                    epoch,
                    patience,
                )
                break

    total_time = time.perf_counter() - t0
    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    logger.info(
        "Training finished in %.1fs | Best Epoch: %d | Best Val Loss: %.4f | Saved: %s",
        total_time,
        best_epoch,
        best_val_loss,
        ckpt_path,
    )
    return {
        "best_checkpoint": str(ckpt_path),
        "history_path": str(hist_path),
        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch,
        "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BlackHoleGPT hybrid PINN-Transformer.")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    parser.add_argument(
        "--mode",
        type=str,
        default="full",
        choices=["full", "fast"],
        help="Execution mode: 'full' (30 epochs) or 'fast' (<=200 samples, 2 epochs on CPU).",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Alias flag for `--mode fast`.",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Optional epoch count override.")
    parser.add_argument(
        "--batch_size", type=int, default=None, help="Optional batch size override."
    )
    parser.add_argument(
        "--data_path", type=str, default=None, help="Optional override for HDF5 dataset path."
    )
    parser.add_argument(
        "--init_checkpoint",
        type=str,
        default=None,
        help="Optional pretrained checkpoint to warm-start backbone weights.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    fast_mode = (args.mode == "fast") or bool(args.fast)
    run_training(
        cfg=cfg,
        fast_mode=fast_mode,
        epochs_override=args.epochs,
        batch_size_override=args.batch_size,
        data_path_override=args.data_path,
        init_checkpoint=args.init_checkpoint,
    )


if __name__ == "__main__":
    main()
