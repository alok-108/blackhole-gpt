"""PyTorch Dataset and DataLoader utilities for BlackHoleGPT.

Loads `/data/bbh_v1.h5`, validates non-null/finite entries, splits deterministically
into 80% train / 10% val / 10% test BEFORE any augmentation, normalizes each
waveform to [-1, 1] using per-sample max amplitude, and applies physics-preserving
augmentations on the training split.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


def normalize_per_sample_max(waveform: np.ndarray, eps: float = 1e-30) -> np.ndarray:
    """Normalize a 1D or 2D waveform array to [-1, 1] using per-sample max(|h|)."""
    max_abs = np.max(np.abs(waveform), axis=-1, keepdims=True)
    return (waveform / (max_abs + eps)).astype(np.float32)


def shift_waveform_pair(
    noisy: np.ndarray, clean: np.ndarray, shift: int, rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray]:
    """Shift noisy and clean waveforms identically without wrap-around artifacts."""
    if shift == 0:
        return noisy, clean

    n = len(clean)
    noisy_out = np.empty_like(noisy)
    clean_out = np.empty_like(clean)
    edge_std = float(np.std(noisy[:128])) if n >= 128 else 0.1

    if shift > 0:
        noisy_out[shift:] = noisy[: n - shift]
        noisy_out[:shift] = rng.normal(0.0, edge_std, size=shift).astype(np.float32)
        clean_out[shift:] = clean[: n - shift]
        clean_out[:shift] = 0.0
    else:
        s = -shift
        noisy_out[: n - s] = noisy[s:]
        noisy_out[n - s :] = rng.normal(0.0, edge_std, size=s).astype(np.float32)
        clean_out[: n - s] = clean[s:]
        clean_out[n - s :] = 0.0

    return noisy_out, clean_out


class BBHDataset(Dataset):
    """Binary Black Hole waveform dataset for joint denoising and parameter estimation.

    Returns:
        noisy_waveform: Tensor of shape `[1, 4096]`
        clean_waveform: Tensor of shape `[1, 4096]`
        params: Tensor of shape `[4]` corresponding to `[mass1, mass2, spin1, spin2]`
    """

    def __init__(
        self,
        h5_path: str = "data/bbh_v1.h5",
        split: str = "train",
        split_ratios: Tuple[float, float, float] = (0.8, 0.1, 0.1),
        augment: Optional[bool] = None,
        max_time_shift: int = 48,
        scale_range: Tuple[float, float] = (0.8, 1.2),
        extra_noise_std: float = 0.03,
        max_total_samples: Optional[int] = None,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if split not in ("train", "val", "test"):
            raise ValueError(f"Invalid split '{split}'. Expected 'train', 'val', or 'test'.")

        path = Path(h5_path)
        if not path.exists():
            repo_candidate = Path(__file__).resolve().parent.parent / h5_path
            if repo_candidate.exists():
                path = repo_candidate
            else:
                raise FileNotFoundError(
                    f"Dataset file not found at '{h5_path}'. Run `python src/data_gen.py` first."
                )

        with h5py.File(path, "r") as hf:
            clean_all = np.asarray(hf["waveform_clean"][:], dtype=np.float32)
            noisy_all = np.asarray(hf["waveform_noisy"][:], dtype=np.float32)
            params_all = np.asarray(hf["params"][:], dtype=np.float32)

        # Filter out any non-finite rows defensively (ML best practice)
        valid_mask = (
            np.all(np.isfinite(clean_all), axis=1)
            & np.all(np.isfinite(noisy_all), axis=1)
            & np.all(np.isfinite(params_all), axis=1)
        )
        if not np.all(valid_mask):
            clean_all = clean_all[valid_mask]
            noisy_all = noisy_all[valid_mask]
            params_all = params_all[valid_mask]

        total_n = len(clean_all)
        if max_total_samples is not None and max_total_samples < total_n:
            rng_sub = np.random.default_rng(seed)
            sub_idx = rng_sub.permutation(total_n)[:max_total_samples]
            clean_all = clean_all[sub_idx]
            noisy_all = noisy_all[sub_idx]
            params_all = params_all[sub_idx]
            total_n = max_total_samples

        # Deterministic 80% / 10% / 10% split BEFORE preprocessing/augmentation
        rng_split = np.random.default_rng(seed)
        perm = rng_split.permutation(total_n)

        n_train = max(1, int(round(split_ratios[0] * total_n)))
        n_val = max(1, int(round(split_ratios[1] * total_n)))
        if n_train + n_val >= total_n:
            n_train = max(1, total_n - 2)
            n_val = 1

        if split == "train":
            indices = perm[:n_train]
        elif split == "val":
            indices = perm[n_train : n_train + n_val]
        else:
            indices = perm[n_train + n_val :]

        # Normalize waveforms to [-1, 1] using per-sample max amplitude
        self.clean = normalize_per_sample_max(clean_all[indices])
        self.noisy = normalize_per_sample_max(noisy_all[indices])
        # First 4 columns: [mass1, mass2, spin1, spin2]; 5th column is physical SNR
        self.params = params_all[indices, :4].astype(np.float32)
        self.snr = (
            params_all[indices, 4].astype(np.float32)
            if params_all.shape[1] >= 5
            else np.zeros(len(indices), dtype=np.float32)
        )

        self.split = split
        self.augment = (split == "train") if augment is None else bool(augment)
        self.max_time_shift = int(max_time_shift)
        self.scale_range = (float(scale_range[0]), float(scale_range[1]))
        self.extra_noise_std = float(extra_noise_std)
        self.seed = int(seed)
        self._rng = np.random.default_rng(seed + (0 if split == "train" else 1000))

    def __len__(self) -> int:
        return len(self.clean)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        noisy_w = self.noisy[idx].copy()
        clean_w = self.clean[idx].copy()
        target_params = self.params[idx].copy()

        if self.augment:
            # 1. Random time-shift preserving relative phase between noisy and clean
            if self.max_time_shift > 0:
                shift = int(
                    self._rng.integers(-self.max_time_shift, self.max_time_shift + 1)
                )
                noisy_w, clean_w = shift_waveform_pair(noisy_w, clean_w, shift, self._rng)

            # 2. Random polarity inversion (+/-1) for H1 vs L1 antenna symmetry
            if self._rng.random() < 0.5:
                noisy_w = -noisy_w
                clean_w = -clean_w

            # 3. Random amplitude scaling in [0.8, 1.2]
            scale = float(self._rng.uniform(self.scale_range[0], self.scale_range[1]))
            noisy_w = noisy_w * scale
            clean_w = clean_w * scale

            # 4. Random additive Gaussian noise injection on noisy input
            if self.extra_noise_std > 0.0:
                noise_jitter = self._rng.normal(
                    0.0, self.extra_noise_std, size=noisy_w.shape
                ).astype(np.float32)
                noisy_w = noisy_w + noise_jitter

        noisy_tensor = torch.from_numpy(noisy_w).unsqueeze(0).float()   # [1, 4096]
        clean_tensor = torch.from_numpy(clean_w).unsqueeze(0).float()   # [1, 4096]
        params_tensor = torch.from_numpy(target_params).float()         # [4]
        return noisy_tensor, clean_tensor, params_tensor


def create_dataloaders(
    cfg: Dict[str, Any],
    fast_mode: bool = False,
    h5_path_override: Optional[str] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create deterministic train, val, and test DataLoaders from config dictionary."""
    seed = int(cfg.get("seed", 42))
    data_cfg = cfg.get("data", {})
    train_cfg = cfg.get("training", {})
    aug_cfg = data_cfg.get("augmentation", {})

    h5_path = h5_path_override or data_cfg.get("output_path", "data/bbh_v1.h5")
    split_ratios = tuple(data_cfg.get("split_ratios", [0.8, 0.1, 0.1]))
    aug_enabled = bool(aug_cfg.get("enabled", True))
    max_shift = int(aug_cfg.get("max_time_shift", 48))
    scale_range = tuple(aug_cfg.get("scale_range", [0.8, 1.2]))
    extra_noise = float(aug_cfg.get("extra_noise_std", 0.03))

    if fast_mode:
        fast_cfg = train_cfg.get("fast", {})
        max_samples: Optional[int] = int(fast_cfg.get("max_samples", 200))
        batch_size = int(fast_cfg.get("batch_size", 16))
    else:
        max_samples = None
        batch_size = int(train_cfg.get("batch_size", 32))

    num_workers = int(train_cfg.get("num_workers", 0))
    pin_memory = torch.cuda.is_available()

    common_kwargs = dict(
        h5_path=h5_path,
        split_ratios=split_ratios,
        max_time_shift=max_shift,
        scale_range=scale_range,
        extra_noise_std=extra_noise,
        max_total_samples=max_samples,
        seed=seed,
    )

    train_ds = BBHDataset(split="train", augment=aug_enabled, **common_kwargs)
    val_ds = BBHDataset(split="val", augment=False, **common_kwargs)
    test_ds = BBHDataset(split="test", augment=False, **common_kwargs)

    gen = torch.Generator()
    gen.manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=min(batch_size, max(1, len(train_ds))),
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=gen,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=min(batch_size, max(1, len(val_ds))),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=min(batch_size, max(1, len(test_ds))),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return train_loader, val_loader, test_loader
