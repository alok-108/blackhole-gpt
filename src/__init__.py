"""BlackHoleGPT: Physics-Informed Neural Operator + Transformer for BBH Gravitational Waves."""

__version__ = "0.2.0"

from .data_gen import (
    analytical_aligo_psd,
    compute_chirp_mass,
    generate_fallback_chirp_waveform,
    load_config,
    set_seed,
)
from .dataset import BBHDataset, normalize_per_sample_max
from .inference import load_pretrained_model, predict_strain
from .model import (
    BlackHoleGPT,
    ConditionalRealNVP4D,
    SpectralConv1d,
    build_model_from_config,
    count_parameters,
)
from .physics_loss import PhysicsInformedBBHLoss

__all__ = [
    "__version__",
    "BlackHoleGPT",
    "SpectralConv1d",
    "PhysicsInformedBBHLoss",
    "BBHDataset",
    "predict_strain",
    "load_pretrained_model",
    "build_model_from_config",
    "count_parameters",
    "normalize_per_sample_max",
    "compute_chirp_mass",
    "analytical_aligo_psd",
    "generate_fallback_chirp_waveform",
    "load_config",
    "set_seed",
]
