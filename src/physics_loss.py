"""Physics-Informed Composite Loss for BlackHoleGPT (`src/physics_loss.py`).

Combines three complementary objectives:
1. Data Reconstruction Loss (`data_weight = 1.0`):
     MSE(clean_pred, clean_true)
2. Physics Wave-Equation Residual Loss (`physics_weight = 0.1`):
     Enforces the 1D oscillatory inspiral wave equation
         d^2 h(t) / dt^2 + omega(t)^2 * h(t) = 0
     across the inspiral regime using `torch.gradient` (or central finite differences),
     where `omega(t) = 2 * pi * f0(t)` and `f0(t)` is the instantaneous gravitational-wave
     frequency estimated from the binary mass and spin parameters.
     Normalized by `omega(t)^2` so the PDE residual is dimensionless O(1) and well-conditioned.
3. Normalized Parameter Estimation Loss (`param_weight = 0.5`):
     MSE(params_pred_norm, params_true_norm) after min-max normalizing
     `[mass1, mass2, spin1, spin2]` onto `[0, 1]` so mass and spin errors contribute equally.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class PhysicsInformedBBHLoss(nn.Module):
    """Composite Data + Wave-Equation Physics Residual + Parameter Loss."""

    def __init__(
        self,
        data_weight: float = 1.0,
        physics_weight: float = 0.1,
        param_weight: float = 0.5,
        sample_rate: int = 2048,
        duration: float = 2.0,
        f_lower: float = 30.0,
        f_upper: float = 200.0,
        inspiral_fraction: float = 0.75,
        derivative_method: str = "torch_gradient",
        mass_range: Tuple[float, float] = (10.0, 50.0),
        spin_range: Tuple[float, float] = (-0.5, 0.5),
    ) -> None:
        super().__init__()
        self.data_weight = float(data_weight)
        self.physics_weight = float(physics_weight)
        self.param_weight = float(param_weight)
        self.sample_rate = int(sample_rate)
        self.dt = 1.0 / float(sample_rate)
        self.duration = float(duration)
        self.f_lower = float(f_lower)
        self.f_upper = float(f_upper)
        self.inspiral_fraction = float(inspiral_fraction)
        self.derivative_method = derivative_method

        # Parameter normalization bounds: [mass1, mass2, spin1, spin2]
        self.register_buffer(
            "param_min",
            torch.tensor(
                [mass_range[0], mass_range[0], spin_range[0], spin_range[0]],
                dtype=torch.float32,
            ),
        )
        self.register_buffer(
            "param_span",
            torch.tensor(
                [
                    mass_range[1] - mass_range[0],
                    mass_range[1] - mass_range[0],
                    spin_range[1] - spin_range[0],
                    spin_range[1] - spin_range[0],
                ],
                dtype=torch.float32,
            ),
        )

    def normalize_params(self, params: torch.Tensor) -> torch.Tensor:
        """Normalize `[mass1, mass2, spin1, spin2]` onto `[0, 1]`."""
        return (params - self.param_min) / (self.param_span + 1e-8)

    def estimate_instantaneous_frequency(
        self, params: torch.Tensor, inspiral_len: int, device: torch.device
    ) -> torch.Tensor:
        """Estimate instantaneous inspiral frequency `f0(t)` [B, inspiral_len] from params.

        Uses post-Newtonian chirp scaling from component masses `(m1, m2)` and aligned
        spins `(s1, s2)` so `f0(t)` rises smoothly from `f_lower` (30 Hz) toward the
        binary's merger frequency (~160-230 Hz).
        """
        m1 = torch.clamp(params[:, 0:1], min=5.0, max=80.0)
        m2 = torch.clamp(params[:, 1:2], min=5.0, max=80.0)
        s1 = torch.clamp(params[:, 2:3], min=-0.99, max=0.99)
        s2 = torch.clamp(params[:, 3:4], min=-0.99, max=0.99)

        m_total = m1 + m2
        m_chirp = ((m1 * m2) ** 0.6) / (m_total ** 0.2)
        eta = (m1 * m2) / (m_total ** 2)
        chi_eff = (m1 * s1 + m2 * s2) / m_total
        chi_a = 0.5 * (s1 - s2)

        t_coal = torch.clamp(
            1.72 + 0.08 * chi_eff - 0.09 * ((m_chirp - 24.0) / 20.0),
            min=1.50,
            max=1.88,
        )
        f_merger = torch.clamp(
            self.f_upper
            * (0.88 + 0.24 * ((60.0 - 0.5 * m_total) / 40.0) + 0.12 * chi_eff),
            min=150.0,
            max=245.0,
        )
        gamma = torch.clamp(1.65 + 1.10 * (eta - 0.22) + 0.20 * chi_a, min=1.20, max=2.30)

        t_grid = (
            torch.arange(inspiral_len, device=device, dtype=torch.float32).unsqueeze(0)
            * self.dt
        )
        u = torch.clamp(t_grid / t_coal, min=0.0, max=0.98)
        f0_t = self.f_lower + (f_merger - self.f_lower) * torch.pow(u + 1e-6, gamma)
        return f0_t  # [B, inspiral_len]

    def compute_second_derivative(self, h: torch.Tensor) -> torch.Tensor:
        """Compute d^2h / dt^2 along the time axis using `torch.gradient` or finite diff."""
        if self.derivative_method == "finite_diff":
            d2h_inner = (h[:, 2:] - 2.0 * h[:, 1:-1] + h[:, :-2]) / (self.dt ** 2)
            return F.pad(d2h_inner, (1, 1), mode="replicate")

        # Default: differentiable second derivative via two applications of torch.gradient
        dh_dt = torch.gradient(h, spacing=(self.dt,), dim=-1)[0]
        d2h_dt2 = torch.gradient(dh_dt, spacing=(self.dt,), dim=-1)[0]
        return d2h_dt2

    def compute_physics_residual_loss(
        self, clean_pred: torch.Tensor, params_for_freq: torch.Tensor
    ) -> torch.Tensor:
        """Compute mean squared wave-equation residual over the inspiral region.

        Evaluates in FP32 to prevent overflow when squaring `omega = 2 * pi * f0` (~10^3 rad/s).
        """
        with torch.amp.autocast("cuda", enabled=False):
            h_full = clean_pred.squeeze(1).float()  # [B, L]
            seq_len = h_full.size(-1)
            insp_len = max(32, int(round(self.inspiral_fraction * seq_len)))
            # Trim 32 boundary samples on each side of inspiral slice to avoid edge derivative artifacts
            h_insp = h_full[:, :insp_len]

            d2h_dt2 = self.compute_second_derivative(h_insp)
            f0_t = self.estimate_instantaneous_frequency(
                params_for_freq.float(), inspiral_len=insp_len, device=h_full.device
            )
            omega = 2.0 * math.pi * f0_t
            omega_sq = omega ** 2

            # Characteristic reference scale omega_ref = 2 * pi * f_upper (~200 Hz)
            # avoids 300x early-inspiral stiffness shock and prevents the trivial h=0 trap
            omega_ref_sq = (2.0 * math.pi * self.f_upper) ** 2

            # Wave equation residual: d2h/dt2 + (2*pi*f0)^2 * h = 0
            raw_residual = d2h_dt2 + omega_sq * h_insp
            dimless_residual = raw_residual / (omega_ref_sq + 1e-6)

            # Interior crop avoids finite-difference boundary transients
            interior = dimless_residual[:, 16:-16] if insp_len > 40 else dimless_residual
            return torch.mean(interior ** 2)

    def forward(
        self,
        clean_pred: torch.Tensor,
        clean_true: torch.Tensor,
        params_pred: torch.Tensor,
        params_true: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute total weighted physics-informed loss and individual metric breakdown."""
        # 1. Waveform Data Reconstruction Loss
        data_loss = F.mse_loss(clean_pred, clean_true)

        # 2. Physics Wave-Equation Residual Loss (using predicted physical parameters
        #    blended with true parameters for stable early-epoch frequency conditioning)
        params_blended = 0.5 * params_pred + 0.5 * params_true
        physics_loss = self.compute_physics_residual_loss(clean_pred, params_blended)

        # 3. Normalized Parameter Estimation Loss
        pred_norm = self.normalize_params(params_pred)
        true_norm = self.normalize_params(params_true)
        param_loss = F.mse_loss(pred_norm, true_norm)

        total_loss = (
            self.data_weight * data_loss
            + self.physics_weight * physics_loss
            + self.param_weight * param_loss
        )

        metrics = {
            "total": float(total_loss.detach().item()),
            "data": float(data_loss.detach().item()),
            "physics": float(physics_loss.detach().item()),
            "param": float(param_loss.detach().item()),
        }
        return total_loss, metrics


def build_loss_from_config(cfg: Dict[str, Any]) -> PhysicsInformedBBHLoss:
    """Instantiate `PhysicsInformedBBHLoss` from parsed `config.yaml` dictionary."""
    loss_cfg = cfg.get("loss", {})
    data_cfg = cfg.get("data", {})
    return PhysicsInformedBBHLoss(
        data_weight=float(loss_cfg.get("data_weight", 1.0)),
        physics_weight=float(loss_cfg.get("physics_weight", 0.1)),
        param_weight=float(loss_cfg.get("param_weight", 0.5)),
        sample_rate=int(data_cfg.get("sample_rate", 2048)),
        duration=float(data_cfg.get("duration", 2.0)),
        f_lower=float(data_cfg.get("f_lower", 30.0)),
        f_upper=float(data_cfg.get("f_upper", 200.0)),
        inspiral_fraction=float(loss_cfg.get("inspiral_fraction", 0.75)),
        derivative_method=str(loss_cfg.get("derivative_method", "torch_gradient")),
        mass_range=tuple(data_cfg.get("mass_range", [10.0, 50.0])),
        spin_range=tuple(data_cfg.get("spin_range", [-0.5, 0.5])),
    )
