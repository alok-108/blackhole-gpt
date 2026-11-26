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
        """Estimate General-Relativistic Peters-Mathews inspiral frequency `f0(t)` `[B, inspiral_len]`."""
        g_msun_c3 = 4.92549095e-6
        m1 = torch.clamp(params[:, 0:1], min=4.0, max=80.0)
        m2 = torch.clamp(params[:, 1:2], min=4.0, max=80.0)
        s1 = torch.clamp(params[:, 2:3], min=-0.99, max=0.99)
        s2 = torch.clamp(params[:, 3:4], min=-0.99, max=0.99)

        m_total = m1 + m2
        m_chirp = ((m1 * m2) ** 0.6) / (m_total**0.2)
        mc_sec = m_chirp * g_msun_c3
        eta = (m1 * m2) / (m_total**2)
        chi_eff = (m1 * s1 + m2 * s2) / m_total

        f_merger = torch.clamp(
            (0.058 / (g_msun_c3 * m_total)) * (1.0 + 0.25 * chi_eff),
            min=125.0,
            max=245.0,
        )
        spin_rate_corr = 1.0 - 0.12 * chi_eff + 0.15 * (eta - 0.25)
        tau_merg = (
            (5.0 / 256.0)
            * torch.pow(math.pi * f_merger, -8.0 / 3.0)
            * torch.pow(mc_sec, -5.0 / 3.0)
        )

        t_grid = (
            torch.arange(inspiral_len, device=device, dtype=torch.float32).unsqueeze(0)
            * self.dt
        )
        tau_t = torch.clamp((1.72 - t_grid) * spin_rate_corr + tau_merg, min=1e-4)
        tau_t = torch.maximum(tau_t, tau_merg)
        f0_t = (
            (1.0 / math.pi)
            * torch.pow(mc_sec, -5.0 / 8.0)
            * torch.pow(5.0 / (256.0 * tau_t), 3.0 / 8.0)
        )
        return torch.clamp(f0_t, min=15.0, max=250.0)

    def compute_second_derivative(self, h: torch.Tensor) -> torch.Tensor:
        """Compute d^2h / dt^2 along the time axis using `torch.gradient` or finite diff."""
        if self.derivative_method == "finite_diff":
            d2h_inner = (h[:, 2:] - 2.0 * h[:, 1:-1] + h[:, :-2]) / (self.dt ** 2)
            return F.pad(d2h_inner, (1, 1), mode="replicate")

        # Default: differentiable second derivative via two applications of torch.gradient
        dh_dt = torch.gradient(h, spacing=(self.dt,), dim=-1)[0]
        d2h_dt2 = torch.gradient(dh_dt, spacing=(self.dt,), dim=-1)[0]
        return d2h_dt2

    def compute_physics_residual_per_sample(
        self, clean_pred: torch.Tensor, params_for_freq: torch.Tensor
    ) -> torch.Tensor:
        """Compute per-sample `[B]` mean squared wave-equation residual over inspiral region."""
        with torch.amp.autocast("cuda", enabled=False):
            h_full = clean_pred.squeeze(1).float()  # [B, L]
            seq_len = h_full.size(-1)
            insp_len = max(32, int(round(self.inspiral_fraction * seq_len)))
            h_insp = h_full[:, :insp_len]

            d2h_dt2 = self.compute_second_derivative(h_insp)
            f0_t = self.estimate_instantaneous_frequency(
                params_for_freq.float(), inspiral_len=insp_len, device=h_full.device
            )
            omega = 2.0 * math.pi * f0_t
            omega_sq = omega**2
            omega_ref_sq = (2.0 * math.pi * self.f_upper) ** 2

            raw_residual = d2h_dt2 + omega_sq * h_insp
            dimless_residual = raw_residual / (omega_ref_sq + 1e-6)
            interior = dimless_residual[:, 16:-16] if insp_len > 40 else dimless_residual
            return torch.mean(interior**2, dim=-1)  # [B]

    def compute_physics_residual_loss(
        self, clean_pred: torch.Tensor, params_for_freq: torch.Tensor
    ) -> torch.Tensor:
        """Compute batch-averaged mean squared wave-equation residual over the inspiral region."""
        return torch.mean(self.compute_physics_residual_per_sample(clean_pred, params_for_freq))

    def forward(
        self,
        clean_pred: torch.Tensor,
        clean_true: torch.Tensor,
        params_pred: torch.Tensor,
        params_true: torch.Tensor,
        signal_logit: torch.Tensor | None = None,
        flow_nll: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute total weighted physics-informed loss with null-window masking and flow NLL."""
        # Identify signal-present windows (1.0) vs pure-noise null windows (0.0)
        has_signal = (torch.amax(torch.abs(clean_true), dim=(-2, -1)) > 1e-4).float()
        sig_count = torch.clamp(torch.sum(has_signal), min=1.0)

        # 1. Waveform Data Reconstruction Loss
        per_sample_mse = torch.mean((clean_pred - clean_true) ** 2, dim=(-2, -1))
        data_loss = torch.mean(per_sample_mse)

        # 2. Physics Wave-Equation Residual Loss (masked to signal-present windows)
        params_blended = 0.5 * params_pred + 0.5 * params_true
        phys_per_sample = self.compute_physics_residual_per_sample(clean_pred, params_blended)
        physics_loss = torch.sum(phys_per_sample * has_signal) / sig_count

        # 3. Normalized Parameter Estimation Loss (masked to signal-present windows)
        pred_norm = self.normalize_params(params_pred)
        true_norm = self.normalize_params(params_true)
        param_per_sample = torch.mean((pred_norm - true_norm) ** 2, dim=-1)
        param_loss = torch.sum(param_per_sample * has_signal) / sig_count

        total_loss = (
            self.data_weight * data_loss
            + self.physics_weight * physics_loss
            + self.param_weight * param_loss
        )

        # 4. Optional Signal-Presence BCE + Normalizing Flow Posterior NLL (v0.2)
        bce_val = 0.0
        if signal_logit is not None:
            bce = F.binary_cross_entropy_with_logits(signal_logit.float(), has_signal)
            total_loss = total_loss + 0.15 * bce
            bce_val = float(bce.detach().item())

        flow_val = 0.0
        if flow_nll is not None and torch.sum(has_signal) > 0:
            masked_nll = torch.sum(flow_nll.float() * has_signal) / sig_count
            total_loss = total_loss + 0.04 * masked_nll
            flow_val = float(masked_nll.detach().item())

        metrics = {
            "total": float(total_loss.detach().item()),
            "data": float(data_loss.detach().item()),
            "physics": float(physics_loss.detach().item()),
            "param": float(param_loss.detach().item()),
            "bce": bce_val,
            "flow_nll": flow_val,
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
        mass_range=tuple(data_cfg.get("mass_range", [5.0, 55.0])),
        spin_range=tuple(data_cfg.get("spin_range", [-0.5, 0.5])),
    )
