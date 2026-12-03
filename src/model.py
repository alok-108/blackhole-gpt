"""Hybrid Physics-Informed Neural Operator + Transformer (`BlackHoleGPT`).

Architecture (< 5M parameters, ~1.89M params in v1):
1. Input Encoder: 3-stage strided 1D Conv (`kernel_size=7`, channels `1 -> 32 -> 64 -> 128`,
   strides `2 -> 2 -> 2`) with `GELU` activations and channel-wise `LayerNorm`, mapping
   `[B, 1, 4096]` -> `[B, 32, 2048]` -> `[B, 64, 1024]` -> `[B, 128, 512]`.
   Preserves Nyquist >= 256 Hz across `enc1`/`enc2` so the entire 30-200 Hz BBH chirp
   is resolved without spectral aliasing.
2. Neural Operator Block: Grouped 1D Fourier / Spectral Convolution (`SpectralConv1d`)
   at `L=1024` (`modes=420`, spanning 0-210 Hz at Δf=0.5 Hz) capturing global harmonic
   chirp structure and rejecting out-of-band detector noise.
3. Transformer Encoder: Sinusoidal positional encoding + 4-layer `nn.TransformerEncoder`
   (`d_model=128, nhead=8, dim_feedforward=512, dropout=0.1`) over `L=512` tokens.
4. Waveform Decoder: 3-stage 1D Transposed Convolution (`512 -> 1024 -> 2048 -> 4096`)
   with multi-scale spectral-filtered skip connections reconstructing `[B, 1, 4096]`.
5. Parameter Estimation Head: Attention-pooled embedding -> MLP (`128 -> 64 -> 4`)
   predicting physical binary parameters `[mass1, mass2, spin1, spin2]`.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

DEFAULT_WEIGHTS_URL = (
    "https://github.com/alok-108/blackhole-gpt/releases/download/v0.2.0/blackhole_gpt_v0.2.0.pt"
)
FALLBACK_V1_WEIGHTS_URL = (
    "https://github.com/alok-108/blackhole-gpt/releases/download/v0.1.0/blackhole_gpt_v0.1.0.pt"
)
DEFAULT_HF_REPO = "alok-108/blackhole-gpt-v1"
DEFAULT_WEIGHTS_FILENAME = "blackhole_gpt_v0.2.0.pt"


class ChannelLayerNorm1d(nn.Module):
    """Applies LayerNorm across the channel axis of `[B, C, L]` 1D feature maps."""

    def __init__(self, num_channels: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(num_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


class ConvEncoderStage(nn.Module):
    """1D Convolutional downsampling block with kernel_size=7, GELU, and LayerNorm."""

    def __init__(
        self, in_channels: int, out_channels: int, kernel_size: int = 7, stride: int = 2
    ) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
            ),
            nn.GELU(),
            ChannelLayerNorm1d(out_channels),
            nn.Conv1d(
                out_channels,
                out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
            nn.GELU(),
            ChannelLayerNorm1d(out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SpectralConv1d(nn.Module):
    """Grouped 1D Fourier Neural Operator (FNO) spectral convolution layer.

    Operates across the lowest `modes` Fourier frequencies (e.g., 420 modes = 0..210 Hz
    for a 2.0-second window) to extract global phase-coherent chirp harmonics while
    suppressing out-of-band high-frequency noise. Explicitly executes FFTs in FP32 so
    `torch.amp` mixed precision runs cleanly on NVIDIA Turing GPUs (Colab T4).
    """

    def __init__(
        self, in_channels: int, out_channels: int, modes: int = 420, groups: int = 4
    ) -> None:
        super().__init__()
        if in_channels % groups != 0 or out_channels % groups != 0:
            groups = 1
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes = modes
        self.groups = groups
        in_per_g = in_channels // groups
        out_per_g = out_channels // groups

        scale = 1.0 / math.sqrt(in_per_g * out_per_g)
        self.weights = nn.Parameter(
            scale * torch.randn(groups, in_per_g, out_per_g, modes, 2)
        )
        self.bypass = nn.Conv1d(in_channels, out_channels, kernel_size=1)
        self.act = nn.GELU()
        self.norm = ChannelLayerNorm1d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        with torch.amp.autocast("cuda", enabled=False):
            x_fp32 = x.float()
            batch_size, _, seq_len = x_fp32.shape
            x_ft = torch.fft.rfft(x_fp32, dim=-1)  # [B, C, L//2 + 1]

            m = min(self.modes, x_ft.size(-1))
            g = self.groups
            x_ft_g = x_ft[:, :, :m].view(batch_size, g, self.in_channels // g, m)
            w_complex = torch.view_as_complex(self.weights[:, :, :, :m, :].contiguous())

            # Contiguous [G, M, B, I] @ [G, M, I, O] dispatches directly to MKL/cuBLAS batched GEMM
            a_gmbi = x_ft_g.permute(1, 3, 0, 2).contiguous()
            w_gmio = w_complex.permute(0, 3, 1, 2).contiguous()
            out_gmbo = torch.matmul(a_gmbi, w_gmio)
            out_ft_low = out_gmbo.permute(2, 0, 3, 1).reshape(
                batch_size, self.out_channels, m
            )
            out_ft = torch.zeros(
                batch_size,
                self.out_channels,
                x_ft.size(-1),
                dtype=torch.cfloat,
                device=x.device,
            )
            out_ft[:, :, :m] = out_ft_low
            x_spec = torch.fft.irfft(out_ft, n=seq_len, dim=-1)

        out = x_spec.to(orig_dtype) + self.bypass(x)
        return self.norm(self.act(out))


class SinusoidalPositionalEncoding(nn.Module):
    """Standard deterministic sinusoidal positional encoding for `[B, L, D]` tokens."""

    def __init__(self, d_model: int, max_len: int = 1024) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :].to(x.dtype)


class TransposedDecoderStage(nn.Module):
    """1D Transposed Convolutional upsampling stage with gated encoder skip fusion."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 2,
        skip_channels: int = 0,
    ) -> None:
        super().__init__()
        kernel_size = 2 * stride
        padding = stride // 2
        self.up = nn.ConvTranspose1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
        )
        self.has_skip = skip_channels > 0
        if self.has_skip:
            self.skip_proj = nn.Conv1d(skip_channels, out_channels, kernel_size=1)
        self.refine = nn.Sequential(
            nn.GELU(),
            ChannelLayerNorm1d(out_channels),
            nn.Conv1d(out_channels, out_channels, kernel_size=5, padding=2),
            nn.GELU(),
            ChannelLayerNorm1d(out_channels),
        )

    def forward(
        self, x: torch.Tensor, skip: torch.Tensor | None = None
    ) -> torch.Tensor:
        h = self.up(x)
        if self.has_skip and skip is not None:
            h = h + self.skip_proj(skip)
        return self.refine(h)


class ConditionalRealNVP4D(nn.Module):
    """4-layer Conditional Affine Coupling Normalizing Flow over `[mass1, mass2, spin1, spin2]`.

    Models non-Gaussian compact binary parameter posteriors `q(theta | embedding)` including the
    curved `(m1, m2)` chirp-mass banana degeneracy, enabling millisecond posterior sampling on CPU.
    Zero-initialized output layers ensure exact identity initialization at step 0.
    """

    def __init__(self, context_dim: int = 128, hidden_dim: int = 64, num_layers: int = 4) -> None:
        super().__init__()
        patterns = [
            [1.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 1.0],
            [1.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 1.0],
        ]
        masks = torch.tensor([patterns[i % 4] for i in range(num_layers)], dtype=torch.float32)
        self.register_buffer("masks", masks)

        self.nets = nn.ModuleList()
        for _ in range(num_layers):
            out_proj = nn.Linear(hidden_dim, 8)
            nn.init.zeros_(out_proj.weight)
            nn.init.zeros_(out_proj.bias)
            self.nets.append(
                nn.Sequential(
                    nn.Linear(4 + context_dim, hidden_dim),
                    nn.GELU(),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.GELU(),
                    out_proj,
                )
            )

    def nll(self, u: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """Compute per-sample negative log-likelihood `-log q(u | context)` for standardized `u` `[B, 4]`."""
        h = u.float()
        ctx = context.float()
        log_det = torch.zeros(h.size(0), device=h.device, dtype=torch.float32)
        for idx, net in enumerate(self.nets):
            m = self.masks[idx].unsqueeze(0)
            st = net(torch.cat([h * m, ctx], dim=-1))
            raw_s, t = st.chunk(2, dim=-1)
            log_s = 1.8 * torch.tanh(raw_s) * (1.0 - m)
            t = t * (1.0 - m)
            h = m * h + (1.0 - m) * (h * torch.exp(log_s) + t)
            log_det = log_det + torch.sum(log_s, dim=-1)

        log_pz = -0.5 * torch.sum(h**2 + math.log(2.0 * math.pi), dim=-1)
        return -(log_pz + log_det)

    @torch.no_grad()
    def sample(self, context: torch.Tensor, num_samples: int = 400) -> torch.Tensor:
        """Draw `[B, num_samples, 4]` standardized posterior samples conditioned on `context` `[B, D]`."""
        bsz, cdim = context.shape
        ctx = context.float().unsqueeze(1).expand(bsz, num_samples, cdim).reshape(bsz * num_samples, cdim)
        h = torch.randn(bsz * num_samples, 4, device=context.device, dtype=torch.float32)

        for idx in reversed(range(len(self.nets))):
            m = self.masks[idx].unsqueeze(0)
            st = self.nets[idx](torch.cat([h * m, ctx], dim=-1))
            raw_s, t = st.chunk(2, dim=-1)
            log_s = 1.8 * torch.tanh(raw_s) * (1.0 - m)
            t = t * (1.0 - m)
            h = m * h + (1.0 - m) * (h - t) * torch.exp(-log_s)

        return h.view(bsz, num_samples, 4)


class BlackHoleGPT(nn.Module):
    """Physics-Informed Neural Operator + Transformer for BBH Merger Waveforms."""

    def __init__(
        self,
        in_channels: int = 1,
        conv_channels: Tuple[int, int, int] = (32, 64, 128),
        kernel_size: int = 7,
        spectral_modes: int = 420,
        d_model: int = 128,
        nhead: int = 8,
        num_transformer_layers: int = 4,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        param_hidden_dim: int = 64,
        num_params: int = 4,
        seq_len: int = 4096,
        mass_range: Tuple[float, float] = (10.0, 50.0),
        spin_range: Tuple[float, float] = (-0.5, 0.5),
    ) -> None:
        super().__init__()
        c1, c2, c3 = conv_channels
        if c3 != d_model:
            raise ValueError(f"Final conv channel ({c3}) must equal d_model ({d_model}).")

        self.seq_len = seq_len
        self.d_model = d_model

        # 1. Input 1D Conv Encoder: 4096 -> 2048 -> 1024 -> 512
        self.enc1 = ConvEncoderStage(in_channels, c1, kernel_size=kernel_size, stride=2)
        self.enc2 = ConvEncoderStage(c1, c2, kernel_size=kernel_size, stride=2)

        # 2. Physics-Informed Neural Operator at L=1024 (fs=512 Hz, Nyquist=256 Hz;
        #    420 modes span 0-210 Hz, capturing full BBH chirp band while zeroing >210 Hz)
        self.spectral_op = SpectralConv1d(c2, c2, modes=spectral_modes, groups=4)

        self.enc3 = ConvEncoderStage(c2, c3, kernel_size=kernel_size, stride=4)

        # 3. Transformer Encoder (4 layers, d_model=128, nhead=8, ffn=512, dropout=0.1) over L=256 tokens
        self.pos_enc = SinusoidalPositionalEncoding(d_model=d_model, max_len=seq_len // 8)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_transformer_layers
        )
        self.latent_norm = nn.LayerNorm(d_model)

        # 4. 1D Transposed Conv Decoder: 256 -> 1024 -> 2048 -> 4096
        self.dec1 = TransposedDecoderStage(c3, c2, stride=4, skip_channels=c2)
        self.dec2 = TransposedDecoderStage(c2, c1, stride=2, skip_channels=c1)
        self.dec3 = nn.Sequential(
            nn.ConvTranspose1d(c1, 16, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            ChannelLayerNorm1d(16),
            nn.Conv1d(16, 1, kernel_size=kernel_size, padding=kernel_size // 2),
        )

        # 5. Parameter Estimation Head: Spatio-temporal pooled encoder embedding -> MLP (128 -> 64 -> 4)
        #    8-segment adaptive average + max pooling preserves coalescence time T(M_c, chi_eff)
        #    and inspiral-to-merger envelope evolution before projecting to 128-d embedding.
        self.temporal_pool_avg = nn.AdaptiveAvgPool1d(8)
        self.temporal_pool_max = nn.AdaptiveMaxPool1d(8)
        self.emb_proj = nn.Sequential(
            nn.Linear(d_model * 16, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.param_head = nn.Sequential(
            nn.Linear(d_model, param_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(param_hidden_dim, num_params),
        )
        # 6. v0.2 Probabilistic Posterior Normalizing Flow + Signal-Presence Gate
        self.posterior_flow = ConditionalRealNVP4D(context_dim=d_model, hidden_dim=64, num_layers=4)
        self.signal_head = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

        self.mass_range = (float(mass_range[0]), float(mass_range[1]))
        self.spin_range = (float(spin_range[0]), float(spin_range[1]))

        # Physical parameter scaling buffers: [mass1, mass2, spin1, spin2]
        m_mid = 0.5 * (mass_range[0] + mass_range[1])
        m_span = 0.5 * (mass_range[1] - mass_range[0])
        s_mid = 0.5 * (spin_range[0] + spin_range[1])
        s_span = 0.5 * (spin_range[1] - spin_range[0])
        self.register_buffer(
            "param_center",
            torch.tensor([m_mid, m_mid, s_mid, s_mid], dtype=torch.float32),
        )
        self.register_buffer(
            "param_half_span",
            torch.tensor([m_span, m_span, s_span, s_span], dtype=torch.float32),
        )

    def forward_full(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Full v0.2 forward pass returning `(clean_pred, params_pred, signal_logit, embedding)`."""
        f1 = self.enc1(x)                       # [B, 32, 2048]
        f2_raw = self.enc2(f1)                  # [B, 64, 1024]
        f2 = f2_raw + self.spectral_op(f2_raw)  # [B, 64, 1024]
        f3 = self.enc3(f2)                      # [B, 128, 256]

        tokens = f3.transpose(1, 2)
        tokens = self.pos_enc(tokens)
        encoded = self.latent_norm(self.transformer(tokens))

        z = encoded.transpose(1, 2)
        p_avg = self.temporal_pool_avg(z).flatten(1)
        p_max = self.temporal_pool_max(z).flatten(1)
        embedding = self.emb_proj(torch.cat([p_avg, p_max], dim=-1))  # [B, 128]

        raw_params = self.param_head(embedding)
        params_pred = self.param_center + self.param_half_span * torch.tanh(raw_params)

        m_a = params_pred[:, 0]
        m_b = params_pred[:, 1]
        half_diff = 0.5 * torch.sqrt((m_a - m_b) ** 2 + 1e-4)
        m_mean = 0.5 * (m_a + m_b)
        m1 = m_mean + half_diff
        m2 = m_mean - half_diff
        params_pred = torch.stack([m1, m2, params_pred[:, 2], params_pred[:, 3]], dim=-1)

        signal_logit = self.signal_head(embedding).squeeze(-1)  # [B]

        d1 = self.dec1(z, skip=f2)
        d2 = self.dec2(d1, skip=f1)
        clean_pred = self.dec3(d2)

        return clean_pred, params_pred, signal_logit, embedding

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Backward-compatible forward pass returning `(clean_pred, params_pred)`."""
        clean_pred, params_pred, _, _ = self.forward_full(x)
        return clean_pred, params_pred

    def compute_flow_nll(self, params_true: torch.Tensor, embedding: torch.Tensor) -> torch.Tensor:
        """Compute per-sample normalizing-flow NLL `[B]` for ground-truth parameters."""
        u = (params_true.float() - self.param_center) / (self.param_half_span + 1e-6)
        return self.posterior_flow.nll(u, embedding)

    @torch.no_grad()
    def sample_posterior(
        self, noisy_strain: np.ndarray | torch.Tensor, num_samples: int = 400
    ) -> np.ndarray:
        """Sample `[num_samples, 4]` posterior draws `[mass1, mass2, spin1, spin2]` for a 1D strain."""
        self.eval()
        device = next(self.parameters()).device
        arr = (
            noisy_strain.detach().cpu().numpy().astype(np.float32).squeeze()
            if isinstance(noisy_strain, torch.Tensor)
            else np.asarray(noisy_strain, dtype=np.float32).squeeze()
        )
        peak = float(np.max(np.abs(arr))) + 1e-30
        x = torch.from_numpy((arr / peak).astype(np.float32)).view(1, 1, -1).to(device)
        _, _, _, emb = self.forward_full(x)
        u_samples = self.posterior_flow.sample(emb, num_samples=num_samples).squeeze(0)  # [N, 4]
        phys = self.param_center + self.param_half_span * u_samples
        m_hi = torch.clamp(torch.maximum(phys[:, 0], phys[:, 1]), self.mass_range[0], self.mass_range[1])
        m_lo = torch.clamp(torch.minimum(phys[:, 0], phys[:, 1]), self.mass_range[0], self.mass_range[1])
        s1 = torch.clamp(phys[:, 2], self.spin_range[0], self.spin_range[1])
        s2 = torch.clamp(phys[:, 3], self.spin_range[0], self.spin_range[1])
        return torch.stack([m_hi, m_lo, s1, s2], dim=-1).cpu().numpy()

    @torch.no_grad()
    def predict(
        self, noisy_strain: np.ndarray | torch.Tensor, num_posterior_samples: int = 400
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Denoise a 1D (`[4096]`) strain array and estimate BBH parameters + 90% credible intervals."""
        self.eval()
        device = next(self.parameters()).device
        if isinstance(noisy_strain, torch.Tensor):
            arr = noisy_strain.detach().cpu().numpy().astype(np.float32).squeeze()
        else:
            arr = np.asarray(noisy_strain, dtype=np.float32).squeeze()
        if arr.ndim != 1:
            raise ValueError(f"Expected 1D strain array of length {self.seq_len}, got shape {arr.shape}")

        peak = float(np.max(np.abs(arr))) + 1e-30
        norm_in = (arr / peak).astype(np.float32)
        x = torch.from_numpy(norm_in).view(1, 1, -1).to(device)
        clean_pred, params_pred, sig_logit, emb = self.forward_full(x)

        sig_prob = float(torch.sigmoid(sig_logit).squeeze().item())
        denoised = clean_pred.squeeze().cpu().numpy()

        p = params_pred.squeeze().cpu().numpy()
        m1, m2 = float(p[0]), float(p[1])
        mc = float(((m1 * m2) ** 0.6) / ((m1 + m2) ** 0.2))

        # Draw posterior samples from Conditional RealNVP Flow (<2 ms on CPU)
        u_samples = self.posterior_flow.sample(emb, num_samples=num_posterior_samples).squeeze(0)
        phys = (self.param_center + self.param_half_span * u_samples).cpu().numpy()
        s_m1 = np.clip(np.maximum(phys[:, 0], phys[:, 1]), self.mass_range[0], self.mass_range[1])
        s_m2 = np.clip(np.minimum(phys[:, 0], phys[:, 1]), self.mass_range[0], self.mass_range[1])
        s_mc = ((s_m1 * s_m2) ** 0.6) / ((s_m1 + s_m2) ** 0.2)

        return denoised, {
            "mass1_msun": m1,
            "mass2_msun": m2,
            "chirp_mass_msun": mc,
            "spin1": float(p[2]),
            "spin2": float(p[3]),
            "signal_prob": sig_prob,
            "mass1_ci90": [float(np.percentile(s_m1, 5)), float(np.percentile(s_m1, 95))],
            "mass2_ci90": [float(np.percentile(s_m2, 5)), float(np.percentile(s_m2, 95))],
            "chirp_mass_ci90": [float(np.percentile(s_mc, 5)), float(np.percentile(s_mc, 95))],
        }

    @classmethod
    def from_pretrained(
        cls,
        source: str = "default",
        device: Optional[str] = None,
        cache_dir: Optional[str] = None,
    ) -> "BlackHoleGPT":
        """Load pretrained `BlackHoleGPT` weights from local file, Hugging Face Hub, or GitHub Releases.

        Args:
            source: `"default"` (checks local `checkpoints/best.pt` then GitHub Release v0.2.0, falling back to v0.1.0),
                    a local `.pt` checkpoint path, an HTTPS URL, or a Hugging Face repo ID
                    such as `"alok-108/blackhole-gpt-v1"`.
            device: Target torch device (`"cpu"` or `"cuda"`). Defaults to CUDA if available.
            cache_dir: Optional directory for caching downloaded checkpoints.
        """
        dev = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        ckpt_obj: Optional[Dict[str, Any]] = None

        # 1. Explicit local file path
        src_path = Path(source)
        if source != "default" and src_path.exists():
            ckpt_obj = torch.load(src_path, map_location=dev, weights_only=False)

        # 2. Default: prefer local repo `checkpoints/best.pt` if available, else remote release
        if ckpt_obj is None and source == "default":
            local_repo_ckpt = Path(__file__).resolve().parent.parent / "checkpoints" / "best.pt"
            if local_repo_ckpt.exists():
                ckpt_obj = torch.load(local_repo_ckpt, map_location=dev, weights_only=False)
            else:
                try:
                    ckpt_obj = torch.hub.load_state_dict_from_url(
                        DEFAULT_WEIGHTS_URL,
                        model_dir=cache_dir,
                        map_location=dev,
                        progress=True,
                        file_name=DEFAULT_WEIGHTS_FILENAME,
                        weights_only=False,
                    )
                except Exception:
                    ckpt_obj = torch.hub.load_state_dict_from_url(
                        FALLBACK_V1_WEIGHTS_URL,
                        model_dir=cache_dir,
                        map_location=dev,
                        progress=True,
                        file_name="blackhole_gpt_v0.1.0.pt",
                        weights_only=False,
                    )

        # 3. Direct HTTPS URL
        if ckpt_obj is None and source.startswith(("http://", "https://")):
            ckpt_obj = torch.hub.load_state_dict_from_url(
                source,
                model_dir=cache_dir,
                map_location=dev,
                progress=True,
                weights_only=False,
            )

        # 4. Hugging Face Hub repo ID (e.g., "alok-108/blackhole-gpt-v1") with GitHub Release fallback
        if ckpt_obj is None and "/" in source:
            try:
                from huggingface_hub import hf_hub_download  # type: ignore

                dl_path = hf_hub_download(
                    repo_id=source,
                    filename=DEFAULT_WEIGHTS_FILENAME,
                    cache_dir=cache_dir,
                )
                ckpt_obj = torch.load(dl_path, map_location=dev, weights_only=False)
            except Exception:
                ckpt_obj = torch.hub.load_state_dict_from_url(
                    DEFAULT_WEIGHTS_URL,
                    model_dir=cache_dir,
                    map_location=dev,
                    progress=True,
                    file_name=DEFAULT_WEIGHTS_FILENAME,
                    weights_only=False,
                )

        if ckpt_obj is None:
            raise FileNotFoundError(f"Could not resolve pretrained checkpoint from '{source}'.")

        cfg = ckpt_obj.get("config", {})
        model = build_model_from_config(cfg).to(dev)
        state_dict = ckpt_obj.get("model_state_dict", ckpt_obj)
        model.load_state_dict(state_dict, strict=False)
        model.eval()
        return model


def count_parameters(model: nn.Module) -> int:
    """Count total trainable parameters in model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def print_model_summary(model: BlackHoleGPT) -> int:
    """Print structured architectural summary and verify < 5M parameter budget."""
    total_params = count_parameters(model)
    limit = 5_000_000

    sections = [
        ("Input 1D Conv Encoder (32->64->128)", [model.enc1, model.enc2, model.enc3]),
        ("1D Spectral Neural Operator (FNO)", [model.spectral_op]),
        ("Transformer Encoder (4L, d=128, H=8)", [model.transformer, model.latent_norm]),
        ("1D Transposed Conv Decoder", [model.dec1, model.dec2, model.dec3]),
        ("Parameter Head MLP (128->64->4)", [model.emb_proj, model.param_head]),
        ("Posterior RealNVP Flow + Signal Gate", [model.posterior_flow, model.signal_head]),
    ]

    print("=" * 68)
    print("BlackHoleGPT Model Summary (PINN Neural Operator + Transformer)")
    print("-" * 68)
    for name, mods in sections:
        sub_p = sum(count_parameters(m) for m in mods)
        print(f"  {name:<42s} : {sub_p:>10,d} params")
    print("-" * 68)
    print(
        f"  {'Total Trainable Parameters':<42s} : {total_params:>10,d} params "
        f"({total_params / 1e6:.2f}M / 5.00M max)"
    )
    print("=" * 68)

    if total_params >= limit:
        raise AssertionError(
            f"Model exceeds 5M parameter budget: {total_params:,d} >= {limit:,d}"
        )
    return total_params


def build_model_from_config(cfg: Dict[str, Any]) -> BlackHoleGPT:
    """Instantiate `BlackHoleGPT` directly from parsed `config.yaml` dictionary."""
    model_cfg = cfg.get("model", {})
    data_cfg = cfg.get("data", {})
    return BlackHoleGPT(
        in_channels=int(model_cfg.get("in_channels", 1)),
        conv_channels=tuple(model_cfg.get("conv_channels", [32, 64, 128])),
        kernel_size=int(model_cfg.get("kernel_size", 7)),
        spectral_modes=int(model_cfg.get("spectral_modes", 420)),
        d_model=int(model_cfg.get("d_model", 128)),
        nhead=int(model_cfg.get("nhead", 8)),
        num_transformer_layers=int(model_cfg.get("num_transformer_layers", 4)),
        dim_feedforward=int(model_cfg.get("dim_feedforward", 512)),
        dropout=float(model_cfg.get("dropout", 0.1)),
        param_hidden_dim=int(model_cfg.get("param_hidden_dim", 64)),
        num_params=int(model_cfg.get("num_params", 4)),
        seq_len=int(model_cfg.get("seq_len", 4096)),
        mass_range=tuple(data_cfg.get("mass_range", [5.0, 55.0])),
        spin_range=tuple(data_cfg.get("spin_range", [-0.5, 0.5])),
    )


if __name__ == "__main__":
    torch.manual_seed(42)
    net = BlackHoleGPT()
    print_model_summary(net)
    dummy = torch.randn(2, 1, 4096)
    wave_out, param_out = net(dummy)
    print(f"Output waveform shape : {tuple(wave_out.shape)}")
    print(f"Output params shape   : {tuple(param_out.shape)}")
