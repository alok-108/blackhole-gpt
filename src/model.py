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
from typing import Any, Dict, Tuple

import torch
import torch.nn as nn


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

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            x: Noisy input strain tensor of shape `[B, 1, 4096]`.

        Returns:
            clean_pred: Reconstructed clean waveform of shape `[B, 1, 4096]`.
            params_pred: Predicted `[mass1, mass2, spin1, spin2]` of shape `[B, 4]`.
        """
        # Conv + Spectral Neural Operator Encoder
        f1 = self.enc1(x)                       # [B, 32, 2048]
        f2_raw = self.enc2(f1)                  # [B, 64, 1024]
        f2 = f2_raw + self.spectral_op(f2_raw)  # [B, 64, 1024] (band-filtered FNO)
        f3 = self.enc3(f2)                      # [B, 128, 512]

        # Transformer Global Context
        tokens = f3.transpose(1, 2)             # [B, 512, 128]
        tokens = self.pos_enc(tokens)
        encoded = self.latent_norm(self.transformer(tokens))  # [B, 512, 128]

        # Parameter Head (8-bin temporal avg + max pooling -> 128-d embedding -> MLP 128->64->4)
        z = encoded.transpose(1, 2)             # [B, 128, 512]
        p_avg = self.temporal_pool_avg(z).flatten(1)  # [B, 1024]
        p_max = self.temporal_pool_max(z).flatten(1)  # [B, 1024]
        embedding = self.emb_proj(torch.cat([p_avg, p_max], dim=-1))  # [B, 128]

        raw_params = self.param_head(embedding)                       # [B, 4]
        params_pred = self.param_center + self.param_half_span * torch.tanh(raw_params)

        # Enforce physical ordering mass1 >= mass2 smoothly
        m_a = params_pred[:, 0]
        m_b = params_pred[:, 1]
        half_diff = 0.5 * torch.sqrt((m_a - m_b) ** 2 + 1e-4)
        m_mean = 0.5 * (m_a + m_b)
        m1 = m_mean + half_diff
        m2 = m_mean - half_diff
        params_pred = torch.stack([m1, m2, params_pred[:, 2], params_pred[:, 3]], dim=-1)

        # Transposed Conv Waveform Decoder
        d1 = self.dec1(z, skip=f2)              # [B, 64, 1024]
        d2 = self.dec2(d1, skip=f1)             # [B, 32, 2048]
        clean_pred = self.dec3(d2)              # [B, 1, 4096]

        return clean_pred, params_pred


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
        mass_range=tuple(data_cfg.get("mass_range", [10.0, 50.0])),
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
