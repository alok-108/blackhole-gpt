# BlackHoleGPT: Physics-Informed Foundation Model for Black Hole Mergers

<p align="left">
  <a href="https://alok-108.github.io/blackhole-gpt/"><img src="https://img.shields.io/badge/Docs-Live_Website-0f766e?logo=readthedocs&logoColor=white" alt="Live Documentation" /></a>
  <a href="https://colab.research.google.com/github/alok-108/blackhole-gpt/blob/main/notebooks/02_train_colab.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab" /></a>
  <a href="https://github.com/alok-108/blackhole-gpt/actions/workflows/ci.yml"><img src="https://github.com/alok-108/blackhole-gpt/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="https://github.com/alok-108/blackhole-gpt/releases/tag/v0.2.0"><img src="https://img.shields.io/badge/Release-v0.2.0-7c3aed" alt="Release v0.2.0" /></a>
  <img src="https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/Params-2.23M_(%3C5M)-0369a1" alt="Parameters" />
  <img src="https://img.shields.io/badge/v0.2_real--noise_injections-overlap_0.66_to_0.92-059669" alt="v0.2 real-noise injection overlap" />
  <img src="https://img.shields.io/badge/v0.1_synthetic_test-overlap_0.9988-64748b" alt="v0.1 synthetic test overlap" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT" /></a>
</p>

**BlackHoleGPT** is a lightweight (`2.23M` parameters in v0.2, `2.17M` in v0.1; `< 5M` budget), reproducible research prototype that combines a **1D Fourier Neural Operator (FNO)**, a **4-Layer Transformer Encoder**, and a **Physics-Informed Wave-Equation Residual Loss** to jointly denoise Binary Black Hole (BBH) gravitational-wave strain and estimate compact binary source parameters (`mass1`, `mass2`, `spin1`, `spin2`) on a **free Google Colab T4 GPU** or a **standard laptop CPU**.

---

## 1. Problem Statement

Detecting and characterizing Binary Black Hole (BBH) mergers in Advanced LIGO/Virgo strain data poses two fundamental computational challenges:

1. **Extreme Low-Frequency & Broadband Detector Noise:** Gravitational-wave signals ($h \sim 10^{-21}$) are buried inside colored seismic, thermal, and quantum shot noise (`aLIGOZeroDetHighPower`), making direct time-domain waveform reconstruction ill-posed.
2. **Latency of Traditional Matched Filtering & Bayesian Inference:** Full Bayesian posterior sampling (MCMC / nested sampling over waveform templates) requires hours per trigger, whereas purely data-driven deep networks can produce unphysical high-frequency phase artifacts that violate General Relativistic wave evolution.

---

## 2. Proposed Solution: Hybrid Neural Operator + Transformer + Physics Loss

`BlackHoleGPT` addresses both challenges in a single forward pass (`~60 ms` on CPU, `< 5 ms` on a T4 GPU):

- **Nyquist-Preserving 1D Conv Encoder (`1 -> 32 -> 64 -> 128`, `kernel_size=7`):** Strided 1D convolutions (`4096 -> 2048 -> 1024 -> 512`) with `GELU` and channel-wise `LayerNorm` extract local wavepackets while keeping intermediate Nyquist frequencies above `256 Hz` so the entire `30–200 Hz` BBH chirp is represented without aliasing.
- **1D Spectral Neural Operator (`SpectralConv1d`):** Operates in Fourier space across the lowest `420` frequency modes (`0–210 Hz` at $\Delta f = 0.5\text{ Hz}$ on the `L = 1024` grid), acting as a learnable global harmonic filter over the physical BBH chirp band while zeroing out-of-band stochastic noise.
- **Transformer Encoder (`4 layers, d_model=128, nhead=8, dim_feedforward=512, dropout=0.1`):** Captures long-range phase coherence across inspiral, merger, and ringdown tokens.
- **Triple Output Heads (`v0.2.0`):**
  - **Waveform Decoder:** Multi-scale 1D Transposed Convolutions (`256 -> 1024 -> 2048 -> 4096`) with gated encoder skip connections reconstruct clean strain `[1, 4096]`.
  - **Parameter Head + 4-Layer Conditional RealNVP Normalizing Flow:** Spatio-temporal adaptive pooling + MLP (`128 -> 64 -> 4`) paired with a 4-layer affine coupling flow (`ConditionalRealNVP4D`) draws `400` posterior samples $q(m_1, m_2, \chi_1, \chi_2 \mid h)$ and `90%` credible intervals in `< 2 ms` on CPU.
  - **Signal-Presence Gate (`p_signal`):** Trained against `20%` pure-noise null windows (`clean = 0`) to lower output on signal-free windows (see the caveat in the real-data results).
- **Physics-Informed Composite Loss (`src/physics_loss.py`):**
  $$\mathcal{L}_{\text{total}} = 1.0\,\mathcal{L}_{\text{data}} + 0.1\,\mathcal{L}_{\text{physics}} + 0.5\,\mathcal{L}_{\text{param}}$$
  where $\mathcal{L}_{\text{physics}}$ enforces the dimensionless oscillatory inspiral wave equation
  $$\frac{1}{\omega_{\text{ref}}^2}\left(\frac{d^2 h}{dt^2} + \bigl(2\pi f_0(t)\bigr)^2 h(t)\right) = 0$$
  using differentiable `torch.gradient` second derivatives and instantaneous post-Newtonian chirp frequency $f_0(t)$ estimated from the binary mass and spin parameters.

---

## 3. Repository Structure

```text
blackhole-gpt/
├── data/
│   ├── .gitkeep                  # Keeps /data tracked in Git
│   └── download_gwosc.py         # Standalone real LIGO GW150914 downloader (GWOSC)
├── src/
│   ├── __init__.py
│   ├── data_gen.py               # PyCBC + analytical chirp fallback + LIGO noise + GWOSC fetch
│   ├── dataset.py                # HDF5 Dataset, [-1, 1] max norm, 80/10/10 split, augmentations
│   ├── model.py                  # Hybrid FNO + 1D Conv + Transformer + TransposedConv + MLP (<5M params)
│   ├── physics_loss.py           # Data MSE + Wave-Equation Physics Residual + Normalized Param MSE
│   ├── train.py                  # AdamW, CosineAnnealingLR, AMP (T4 GPU), early stopping, --mode fast
│   ├── evaluate.py               # Test MSE/MAE, SNR gain, Overlap/Match, Mass MAE + 3 diagnostic plots
│   └── inference.py              # Single-event denoising & parameter inference (GW150914 or synthetic)
├── notebooks/
│   ├── 01_data_exploration.ipynb # Exploratory analysis, PSD/spectrograms, parameter & SNR checks
│   └── 02_train_colab.ipynb      # 1-click runnable Google Colab Free (T4 GPU) training notebook
├── config.yaml                   # All data, model, physics-loss, and training hyperparameters
├── requirements.txt              # Open-source dependencies (cross-platform Linux/Colab/macOS/Windows)
└── README.md
```

---

## 4. Waveform Backends & Documented Analytical Fallback

1. **Primary Backend — PyCBC (`Linux / macOS / Google Colab`):**
   Uses modern, non-deprecated PyCBC APIs (`pycbc.waveform.get_td_waveform` with `SEOBNRv4_opt` / `IMRPhenomT` and `pycbc.psd.aLIGOZeroDetHighPower` + `pycbc.noise.noise_from_psd` + Gaussian floor).
2. **Cross-Platform Analytical Fallback (`Windows / Environments without LALSuite`):**
   Because `lalsuite`/`pycbc` wheels are not published for Windows, `src/data_gen.py` automatically falls back to a documented post-Newtonian chirp generator implementing:
   $$h(t) = A \left(1 - \frac{t}{T}\right)^{-1/4} \cos\bigl(2\pi f(t)\,t\bigr), \qquad 0 \le t \le T$$
   where instantaneous frequency rises smoothly from `30 Hz` to `~200 Hz` as a function of chirp mass $\mathcal{M}_c$, symmetric mass ratio $\eta$, and effective spin $\chi_{\text{eff}}$, followed by a phase-continuous Kerr quasi-normal mode (QNM) damped sinusoid for $t > T$, paired with an analytical `aLIGOZeroDetHighPower` PSD + Gaussian noise model.
3. **Real LIGO Data (`GW150914`):**
   `download_gw150914()` automatically fetches real Hanford (`H1`) strain around GPS `1126259462.422` from the Gravitational Wave Open Science Center (`https://gwosc.org/eventapi/html/`), whitens and bandpasses `[30, 350] Hz`, resamples to `2048 Hz` (`4096` samples), and falls back cleanly to synthetic data if offline.

---

## 5. Quickstart (Python Package, CLI & Interactive Web App)

### Option A: `pip` Package + Automatic Remote Weights (`v0.1.0`)

```bash
# Install directly from GitHub Release wheel or PyPI
pip install git+https://github.com/alok-108/blackhole-gpt.git
# Optional extras: [viz], [ligo], [app], [dev]
```

```python
from blackhole_gpt import BlackHoleGPT, generate_fallback_chirp_waveform

# Uses local checkpoints/best.pt if present, else downloads the v0.2.0 release weights (v0.1.0 as fallback)
model = BlackHoleGPT.from_pretrained()

strain = generate_fallback_chirp_waveform(mass1=35.6, mass2=30.6, spin1=0.0, spin2=0.0, distance=410.0)
denoised, params = model.predict(strain)
print(params)  # {'mass1_msun': ..., 'mass2_msun': ..., 'chirp_mass_msun': ..., 'spin1': ..., 'spin2': ...}
```

**Terminal CLI (`bhgpt`) & Interactive Gradio App (`app.py`):**

```bash
bhgpt info
bhgpt denoise --event GW150914 --detector H1 --out gw150914_h1.png
bhgpt benchmark-real --out results

# Launch interactive 3-tab browser UI (Real GWOSC H1+L1 Explorer + BBH Simulator + File Upload)
pip install -e ".[app]"
python app.py
```

### Option B: Laptop CPU Training Verification (~1 Minute)

```bash
# 1. Create and activate virtual environment
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

# 2. Install open-source dependencies
pip install -r requirements.txt

# 3. Generate 100 synthetic BBH waveforms + fetch real GW150914 strain
python src/data_gen.py --num_samples 100 --fast

# 4. Run 2-epoch fast CPU training
python src/train.py --mode fast

# 5. Evaluate test metrics & generate plots in /results/
python src/evaluate.py

# 6. Run single-event inference (uses real GW150914 if downloaded)
python src/inference.py
```

### Option C: Google Colab Free Tier (T4 GPU — Full Training)

1. Open `notebooks/02_train_colab.ipynb` in Google Colab.
2. Set `Runtime -> Change runtime type -> T4 GPU`.
3. Click `Runtime -> Run all` (installs `requirements.txt` including `pycbc`, generates `1,000` BBH waveforms, trains for `30` epochs with `torch.amp` mixed precision, and renders all evaluation figures inline).

Or via CLI on any GPU machine:
```bash
python src/data_gen.py --num_samples 1000
python src/train.py --mode full
python src/evaluate.py
```

---

## 6. Results Summary

| Run Configuration | Samples | Epochs | Params | Test MSE | Test MAE | SNR (Noisy → Denoised) | Overlap / Match (Target `> 0.90`) | $m_1$ / $m_2$ MAE ($M_\odot$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Laptop CPU (`--mode fast`, verified)** | 100 | 2 | 2.17M | `0.0132` | `0.0792` | `3.33 dB → 10.13 dB (+6.80 dB)` | **`0.9537`** (`PASS`) | `8.05 / 5.94` |
| **Full v0.1 Run (fixed $\phi_0=0$ chirp)** | 1,000 | 30 | 2.17M | **`0.000326`** | **`0.0132`** | **`3.20 dB → 26.69 dB (+23.49 dB)`** | **`0.9988`** (`PASS`) | `6.80 / 6.85` |
| **Real-LIGO Calibrated v0.2 (GR $\tau^{-3/8}$, random $\phi_0$, 20% null + RealNVP Flow)** | 500 | +18 | 2.23M | **`0.001334`** | **`0.0196`** | **`-1.85 dB → 11.85 dB (+13.69 dB)`** | **`0.9629`** (`PASS`) | `10.48 / 8.95` *(+ 90% Flow CI)* |

**How to read these numbers.**
- `0.9988` is the **v0.1** checkpoint on `100` held-out waveforms (of `1,000` generated) from the same analytic chirp generator used in training. The metric is a zero-lag normalised inner product (no PSD weighting, no time or phase maximisation; PyCBC not installed), and the noisy input already scores `0.8095`. It is not a real-data result.
- Re-checked on 3 Dec 2026 (Windows, analytic backend): the dataset regenerated from commit `61bfdcc` is identical, and both the local checkpoint and the public `v0.1.0` release weights give `0.9988`. Training was not re-run.
- The current **v0.2** checkpoint is trained on a different waveform family and scores `0.708` on that v0.1 test set. Its own `0.9629` is on `50` held-out samples of the v0.2 set (`python src/evaluate.py --data_path data/bbh_v2.h5`).
- The v0.2 **parameter head is not yet informative**: validation mass MAE stays near `10.35 M_sun` across logged epochs and real events receive nearly the same chirp mass.

Diagnostic plots below are from the committed **v0.2** run:

### Waveform Reconstruction & Merger Residual (v0.2)
![Waveform Reconstruction Overlay](results/waveform_overlay.png)

### Physics-Informed Training & Validation Convergence
![Physics-Informed Loss Curve](results/loss_curve.png)

### Component Mass Estimation ($m_1, m_2$) — Point-Estimate Degeneracy Baseline
![Component Mass Scatter](results/mass_scatter.png)

---

### 6.2 Real-World LIGO GWTC-1 Multi-Event & `H1–L1` Coincidence Validation (`python src/eval_real_gwtc.py`)

Beyond synthetic benchmarks, `BlackHoleGPT v0.2.0` (calibrated on General Relativistic Peters–Mathews $\tau^{-3/8}$ chirps across `[5, 55] M_sun`, random coalescence phase $\phi_0 \in [0, 2\pi)$, and `20%` pure-noise null windows — **zero-shot with no real LIGO strain in training**) is evaluated across **5 confirmed LIGO-Virgo GWTC-1 detections** (`10` Hanford `H1` + Livingston `L1` HDF5 files), **40 arbitrary-phase injections into real non-Gaussian off-source LIGO noise**, and an **off-source background null audit**:

| Real GWOSC Event | Published $\mathcal{M}_c$ ($M_\odot$) | Raw Whitened `H1–L1` Merger Corr | **`v0.2` Denoised `H1–L1` Merger Corr** | Inferred `H1–L1` Lag | `v0.2` 90% RealNVP Flow CI ($M_\odot$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`GW150914`** (`35.6 + 30.6`) | `28.6` | `0.680` | **`0.755`** *(2s: `0.22 → 0.55`)* | **`+7.3 ms`** *(LVK: `+6.9 ms`, inv. `-1`)* | `[9.7, 36.4]` *(pt: `24.4`)* |
| **`GW170814`** (`30.6 + 25.2`) | `24.1` | `0.408` | **`0.759`** *(2s: `0.12 → 0.63`)* | **`+7.8 ms`** *(LVK: `~+8.0 ms`, inv. `-1`)* | `[10.5, 36.4]` *(pt: `24.4`)* |
| **`GW170608`** (`11.0 + 7.6`) | `7.9` | `0.246` | **`0.429`** *(2s: `0.10 → 0.15`)* | **`-6.3 ms`** *(inv. `-1`)* | `[9.3, 39.5]` |
| **`GW170104`** (`30.8 + 20.0`) | `21.4` | `0.492` | `0.230` | **`-2.9 ms`** *(LVK: `~-3.0 ms`, inv. `-1`)* | `[9.7, 38.9]` *(pt: `25.8`)* |
| **`GW151226`** (`13.7 + 7.7`) | `8.9` | `0.236` | `0.172` | `-10.2 ms` | `[10.5, 37.0]` |

- **Inter-Detector Coherence Boost Above Raw Whitened LIGO Strain:** Independent single-detector denoising raises mean `H1–L1` merger cross-correlation across the 5 GWTC-1 detections from **`0.4126 → 0.4691`**, reaching **`0.755` on `GW150914`** and **`0.759` on `GW170814`** (`5.2x` increase over the full 2.0s window: `0.120 → 0.628`) while zeroing out pre-merger and post-ringdown detector noise. Merger correlation rises for `GW150914`, `GW170814` and `GW170608` and falls for `GW170104` and `GW151226`.
- **Lower Output on Noise:** Off-source real LIGO background output RMS drops from `0.237` (`v0.1`) to **`0.043` (`v0.2`)** (`0.026` on held-out synthetic null windows). On-source output RMS dropped similarly (`0.220` to `0.047`), so v0.2 is quieter overall; the normalised output barely separates signal from noise (mean signal probability `0.72` on-source, `0.62` off-source).
- **Arbitrary-Phase Injections in Real Non-Gaussian LIGO Noise (`N = 40`):** Mean waveform overlap improves from **`0.6590 → 0.9202`** (`0.9445` at SNR `22–32`, **`+7.72 dB`** SNR gain).

![Real LIGO GWTC-1 Multi-Event Benchmark](results/real_ligo_benchmark.png)

---

## 7. Future Work

- **Multi-Detector Coherent Network (`H1 + L1 + V1`):** Expand input channels to `3` to jointly infer sky localization $(\alpha, \delta)$, luminosity distance $D_L$, and orbital inclination $\iota$.
- **Higher-Order Post-Newtonian & Ringdown PDE Residuals:** Incorporate 2.5PN radiation-reaction phase evolution during inspiral and damped harmonic oscillator QNM constraints ($\ddot{h} + \frac{2}{\tau}\dot{h} + (\omega_{\text{QNM}}^2 + \tau^{-2})h = 0$) post-merger.
- **Normalizing Flow / Diffusion Posterior Head:** Replace point-estimate MLP output with a conditional flow matching head to produce calibrated Bayesian credible intervals $p(m_1, m_2, \chi_1, \chi_2 \mid d)$ in milliseconds.

---

## 8. Citation

```bibtex
@software{pandey2026blackholegpt,
  title        = {BlackHoleGPT: A Physics-Informed Neural Operator and Transformer Foundation Prototype for Binary Black Hole Mergers},
  author       = {Pandey, Alok},
  year         = {2026},
  affiliation  = {Indian Institute of Technology Patna},
  note         = {Open-source PyTorch & PyCBC research prototype for Colab Free Tier and CPU (ORCID: 0009-0007-7867-5939)},
  url          = {https://github.com/alok-108/blackhole-gpt}
}
```
