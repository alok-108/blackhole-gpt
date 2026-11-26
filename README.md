# BlackHoleGPT: Physics-Informed Foundation Model for Black Hole Mergers

<p align="left">
  <a href="https://colab.research.google.com/github/alok-108/blackhole-gpt/blob/main/notebooks/02_train_colab.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab" /></a>
  <a href="https://github.com/alok-108/blackhole-gpt/actions/workflows/ci.yml"><img src="https://github.com/alok-108/blackhole-gpt/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="https://github.com/alok-108/blackhole-gpt/releases/tag/v0.1.0"><img src="https://img.shields.io/badge/Release-v0.1.0-7c3aed" alt="Release v0.1.0" /></a>
  <img src="https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/Params-2.17M_(%3C5M)-0369a1" alt="Parameters" />
  <img src="https://img.shields.io/badge/Overlap-0.9988_(%2B23.49_dB_SNR)-059669" alt="Overlap" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT" /></a>
</p>

**BlackHoleGPT** is a lightweight (`2.17M` parameters, `< 5M` v1 budget), reproducible research prototype that combines a **1D Fourier Neural Operator (FNO)**, a **4-Layer Transformer Encoder**, and a **Physics-Informed Wave-Equation Residual Loss** to jointly denoise Binary Black Hole (BBH) gravitational-wave strain and estimate compact binary source parameters (`mass1`, `mass2`, `spin1`, `spin2`) on a **free Google Colab T4 GPU** or a **standard laptop CPU**.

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
- **Dual Output Heads:**
  - **Waveform Decoder:** Multi-scale 1D Transposed Convolutions (`512 -> 1024 -> 2048 -> 4096`) with gated encoder skip connections reconstruct clean strain `[1, 4096]`.
  - **Parameter Head:** Spatio-temporal adaptive pooling + MLP (`128 -> 64 -> 4`) predicts `[mass1, mass2, spin1, spin2]` with smooth physical ordering ($m_1 \ge m_2$).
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

# Automatically downloads & caches the 8.7 MB v0.1.0 checkpoint from GitHub Releases / HF Hub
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
| **Full v1 Run (`--mode full`, verified)** | 1,000 | 30 | 2.17M | **`0.000326`** | **`0.0132`** | **`3.20 dB → 26.69 dB (+23.49 dB)`** | **`0.9988`** (`PASS`) | `6.80 / 6.85` |
| **Scaled v2 Benchmark (placeholder)** | 10,000 | 50 | < 5.00M | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |

Diagnostic plots saved automatically by `python src/evaluate.py` (30-epoch, 1,000-waveform benchmark):

### Waveform Reconstruction & Merger Residual (`Overlap = 0.9988`, `+23.49 dB` Mean SNR Gain)
![Waveform Reconstruction Overlay](results/waveform_overlay.png)

### Physics-Informed Training & Validation Convergence
![Physics-Informed Loss Curve](results/loss_curve.png)

### Component Mass Estimation ($m_1, m_2$) — Point-Estimate Degeneracy Baseline
![Component Mass Scatter](results/mass_scatter.png)

---

### 6.2 Real-World LIGO GWTC-1 Multi-Event & `H1–L1` Coincidence Validation (`python src/eval_real_gwtc.py`)

Beyond synthetic post-Newtonian benchmarks, `BlackHoleGPT` (`v0.1.0`, zero-shot without retraining on real strain) is evaluated across **5 confirmed LIGO-Virgo GWTC-1 Binary Black Hole detections** (`10` public 32-second HDF5 recordings across Hanford `H1` and Livingston `L1`, whitened via 4-second off-source Welch PSD estimates and bandpassed to `[35, 250] Hz`), **40 injections into real non-Gaussian off-source LIGO noise**, and an **off-source background null audit**:

| Real GWOSC Event | Regime (`[10, 50] M_sun` Prior) | Published $\mathcal{M}_c$ ($M_\odot$) | Predicted Network $\mathcal{M}_c$ ($M_\odot$) | Inferred `H1–L1` Light-Travel Lag |
| :--- | :---: | :---: | :---: | :---: |
| **`GW150914`** | In-Prior (`35.6 + 30.6`) | `28.6` | **`25.5`** (`err = 3.1`) | **`+7.3 ms`** *(LVK: `+6.9 ms`, inv. `-1`)* |
| **`GW170814`** | In-Prior (`30.6 + 25.2`) | `24.1` | **`26.4`** (`err = 2.3`) | **`+8.3 ms`** *(LVK: `~+8.0 ms`, inv. `-1`)* |
| **`GW170104`** | In-Prior (`30.8 + 20.0`) | `21.4` | **`22.4`** (`err = 1.0`) | **`-2.4 ms`** *(LVK: `~-3.0 ms`, inv. `-1`)* |
| **`GW151226`** | OOD Low-Mass (`13.7 + 7.7`) | `8.9` | `31.4` *(prior floor clamp)* | `+0.5 ms` |
| **`GW170608`** | OOD Low-Mass (`11.0 + 7.6`) | `7.9` | `27.4` *(prior floor clamp)* | `-11.2 ms` |

- **In-Prior Real LIGO Chirp Mass Accuracy:** `2.16 M_sun` network MAE across `GW150914`, `GW170814`, and `GW170104`, recovering physical causal `H1–L1` light-travel delays (`|Δt| ≤ 10 ms`) and relative Livingston polarity inversion (`-1`).
- **Injections in Real Non-Gaussian Off-Source LIGO Noise (`N = 40`):** Mean waveform overlap improves from **`0.8051 → 0.9113`** (`0.9645` in the high-SNR `22–32` regime; `+3.94 dB` scale-aligned SNR gain).
- **Documented Real-Data Failure Modes Driving `v0.2`:** (1) Binaries below the `10 M_sun` training prior (`GW151226`, `GW170608`) regress toward the training prior mean; (2) training `v0.1` exclusively on fixed coalescence phase ($\phi_0 = 0$) signal-present windows produces non-zero baseline output (`~0.23` normalized RMS) on pure off-source noise and mild `H1–L1` phase pulling (`0.68 → 0.53` on `GW150914`), directly motivating `v0.2` training with $\phi_0 \sim \mathcal{U}(0, 2\pi)$ phase randomization and `20%` real off-source background null windows.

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
