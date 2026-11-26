"""One-command deployer for Hugging Face Model Hub + Free Hugging Face Spaces (`Gradio`).

Usage (reads `HF_TOKEN` from `~/.env` or environment automatically):
    python scripts/deploy_huggingface.py --username alok-108
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi, create_repo

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv_hf_token() -> str | None:
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"].strip()
    for env_candidate in (Path.home() / ".env", PROJECT_ROOT / ".env"):
        if env_candidate.exists():
            for line in env_candidate.read_text(encoding="utf-8", errors="ignore").splitlines():
                line_s = line.strip()
                if line_s.startswith("HF_TOKEN="):
                    return line_s.split("=", 1)[1].strip().strip('"').strip("'")
    return None


def deploy(username: str) -> None:
    token = _load_dotenv_hf_token()
    api = HfApi(token=token)

    model_repo = f"{username}/blackhole-gpt-v1"
    space_repo = f"{username}/BlackHoleGPT"

    # 1. Deploy Pretrained Model Checkpoint + Config to Hugging Face Model Hub
    ckpt_path = PROJECT_ROOT / "checkpoints" / "best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at {ckpt_path}")

    print(f"[1/2] Publishing pretrained weights to https://huggingface.co/{model_repo} ...")
    create_repo(repo_id=model_repo, repo_type="model", exist_ok=True, token=token)
    api.upload_file(
        path_or_fileobj=str(ckpt_path),
        path_in_repo="blackhole_gpt_v0.2.0.pt",
        repo_id=model_repo,
        repo_type="model",
    )
    api.upload_file(
        path_or_fileobj=str(PROJECT_ROOT / "config.yaml"),
        path_in_repo="config.yaml",
        repo_id=model_repo,
        repo_type="model",
    )
    model_card = f"""---
license: mit
library_name: pytorch
tags:
  - gravitational-waves
  - ligo
  - physics-informed-machine-learning
  - fourier-neural-operator
  - normalizing-flows
  - astrophysics
---

# BlackHoleGPT v0.2.0 — Physics-Informed Gravitational-Wave Neural Operator

Pretrained 2.2M-parameter 1D Fourier Neural Operator (`420` spectral modes, `0–210 Hz`) + 4-Layer Transformer + 4-Layer Conditional RealNVP Normalizing Flow (`5–55 M_sun`, arbitrary coalescence phase, `20%` null-window suppression).

## Quickstart (`pip install blackhole-gpt`)

```python
from blackhole_gpt import BlackHoleGPT

model = BlackHoleGPT.from_pretrained("{model_repo}")
denoised, params = model.predict(strain_4096)
```

- **GitHub Repository:** https://github.com/alok-108/blackhole-gpt
- **Live Interactive Demo:** https://huggingface.co/spaces/{space_repo}
"""
    api.upload_file(
        path_or_fileobj=model_card.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=model_repo,
        repo_type="model",
    )

    # 2. Deploy Free CPU Gradio Web App to Hugging Face Spaces
    print(f"[2/2] Publishing live Gradio Space to https://huggingface.co/spaces/{space_repo} ...")
    create_repo(
        repo_id=space_repo,
        repo_type="space",
        space_sdk="gradio",
        space_hardware="cpu-basic",
        exist_ok=True,
        token=token,
    )
    space_readme = f"""---
title: BlackHoleGPT
emoji: 🕳️
colorFrom: indigo
colorTo: rose
sdk: gradio
sdk_version: "5.20.0"
app_file: app.py
pinned: true
license: mit
short_description: Physics-Informed Neural Operator for LIGO Gravitational Waves
---

# BlackHoleGPT Live Gravitational-Wave Explorer

Interactive 2.17M-parameter 1D Fourier Neural Operator + Transformer for real LIGO/GWOSC gravitational-wave denoising (`H1 + L1` coincidence) and binary black hole parameter estimation.
"""
    api.upload_file(
        path_or_fileobj=space_readme.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=space_repo,
        repo_type="space",
    )
    space_reqs = (
        "--extra-index-url https://download.pytorch.org/whl/cpu\n"
        "torch>=2.1.0\n"
        "numpy>=1.24.0\n"
        "scipy>=1.10.0\n"
        "h5py>=3.8.0\n"
        "PyYAML>=6.0\n"
        "matplotlib>=3.7.0\n"
        "huggingface_hub>=0.20.0\n"
        "gwosc>=0.7.1\n"
    )
    api.upload_file(
        path_or_fileobj=space_reqs.encode("utf-8"),
        path_in_repo="requirements.txt",
        repo_id=space_repo,
        repo_type="space",
    )
    api.upload_file(
        path_or_fileobj=str(PROJECT_ROOT / "app.py"),
        path_in_repo="app.py",
        repo_id=space_repo,
        repo_type="space",
    )
    # Upload package folder as `blackhole_gpt/` inside the Space so `import blackhole_gpt` works directly
    for src_file in (PROJECT_ROOT / "src").glob("*"):
        if src_file.is_file() and src_file.suffix in (".py", ".yaml"):
            api.upload_file(
                path_or_fileobj=str(src_file),
                path_in_repo=f"blackhole_gpt/{src_file.name}",
                repo_id=space_repo,
                repo_type="space",
            )

    print("=" * 72)
    print(f"SUCCESS! Model Hub : https://huggingface.co/{model_repo}")
    print(f"SUCCESS! Live App  : https://huggingface.co/spaces/{space_repo}")
    print("=" * 72)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--username", type=str, default="alok-108")
    args = parser.parse_args()
    deploy(args.username)
