"""Safe PyPI uploader (`scripts/publish_pypi.py`) reading `PYPI_API_TOKEN` from `~/.env`.

Builds `dist/` if missing, runs `twine check`, and uploads to PyPI (`pypi.org/p/blackhole-gpt`)
without exposing the API token on command-line arguments or terminal history.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_pypi_token() -> str | None:
    if os.environ.get("PYPI_API_TOKEN"):
        return os.environ["PYPI_API_TOKEN"].strip()
    for candidate in (Path.home() / ".env", PROJECT_ROOT / ".env"):
        if candidate.exists():
            for line in candidate.read_text(encoding="utf-8", errors="ignore").splitlines():
                s = line.strip()
                if s.startswith("PYPI_API_TOKEN="):
                    return s.split("=", 1)[1].strip().strip('"').strip("'")
    return None


def main() -> None:
    token = _load_pypi_token()
    if not token:
        raise SystemExit(
            "PYPI_API_TOKEN not found in ~/.env or environment. Add it first, then re-run."
        )

    dist_dir = PROJECT_ROOT / "dist"
    wheels = list(dist_dir.glob("*.whl")) if dist_dir.exists() else []
    if not wheels:
        subprocess.run([sys.executable, "-m", "build"], cwd=PROJECT_ROOT, check=True)

    artifacts = [str(p) for p in sorted((PROJECT_ROOT / "dist").glob("*")) if p.is_file()]
    subprocess.run([sys.executable, "-m", "twine", "check", *artifacts], cwd=PROJECT_ROOT, check=True)

    env = os.environ.copy()
    env["TWINE_USERNAME"] = "__token__"
    env["TWINE_PASSWORD"] = token
    subprocess.run(
        [sys.executable, "-m", "twine", "upload", "--non-interactive", *artifacts],
        cwd=PROJECT_ROOT,
        env=env,
        check=True,
    )
    print("SUCCESS! Published `blackhole-gpt` to https://pypi.org/project/blackhole-gpt/")


if __name__ == "__main__":
    main()
