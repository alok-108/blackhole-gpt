"""Standalone helper script in /data to download real GW150914 strain from GWOSC.

Delegates to `src.data_gen.download_gw150914` so both `python data/download_gwosc.py`
and `python src/data_gen.py --download_real` use the exact same verified pipeline,
with automatic graceful fallback if offline or GWOSC is unreachable.
"""

import argparse
import os
import sys

# Ensure project root is importable when executed as `python data/download_gwosc.py`
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.data_gen import download_gw150914, set_seed  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download real LIGO Hanford (H1) strain data for GW150914 from GWOSC."
    )
    parser.add_argument(
        "--output",
        type=str,
        default=os.path.join(PROJECT_ROOT, "data", "gw150914_real.h5"),
        help="Destination HDF5 path for processed GW150914 2-second 2048 Hz strain.",
    )
    parser.add_argument(
        "--detector",
        type=str,
        default="H1",
        choices=["H1", "L1"],
        help="LIGO interferometer detector ('H1' or 'L1').",
    )
    args = parser.parse_args()

    set_seed(42)
    success = download_gw150914(output_path=args.output, detector=args.detector)
    if success:
        print(f"[SUCCESS] GW150914 ({args.detector}) saved to: {args.output}")
    else:
        print(
            "[FALLBACK] Real GWOSC download unavailable in current network/environment. "
            "Synthetic BBH data generation (`python src/data_gen.py`) remains fully operational."
        )


if __name__ == "__main__":
    main()
