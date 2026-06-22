from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from scipy_ct.detect import load_grayscale
from scipy_ct.lookup import apply_lookup_to_image


def main() -> None:
    parser = argparse.ArgumentParser(description="Fast application of a precomputed SciPy lookup table")
    parser.add_argument("input_tif")
    parser.add_argument("--lookup", default=str(ROOT / "results" / "scipy_reference_lookup.npz"))
    parser.add_argument("--out", default=str(ROOT / "results" / "corrected_from_lookup.tif"))
    args = parser.parse_args()

    corrected = apply_lookup_to_image(load_grayscale(args.input_tif), Path(args.lookup))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(corrected, mode="L").save(args.out)
    print(f"Corrected image written to {args.out}")


if __name__ == "__main__":
    main()
