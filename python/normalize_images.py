from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


IMAGE_SIZE = (224, 224)
IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)


def parse_args() -> argparse.Namespace:
    project_dir = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Resize and normalize images into shared float32 NumPy tensors."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=project_dir / "test_images",
        help="Directory containing source images (searched recursively).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_dir / "normalized_image",
        help="Root directory for normalized tensors, grouped by resolution.",
    )
    parser.add_argument(
        "--size",
        type=int,
        nargs=2,
        metavar=("WIDTH", "HEIGHT"),
        default=IMAGE_SIZE,
        help="Output image size (default: 224 224).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input_dir.is_dir():
        raise SystemExit(f"Input directory does not exist: {args.input_dir}")

    image_paths = sorted(
        path
        for path in args.input_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not image_paths:
        raise SystemExit(f"No supported images found in: {args.input_dir}")

    width, height = args.size
    if width <= 0 or height <= 0:
        raise SystemExit("Image width and height must be positive")
    resolution_dir = args.output_dir / f"{width}x{height}"

    for image_path in image_paths:
        relative_path = image_path.relative_to(args.input_dir)
        output_path = resolution_dir / relative_path.parent / f"{relative_path.name}.npy"
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with Image.open(image_path) as image:
            image = image.convert("RGB").resize(
                (width, height), Image.Resampling.BILINEAR
            )
            pixels = np.asarray(image, dtype=np.float32) / np.float32(255.0)

        normalized = ((pixels - MEAN) / STD).transpose(2, 0, 1)
        np.save(output_path, np.ascontiguousarray(normalized, dtype=np.float32))
        print(f"{image_path} -> {output_path}")


if __name__ == "__main__":
    main()