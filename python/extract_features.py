from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import models
from torchvision.models.feature_extraction import create_feature_extractor


MODEL_NAMES = (
    "resnet18",
    "resnet34",
    "resnet50",
    "resnet101",
    "resnet152",
    "resnext50_32x4d",
    "resnext101_32x8d",
    "resnext101_64x4d",
    "wide_resnet50_2",
    "wide_resnet101_2",
)
IMAGE_SIZE = (224, 224)
IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Extract pre-classifier feature vectors from images with a torchvision ResNet."
    )
    parser.add_argument("--model", choices=MODEL_NAMES, default="resnet50")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=script_dir.parent / "test_images",
        help="Directory containing input images (searched recursively).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=script_dir.parent / "output",
        help="Root directory for extracted feature files.",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Torch device, e.g. cpu or cuda.",
    )
    return parser.parse_args()


def preprocess_image(
    image_path: Path, mean: torch.Tensor, std: torch.Tensor
) -> torch.Tensor:
    with Image.open(image_path) as image:
        image = image.convert("RGB").resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
        pixels = np.asarray(image, dtype=np.float32) / 255.0

    tensor = torch.from_numpy(pixels).permute(2, 0, 1)
    return (tensor - mean) / std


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

    weights = models.get_model_weights(args.model).DEFAULT
    model = models.get_model(args.model, weights=weights)
    extractor = create_feature_extractor(model, return_nodes={"avgpool": "features"})
    extractor.eval().to(args.device)

    mean = torch.tensor(weights.transforms().mean, device=args.device).view(3, 1, 1)
    std = torch.tensor(weights.transforms().std, device=args.device).view(3, 1, 1)
    model_output_dir = args.output_dir / "python" / args.model

    with torch.inference_mode():
        for image_path in image_paths:
            relative_path = image_path.relative_to(args.input_dir)
            output_path = model_output_dir / relative_path.parent / f"{relative_path.name}.npy"
            output_path.parent.mkdir(parents=True, exist_ok=True)

            image_tensor = preprocess_image(image_path, mean, std).unsqueeze(0)
            features = extractor(image_tensor.to(args.device))["features"].flatten(1)
            np.save(output_path, features.squeeze(0).cpu().numpy())
            print(f"{image_path} -> {output_path}")


if __name__ == "__main__":
    main()
