from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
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
def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Extract pre-classifier features from normalized tensors with torchvision ResNet."
    )
    parser.add_argument("--model", choices=MODEL_NAMES, default="resnet50")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=script_dir.parent / "normalized_image" / "224x224",
        help="Resolution-specific directory containing normalized .npy tensors.",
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


def main() -> None:
    args = parse_args()
    if not args.input_dir.is_dir():
        raise SystemExit(f"Input directory does not exist: {args.input_dir}")

    tensor_paths = sorted(
        path
        for path in args.input_dir.rglob("*")
        if path.is_file() and path.suffix.lower() == ".npy"
    )
    if not tensor_paths:
        raise SystemExit(f"No normalized .npy tensors found in: {args.input_dir}")

    weights = models.get_model_weights(args.model).DEFAULT
    model = models.get_model(args.model, weights=weights)
    extractor = create_feature_extractor(model, return_nodes={"avgpool": "features"})
    extractor.eval().to(args.device)

    resolution = args.input_dir.name
    model_output_dir = args.output_dir / "python" / args.model / resolution

    with torch.inference_mode():
        for tensor_path in tensor_paths:
            relative_path = tensor_path.relative_to(args.input_dir)
            output_path = model_output_dir / relative_path
            output_path.parent.mkdir(parents=True, exist_ok=True)

            image_array = np.load(tensor_path, allow_pickle=False)
            if (
                image_array.ndim != 3
                or image_array.shape[0] != 3
                or image_array.shape[1] == 0
                or image_array.shape[2] == 0
            ):
                raise ValueError(
                    f"Expected normalized tensor with shape (3, height, width), "
                    f"got {image_array.shape}: {tensor_path}"
                )
            if image_array.dtype != np.float32:
                raise ValueError(
                    f"Expected normalized tensor with dtype float32, "
                    f"got {image_array.dtype}: {tensor_path}"
                )
            image_tensor = torch.from_numpy(image_array).unsqueeze(0)
            features = extractor(image_tensor.to(args.device))["features"].flatten(1)
            np.save(output_path, features.squeeze(0).cpu().numpy())
            print(f"{tensor_path} -> {output_path}")


if __name__ == "__main__":
    main()
