from __future__ import annotations

import argparse
from pathlib import Path

from safetensors.torch import save_file
from torchvision import models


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
        description="Export a torchvision ResNet architecture and pretrained weights."
    )
    parser.add_argument("--model", choices=MODEL_NAMES, default="resnet50")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=script_dir.parent / "original_model_info",
        help="Root directory for exported model files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    weights = models.get_model_weights(args.model).DEFAULT
    model = models.get_model(args.model, weights=weights)
    model.eval()

    output_dir = args.output_dir / args.model
    output_dir.mkdir(parents=True, exist_ok=True)
    weights_path = output_dir / "weights.safetensors"
    architecture_path = output_dir / "architecture.txt"

    state_dict = {
        name: tensor.detach().cpu().contiguous()
        for name, tensor in model.state_dict().items()
    }
    save_file(
        state_dict,
        str(weights_path),
        metadata={"model": args.model, "weights": weights.name},
    )

    with architecture_path.open("w", encoding="utf-8") as architecture_file:
        architecture_file.write(f"Model: {args.model}\n")
        architecture_file.write(f"Weights: {weights.name}\n\n")
        architecture_file.write("PyTorch module structure:\n")
        architecture_file.write(f"{model}\n\n")
        architecture_file.write("State-dict tensors:\n")
        for name, tensor in state_dict.items():
            architecture_file.write(
                f"{name}: shape={tuple(tensor.shape)}, dtype={tensor.dtype}\n"
            )

    print(f"Architecture: {architecture_path}")
    print(f"Weights: {weights_path}")


if __name__ == "__main__":
    main()
