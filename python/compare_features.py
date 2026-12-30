from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    project_dir = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Compare matching Python and Burn feature vectors."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_dir / "output",
        help="Root containing python/<model> and burn/<model> feature directories.",
    )
    return parser.parse_args()


def feature_files(model_dir: Path) -> dict[Path, Path]:
    return {
        path.relative_to(model_dir): path
        for path in model_dir.rglob("*.npy")
        if path.is_file()
    }


def subdirectories(path: Path) -> set[str]:
    if not path.is_dir():
        return set()
    return {entry.name for entry in path.iterdir() if entry.is_dir()}


def compare_arrays(python_features: np.ndarray, burn_features: np.ndarray) -> tuple[float, ...]:
    if python_features.shape != burn_features.shape:
        raise ValueError(
            f"shape mismatch: Python {python_features.shape}, Burn {burn_features.shape}"
        )
    if not np.issubdtype(python_features.dtype, np.number) or not np.issubdtype(
        burn_features.dtype, np.number
    ):
        raise ValueError("features must contain numeric values")

    python_values = python_features.astype(np.float64, copy=False).ravel()
    burn_values = burn_features.astype(np.float64, copy=False).ravel()
    if not np.isfinite(python_values).all() or not np.isfinite(burn_values).all():
        raise ValueError("features contain non-finite values")

    difference = python_values - burn_values
    mean_absolute_error = float(np.mean(np.abs(difference)))
    root_mean_squared_error = float(np.sqrt(np.mean(np.square(difference))))
    max_absolute_error = float(np.max(np.abs(difference)))
    python_norm = float(np.linalg.norm(python_values))
    burn_norm = float(np.linalg.norm(burn_values))
    if python_norm == 0.0 or burn_norm == 0.0:
        cosine_similarity = 1.0 if python_norm == burn_norm else 0.0
    else:
        cosine_similarity = float(
            np.dot(python_values, burn_values) / (python_norm * burn_norm)
        )

    return (
        mean_absolute_error,
        root_mean_squared_error,
        max_absolute_error,
        cosine_similarity,
    )


def main() -> None:
    args = parse_args()
    python_root = args.output_dir / "python"
    burn_root = args.output_dir / "burn"
    python_models = (
        {path.name for path in python_root.iterdir() if path.is_dir()}
        if python_root.is_dir()
        else set()
    )
    burn_models = (
        {path.name for path in burn_root.iterdir() if path.is_dir()}
        if burn_root.is_dir()
        else set()
    )
    model_names = sorted(python_models | burn_models)
    if not model_names:
        print(f"No model directories found under {args.output_dir}")
        return

    for model_name in model_names:
        python_model_dir = python_root / model_name
        burn_model_dir = burn_root / model_name
        if not python_model_dir.is_dir() or not burn_model_dir.is_dir():
            print(f"SKIP {model_name}: model directory is missing from one output")
            continue

        python_resolutions = subdirectories(python_model_dir)
        burn_resolutions = subdirectories(burn_model_dir)
        resolution_names = sorted(python_resolutions | burn_resolutions)
        if not resolution_names:
            print(f"SKIP {model_name}: no resolution directories")
            continue

        for resolution in resolution_names:
            python_resolution_dir = python_model_dir / resolution
            burn_resolution_dir = burn_model_dir / resolution
            if not python_resolution_dir.is_dir() or not burn_resolution_dir.is_dir():
                print(f"SKIP {model_name}/{resolution}: resolution is missing from one output")
                continue

            python_files = feature_files(python_resolution_dir)
            burn_files = feature_files(burn_resolution_dir)
            matching_paths = sorted(python_files.keys() & burn_files.keys())
            if not matching_paths:
                print(f"SKIP {model_name}/{resolution}: no matching feature files")
                continue

            results: list[tuple[float, ...]] = []
            for relative_path in matching_paths:
                try:
                    python_features = np.load(python_files[relative_path], allow_pickle=False)
                    burn_features = np.load(burn_files[relative_path], allow_pickle=False)
                    metrics = compare_arrays(python_features, burn_features)
                except (OSError, ValueError) as error:
                    print(f"SKIP {model_name}/{resolution}/{relative_path}: {error}")
                    continue

                results.append(metrics)
                mae, rmse, max_error, cosine = metrics
                print(
                    f"{model_name}/{resolution}/{relative_path}: "
                    f"MAE={mae:.8g} RMSE={rmse:.8g} "
                    f"MaxAbs={max_error:.8g} CosSim={cosine:.8g}"
                )

            if not results:
                print(f"SKIP {model_name}/{resolution}: no valid matching feature files")
                continue

            values = np.asarray(results)
            print(
                f"{model_name}/{resolution} summary ({len(results)} matched files): "
                f"mean MAE={values[:, 0].mean():.8g}, "
                f"mean RMSE={values[:, 1].mean():.8g}, "
                f"max absolute error={values[:, 2].max():.8g}, "
                f"mean cosine similarity={values[:, 3].mean():.8g}"
            )


if __name__ == "__main__":
    main()