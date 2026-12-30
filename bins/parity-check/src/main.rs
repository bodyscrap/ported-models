use std::{env, path::PathBuf};

use anyhow::{Context, bail, ensure};
use burn::{
    prelude::*,
    tensor::{Device, TensorData},
};
use ndarray::{Array1, Array3};
use ndarray_npy::{read_npy, write_npy};
use resnet50::ResNet50;
use walkdir::WalkDir;

struct Options {
    input_dir: PathBuf,
    output_dir: PathBuf,
    weights: PathBuf,
}

fn main() -> anyhow::Result<()> {
    let options = parse_args()?;
    if !options.input_dir.is_dir() {
        bail!(
            "Input directory does not exist: {}",
            options.input_dir.display()
        );
    }

    let mut tensor_paths = WalkDir::new(&options.input_dir)
        .into_iter()
        .filter_map(Result::ok)
        .filter(|entry| {
            entry.file_type().is_file()
                && entry
                    .path()
                    .extension()
                    .is_some_and(|extension| extension == "npy")
        })
        .map(|entry| entry.into_path())
        .collect::<Vec<_>>();
    tensor_paths.sort();
    if tensor_paths.is_empty() {
        bail!(
            "No normalized .npy tensors found in: {}",
            options.input_dir.display()
        );
    }

    let device = Device::default();
    let model = ResNet50::from_safetensors(&options.weights, &device)?;
    let resolution = options
        .input_dir
        .file_name()
        .context("input directory must include a resolution folder name")?;
    let output_dir = options.output_dir.join(resolution);

    for tensor_path in tensor_paths {
        let relative_path = tensor_path
            .strip_prefix(&options.input_dir)
            .context("tensor path is outside the input directory")?;
        let output_path = output_dir.join(relative_path);
        if let Some(parent) = output_path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("failed to create {}", parent.display()))?;
        }

        let input = load_normalized_tensor(&tensor_path, &device)?;
        let features = model
            .forward_features(input)
            .into_data()
            .try_to_vec::<f32>()?;
        write_npy(&output_path, &Array1::from_vec(features))
            .with_context(|| format!("failed to write {}", output_path.display()))?;
        println!("{} -> {}", tensor_path.display(), output_path.display());
    }

    Ok(())
}

fn parse_args() -> anyhow::Result<Options> {
    let project_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut options = Options {
        input_dir: project_root.join("normalized_image/224x224"),
        output_dir: project_root.join("output/burn/resnet50"),
        weights: project_root.join("original_model_info/resnet50/weights.safetensors"),
    };
    let mut args = env::args().skip(1);
    while let Some(argument) = args.next() {
        let value = args
            .next()
            .with_context(|| format!("missing value for {argument}"))?;
        match argument.as_str() {
            "--input-dir" => options.input_dir = PathBuf::from(value),
            "--output-dir" => options.output_dir = PathBuf::from(value),
            "--weights" => options.weights = PathBuf::from(value),
            _ => bail!("Unknown argument: {argument}"),
        }
    }
    Ok(options)
}

fn load_normalized_tensor(path: &std::path::Path, device: &Device) -> anyhow::Result<Tensor<4>> {
    let image: Array3<f32> = read_npy(path)
        .with_context(|| format!("failed to read normalized tensor {}", path.display()))?;
    ensure!(
        image.ndim() == 3 && image.shape()[0] == 3 && image.shape()[1] > 0 && image.shape()[2] > 0,
        "expected normalized tensor shape [3, height, width], got {:?}: {}",
        image.shape(),
        path.display()
    );
    let height = image.shape()[1];
    let width = image.shape()[2];
    Ok(Tensor::from_data(
        TensorData::new(
            image.iter().copied().collect::<Vec<_>>(),
            [1, 3, height, width],
        ),
        device,
    ))
}
