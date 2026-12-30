use std::{env, path::PathBuf};

use anyhow::{Context, bail};
use burn::{prelude::*, tensor::{Device, TensorData}};
use image::{imageops::{FilterType, resize}, ImageReader};
use ndarray::Array1;
use ndarray_npy::write_npy;
use resnet50::ResNet50;
use walkdir::WalkDir;

const IMAGE_SIZE: u32 = 224;
const IMAGE_SUFFIXES: [&str; 7] = ["bmp", "jpeg", "jpg", "png", "tif", "tiff", "webp"];
const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];

struct Options {
    input_dir: PathBuf,
    output_dir: PathBuf,
    weights: PathBuf,
}

fn main() -> anyhow::Result<()> {
    let options = parse_args()?;
    if !options.input_dir.is_dir() {
        bail!("Input directory does not exist: {}", options.input_dir.display());
    }

    let mut image_paths = WalkDir::new(&options.input_dir)
        .into_iter()
        .filter_map(Result::ok)
        .filter(|entry| entry.file_type().is_file() && is_supported_image(entry.path()))
        .map(|entry| entry.into_path())
        .collect::<Vec<_>>();
    image_paths.sort();
    if image_paths.is_empty() {
        bail!("No supported images found in: {}", options.input_dir.display());
    }

    let device = Device::default();
    let model = ResNet50::from_safetensors(&options.weights, &device)?;

    for image_path in image_paths {
        let relative_path = image_path
            .strip_prefix(&options.input_dir)
            .context("image path is outside the input directory")?;
        let mut output_path = options.output_dir.join(relative_path);
        let original_name = output_path
            .file_name()
            .context("image path has no file name")?
            .to_os_string();
        let mut output_name = original_name;
        output_name.push(".npy");
        output_path.set_file_name(output_name);
        if let Some(parent) = output_path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("failed to create {}", parent.display()))?;
        }

        let input = load_image_tensor(&image_path, &device)?;
        let features = model
            .forward_features(input)
            .into_data()
            .try_to_vec::<f32>()?;
        write_npy(&output_path, &Array1::from_vec(features))
            .with_context(|| format!("failed to write {}", output_path.display()))?;
        println!("{} -> {}", image_path.display(), output_path.display());
    }

    Ok(())
}

fn parse_args() -> anyhow::Result<Options> {
    let project_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut options = Options {
        input_dir: project_root.join("test_images"),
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

fn is_supported_image(path: &std::path::Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| IMAGE_SUFFIXES.contains(&extension.to_ascii_lowercase().as_str()))
}

fn load_image_tensor(path: &std::path::Path, device: &Device) -> anyhow::Result<Tensor<4>> {
    let image = ImageReader::open(path)
        .with_context(|| format!("failed to open {}", path.display()))?
        .decode()
        .with_context(|| format!("failed to decode {}", path.display()))?
        .to_rgb8();
    let image = resize(&image, IMAGE_SIZE, IMAGE_SIZE, FilterType::Triangle);
    let plane_size = (IMAGE_SIZE * IMAGE_SIZE) as usize;
    let mut pixels = vec![0.0; 3 * plane_size];
    for (x, y, pixel) in image.enumerate_pixels() {
        let position = (y * IMAGE_SIZE + x) as usize;
        for channel in 0..3 {
            pixels[channel * plane_size + position] =
                (f32::from(pixel[channel]) / 255.0 - MEAN[channel]) / STD[channel];
        }
    }

    Ok(Tensor::from_data(
        TensorData::new(pixels, [1, 3, IMAGE_SIZE as usize, IMAGE_SIZE as usize]),
        device,
    ))
}
