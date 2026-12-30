use std::path::Path;

use anyhow::{Context, ensure};
use burn::{
    nn::{
        BatchNorm, BatchNormConfig, Linear, LinearConfig, PaddingConfig2d, Relu,
        conv::{Conv2d, Conv2dConfig},
        pool::{AdaptiveAvgPool2d, AdaptiveAvgPool2dConfig, MaxPool2d, MaxPool2dConfig},
    },
    prelude::*,
    tensor::Device,
};
use burn_store::{ModuleStore, PyTorchToBurnAdapter, SafetensorsStore};

const EXPANSION: usize = 4;
const NUM_CLASSES: usize = 1000;

#[derive(Module, Debug)]
/// 残差接続の入力を出力と同じ形状に変換する射影層です。
struct Downsample {
    conv: Conv2d,
    batch_norm: BatchNorm,
}

impl Downsample {
    fn new(device: &Device, in_channels: usize, channels: usize, stride: usize) -> Self {
        Self {
            conv: Conv2dConfig::new([in_channels, channels], [1, 1])
                .with_stride([stride, stride])
                .with_bias(false)
                .init(device),
            batch_norm: batch_norm(channels, device),
        }
    }

    fn forward(&self, input: Tensor<4>) -> Tensor<4> {
        self.batch_norm.forward(self.conv.forward(input))
    }
}

#[derive(Module, Debug)]
/// 1x1、3x3、1x1畳み込みと残差接続で特徴量を変換する基本ブロックです。
struct Bottleneck {
    conv1: Conv2d,
    bn1: BatchNorm,
    conv2: Conv2d,
    bn2: BatchNorm,
    conv3: Conv2d,
    bn3: BatchNorm,
    downsample: Option<Downsample>,
    relu: Relu,
}

impl Bottleneck {
    fn new(device: &Device, in_channels: usize, channels: usize, stride: usize) -> Self {
        let downsample = (stride != 1 || in_channels != channels * EXPANSION)
            .then(|| Downsample::new(device, in_channels, channels * EXPANSION, stride));

        Self {
            conv1: Conv2dConfig::new([in_channels, channels], [1, 1])
                .with_bias(false)
                .init(device),
            bn1: batch_norm(channels, device),
            conv2: Conv2dConfig::new([channels, channels], [3, 3])
                .with_stride([stride, stride])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .with_bias(false)
                .init(device),
            bn2: batch_norm(channels, device),
            conv3: Conv2dConfig::new([channels, channels * EXPANSION], [1, 1])
                .with_bias(false)
                .init(device),
            bn3: batch_norm(channels * EXPANSION, device),
            downsample,
            relu: Relu::new(),
        }
    }

    fn forward(&self, input: Tensor<4>) -> Tensor<4> {
        let identity = match &self.downsample {
            Some(downsample) => downsample.forward(input.clone()),
            None => input.clone(),
        };

        let output = self
            .relu
            .forward(self.bn1.forward(self.conv1.forward(input)));
        let output = self
            .relu
            .forward(self.bn2.forward(self.conv2.forward(output)));
        let output = self.bn3.forward(self.conv3.forward(output));

        self.relu.forward(output + identity)
    }
}

#[derive(Module, Debug)]
/// Torchvision互換のResNet-50 画像分類モデル(ImageNetに対する1000クラス分類想定)
pub struct ResNet50 {
    conv1: Conv2d,
    bn1: BatchNorm,
    relu: Relu,
    maxpool: MaxPool2d,
    layer1: Vec<Bottleneck>,
    layer2: Vec<Bottleneck>,
    layer3: Vec<Bottleneck>,
    layer4: Vec<Bottleneck>,
    avgpool: AdaptiveAvgPool2d,
    fc: Linear,
}

impl ResNet50 {
    /// パラメーターをランダムに初期化したResNet-50を生成します。
    pub fn new(device: &Device) -> Self {
        Self {
            conv1: Conv2dConfig::new([3, 64], [7, 7])
                .with_stride([2, 2])
                .with_padding(PaddingConfig2d::Explicit(3, 3, 3, 3))
                .with_bias(false)
                .init(device),
            bn1: batch_norm(64, device),
            relu: Relu::new(),
            maxpool: MaxPool2dConfig::new([3, 3])
                .with_strides([2, 2])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .init(),
            layer1: make_layer(device, 64, 64, 3, 1),
            layer2: make_layer(device, 256, 128, 4, 2),
            layer3: make_layer(device, 512, 256, 6, 2),
            layer4: make_layer(device, 1024, 512, 3, 2),
            avgpool: AdaptiveAvgPool2dConfig::new([1, 1]).init(),
            fc: LinearConfig::new(512 * EXPANSION, NUM_CLASSES).init(device),
        }
    }

    /// 形状が`[batch, 3, height, width]`の入力テンソルからlogitsを返します。
    pub fn forward(&self, input: Tensor<4>) -> Tensor<2> {
        self.fc.forward(self.forward_features(input))
    }

    /// avgpool後、分類層の直前にある2048次元の特徴量を返します。
    pub fn forward_features(&self, input: Tensor<4>) -> Tensor<2> {
        let output = self.conv1.forward(input);
        let output = self.bn1.forward(output);
        let output = self.relu.forward(output);
        let output = self.maxpool.forward(output);

        let output = self.layer1.iter().fold(output, |x, block| block.forward(x));
        let output = self.layer2.iter().fold(output, |x, block| block.forward(x));
        let output = self.layer3.iter().fold(output, |x, block| block.forward(x));
        let output = self.layer4.iter().fold(output, |x, block| block.forward(x));

        self.avgpool.forward(output).flatten(1, 3)
    }

    /// Torchvision互換のSafeTensors重みを読み込み、BatchNormを推論モードにします。
    pub fn from_safetensors(path: impl AsRef<Path>, device: &Device) -> anyhow::Result<Self> {
        let mut model = Self::new(device);
        let mut store = SafetensorsStore::from_file(path.as_ref().to_path_buf())
            .with_key_remapping(r"(\.downsample)\.0\.", "$1.conv.")
            .with_key_remapping(r"(\.downsample)\.1\.", "$1.batch_norm.")
            .with_from_adapter(PyTorchToBurnAdapter)
            .skip_enum_variants(true);
        let result = store
            .apply_to(&mut model)
            .context("failed to load ResNet50 weights from safetensors")?;

        ensure!(
            result.missing.is_empty()
                && result
                    .unused
                    .iter()
                    .all(|path| path.ends_with(".num_batches_tracked"))
                && result.errors.is_empty(),
            "safetensors did not match the ResNet50 model: {result:?}"
        );

        Ok(model.valid())
    }
}

fn batch_norm(channels: usize, device: &Device) -> BatchNorm {
    BatchNormConfig::new(channels)
        .with_epsilon(1e-5)
        .with_momentum(0.1)
        .init(device)
}

fn make_layer(
    device: &Device,
    in_channels: usize,
    channels: usize,
    blocks: usize,
    stride: usize,
) -> Vec<Bottleneck> {
    let mut layer = Vec::with_capacity(blocks);
    for index in 0..blocks {
        let block_stride = if index == 0 { stride } else { 1 };
        let block_in_channels = if index == 0 {
            in_channels
        } else {
            channels * EXPANSION
        };
        layer.push(Bottleneck::new(
            device,
            block_in_channels,
            channels,
            block_stride,
        ));
    }
    layer
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_exported_torchvision_weights() {
        let weights = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../original_model_info/resnet50/weights.safetensors");
        let device = Device::default();
        let model = ResNet50::from_safetensors(weights, &device).unwrap();

        assert_eq!(model.layer1.len(), 3);
        assert_eq!(model.layer2.len(), 4);
        assert_eq!(model.layer3.len(), 6);
        assert_eq!(model.layer4.len(), 3);
    }
}
