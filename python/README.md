# PyTorch feature extraction baseline

This directory contains a `uv` project for generating reference feature vectors
from the images in `../test_images`. The default model is the pretrained
torchvision `resnet50`; its 2048-dimensional output from the global average
pooling layer, immediately before the classifier, is saved for each image.

## Set up

From this directory, create and sync the environment with:

```powershell
uv sync
```

## Extract features

From this directory, run:

```powershell
uv run python extract_features.py
```

The script resizes each image to 224x224 pixels, converts it to RGB, and applies
the selected weights' ImageNet normalization. It recursively processes common
image formats under `../test_images` and writes one NumPy `.npy` array per image
to `../output/python/resnet50`. For example, `sample.jpg` is written as
`../output/python/resnet50/sample.jpg.npy`. The pretrained weights are
downloaded by torchvision on the first run.

Choose another supported ResNet with `--model`, or override paths and device:

```powershell
uv run python extract_features.py --model resnet18 --input-dir ..\test_images --output-dir ..\output --device cpu
```

`--output-dir` specifies the shared output root; the script adds `python` and
the selected model name below it.

## Compare Python and Burn features

After extracting features with both implementations, compare only matching
model folders and feature file paths with:

```powershell
uv run python compare_features.py
```

The comparison reports MAE, RMSE, maximum absolute error, and cosine similarity
for each matching feature file, followed by a summary for each model with valid
pairs. Models or files without a counterpart are skipped. Pass `--output-dir`
to use a different shared output root.

## Export model structure and weights

Export the torchvision architecture and pretrained state dict for manual
porting:

```powershell
uv run python export_model.py
```

By default this writes the readable PyTorch module structure and state-dict
tensor names/shapes to `../original_model_info/resnet50/architecture.txt`, and
the named tensors to
`../original_model_info/resnet50/weights.safetensors`. The same script supports
the other models listed by `--model`, creating a directory for each model under
`original_model_info`. To use another output root, pass `--output-dir`.
