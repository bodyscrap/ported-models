# burnへのモデル移植

## 1. 概要

主に、Pytorchで公開済みのモデルをBurn向けに移植するリポジトリ。  
Burnで使いたいモデルが無かったり、合っても古い形式の場合が多いので。  
個人的な趣味の問題でほとんど画像系のモデルになる予定。  

## 2. 基本方針

- burnのv0.22.0以降に移植する
  - 以前と比べて実行時にバックエンドを選択する様になったため
- モデルの移植の成否は、同じ正規化済みテンソルに対する特徴量を比較して確認する
  - 正規化画像は`normalized_image/<幅>x<高さ>/`にNumPy形式で保存する
- 重みはsafetensors形式を使う
  - huggingfaceなどを中心に最近はsafetensors形式が結構多いため

## 3. 特徴量抽出・検証の流れ

1. `test_images/`から解像度別の正規化済みテンソルを生成する。

  ```powershell
  uv run --project python python python/normalize_images.py --size 224 224
  ```

  出力は`normalized_image/224x224/<画像名>.npy`。解像度を変える場合は`--size 幅 高さ`を指定する。

2. 同じ正規化済みテンソルをPython版とBurn版の両方に入力する。

  ```powershell
  uv run --project python python python/extract_features.py --model resnet50 --input-dir normalized_image/224x224
  cargo run -p parity-check -- --input-dir normalized_image/224x224
  ```

  特徴量は実装・モデル・入力解像度ごとに保存される。

  ```text
  output/python/resnet50/224x224/<画像名>.npy
  output/burn/resnet50/224x224/<画像名>.npy
  ```

3. 対応するモデル・解像度・画像の特徴量だけを比較する。

  ```powershell
  uv run --project python python python/compare_features.py
  ```

  比較結果にはMAE、RMSE、最大絶対誤差、cosine similarityを表示する。片側にしかない出力は評価対象から除外される。正規化テンソルと抽出結果は生成物のためGit管理対象外。

## 4. 移植済みモデル一覧

| モデル名 | 出典URL | 実装状況 | 検証状況 |
| --- | --- | --- | --- |
| ResNet50 (Torchvision) | [Torchvision ResNet50](https://pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html) | 完了 | 完了（224x224・256x256で特徴量比較） |
