# PyTorch特徴量抽出の基準実装

このディレクトリは、`../test_images`の画像から共通の正規化済みテンソルと
比較用の特徴量を生成する`uv`プロジェクトです。既定では学習済みの
torchvision `resnet50`を使用し、分類器の直前にあるグローバル平均プーリング層の
出力（2048次元）を画像ごとに保存します。

## 環境構築

このディレクトリで次のコマンドを実行し、環境を作成・同期します。

```powershell
uv sync
```

## 画像の正規化

まず、このディレクトリから共通入力テンソルを生成します。

```powershell
uv run python normalize_images.py
```

スクリプトは画像をRGBに変換して224x224にリサイズし、ImageNetの平均・標準偏差で
正規化した後、float32のCHW形式NumPy配列を`../normalized_image/224x224`に保存します。
元画像からの相対パスは維持されます。たとえば`sample.jpg`は
`../normalized_image/224x224/sample.jpg.npy`になります。生成先はGit管理対象外です。
`--size WIDTH HEIGHT`を指定すると、`../normalized_image/384x384`のような別解像度の
フォルダーを作成できます。

```powershell
uv run python normalize_images.py --size 384 384
```

## 特徴量の抽出

このディレクトリで次のコマンドを実行します。

```powershell
uv run python extract_features.py
```

スクリプトは`../normalized_image/224x224`のテンソルを読み込み、特徴量をテンソルごとに
`.npy`形式で`../output/python/resnet50/224x224`へ保存します。相対パスは維持されます。
torchvisionの学習済み重みは初回実行時にダウンロードされます。別の解像度を使う場合は
`--input-dir`でそのフォルダーを指定してください。入力フォルダー名が出力先の解像度名に
使われます。Burn版も`../output/burn/resnet50`以下に同じ構成で保存します。リポジトリの
ルートから`cargo run -p parity-check`を実行してください。別解像度の場合は
`--input-dir normalized_image/384x384`を指定します。

`--model`で対応する別のResNetを選択できます。パスや実行デバイスも変更できます。

```powershell
uv run python extract_features.py --model resnet18 --input-dir ..\normalized_image\384x384 --output-dir ..\output --device cpu
```

`--output-dir`は共通の出力ルートを指定します。その下に`python`、モデル名、入力
フォルダーの解像度名を順に追加して保存します。

## Python版とBurn版の特徴量比較

両方の実装で特徴量を抽出した後、モデル名・解像度・特徴量ファイルの相対パスが一致する
ものだけを次のコマンドで比較します。

```powershell
uv run python compare_features.py
```

一致した特徴量ファイルごとにMAE、RMSE、最大絶対誤差、コサイン類似度を表示し、続けて
モデル・解像度ごとの集計を表示します。対応する出力が片側にないモデル、解像度、ファイルは
スキップされます。共通出力ルートを変更する場合は`--output-dir`を指定してください。

## モデル構造と重みのエクスポート

手動移植用にtorchvisionのモデル構造、学習済みstate dict、接続グラフをエクスポートします。
グラフには残差接続などの演算とテンソルshapeも表示されます。生成には`uv`で管理される
`torchview`・`graphviz`に加えて、Graphviz本体（`dot`コマンド）が必要です。

```powershell
uv run python export_model.py
```

既定では、読みやすいPyTorchモデル構造とstate dict内のテンソル名・形状を
`../original_model_info/resnet50/architecture.txt`に、名前付きテンソルを
`../original_model_info/resnet50/weights.safetensors`に、計算グラフを
`../original_model_info/resnet50/model_graph.svg`に保存します。Graphviz本体が未導入の場合、
Windowsでは`choco install graphviz`でインストールできます。同じスクリプトで
`--model`に指定できる他のモデルもエクスポートでき、`original_model_info`以下に
モデルごとのフォルダーを作成します。出力先を変更するには`--output-dir`を指定します。
