# 睡蓮 / Suiren 3D

[あかね 3D](https://github.com/Garashia/akane-character-3d) の生成アルゴリズムを引き継いだ、別キャラクターの制作実験。Garashia の同一アカウント内に独立して作成したリポジトリであり、GitHub の Fork ネットワークには属しません。

## 公開ページ

- [睡蓮 3Dモデルビューア](https://garashia.github.io/suiren-character-3d/)
- [銀髪の男装王子｜3Dモデル参照資料（PNG原本13枚）](https://garashia.github.io/suiren-character-3d/references/silver-prince/)
- [銀髪の男装王子｜画像マニフェスト（JSON）](https://garashia.github.io/suiren-character-3d/references/silver-prince/manifest.json)

## デザイン
- 藍色の長髪と非対称の分け目、青緑の瞳
- 目尻、顎、鼻、口、肌の形と色を再設定
- 翡翠色の衣装、真鍮の留め具、帯
- 全身の比率を変更

## 継承・変更
`src/akane/` は元のリポジトリから取得した生成コードのうち、頭部・目・耳・SDFの体・手・服・Blender変換の必要な部分を収録。耳のポリゴン塗りつぶしは NumPy 実装に置き換え、顔のパラメータは睡蓮用に変更しました。`src/build_suiren.py` は新規の組み立て、長髪の曲線メッシュ、衣装装飾、ブラウザ用エクスポートを行います。

設定画の新規計測や照合はまだ行っていません。この試作はパラメータを直接設計しています。元のモデルファイルや画像は使用していません。フルリグ、歩行、布物理、着せ替えは対象外です。

## 再現
Blender 4.3、NumPy、SciPy、Pillow を利用。

```sh
OPENBLAS_NUM_THREADS=2 blender -b -t 4 --python src/build_suiren.py
python src/package_model.py
```

生成すると `Suiren.blend` と `docs/model/suiren.glb` が得られます。公開ページのモデルは転送単位に圧縮・分割してあります。

### 画像プレビュー
`blender -b Suiren.blend -t 4 --python src/render_views.py` で4方向の画像を出力できます。WebGL非対応ブラウザは画像プレビューとGLBダウンロードを利用できます。
