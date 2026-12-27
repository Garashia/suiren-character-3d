# 睡蓮 / Suiren 3D

銀髪の男装王子「睡蓮」の3Dモデルと、ブラウザで動くビューアーです。形は設定画から測った寸法をもとに Python で作り、服の模様・髪の線・目には設定画の画素を使っています。

- [3Dモデルを見る](https://garashia.github.io/suiren-character-3d/)
- [制作記録（設定画との比較）](https://garashia.github.io/suiren-character-3d/making/)
- [設定画 13枚](https://garashia.github.io/suiren-character-3d/references/silver-prince/)

## 中身

| 場所 | 内容 |
| --- | --- |
| `model/Suiren.blend` | Blender 用のモデル（絵を埋め込み済み） |
| `docs/download/Suiren.glb` | 配布用モデル。骨 87 本、表情 26 種類。ポーズと揺れの動きは含まない |
| `docs/` | 公開ページ。`web/build.mjs` が組み立てる |
| `src/build.py`, `src/suiren/` | モデルを作る Python |
| `web/src/` | ビューアー、アニメ調の塗り、骨の動き |
| `tools/` | 拡大、確認画像、輪郭の比較、公開ページの動作確認 |
| `archive/prototype/` | 最初の試作（藍色の長髪の版） |

## 作り方の要点

- 頭の土台は[あかね 3D](https://github.com/Garashia/akane-character-3d)の生成コードを引き継ぎ、顔の寸法・目・口・耳を設定画に合わせて作り直しました。引き継いだ元のコードは `archive/prototype/src/akane/` にあります。
- 髪は、8枚の絵を髪の形の面へ載せ、頭を見る角度に合わせて入れ替えます（`hair.py` の `sheets`、`toon.js` の `hairView`）。正面と左右の斜め（約30°）は設定画の絵です。左右の真横・斜め後ろ・真後ろは大きな絵がないので、斜めの絵から切り出した毛束で描き直しています（`hair_side.py`）。毛束は大小を混ぜ、先を細くして2〜3本に割り、曲がりは1回だけにします。後頭部は、つむじから渦を巻いて下りる上の層、中の層、首に沿う襟足の3層です。
- 髪の面は、頭の丸みに沿って下り、頬骨の下からはまっすぐ垂れます（`hair.py` の `hang`）。向こう側の毛束は頬の奥へ置き、斜めから見ても顔の輪郭を隠さないようにします。揺れは、毛束の長さと重力から求めた速さで動き、頬や頭には入りません（`rig.js`）。
- 後頭部と頭頂は、中央の線だけが尾根のように高くならないよう、頭の幅と奥行きに合う丸い断面で両わきを支えています（`hair.py` の `Shell`、`head.py` の `round_table`）。
- 顔と髪の陰影は、頭を包む楕円体の向きに寄せた光で塗ります。髪だけの奥行きの絵を先に描いておき、それを使って髪の影を顔へ落とします（`web/src/volume.js` と `toon.js` の `VOLUME`）。`uVol` を 0 にすると、陰影のない塗りに戻ります。
- 顔の輪郭は、素体図の寸法で作ってから、あごの直線を曲線に直し、頬を前へふくらませます（`head.py` の `soften`、強さは `params.py` の `soft` と `chin_soft`）。額・口まわり・あごは、顔の中央だけが尾根のように高くならないよう、正中線の両わきを前へ出しています（`round_table`、強さは `round_front`）。肌には頬のマップ（`face_lift.png`）を重ねます。R が影をおさえる強さ、G が頬のまるみ、B が影の境目の赤みです（`face_parts.py` の `paint_lift`、`toon.js`）。
- 目は、目だけの設定画を「まつげと線」と「白目」に分け、間に瞳をはさんで1枚の面に貼ります（`eyes.py`）。瞳は元画像の目の部分だけを切り抜いた `src/suiren/art/` から作ります（`iris.py`）。表情では7種類の絵を切り替えます（`toon.js` の `eyeState`）。目の面は、目尻側を奥へ回して、斜めから見ても出っ張らないようにしています（`params.py` の `eye_roll`）。「虚ろ」は、瞳孔と光を消した別の瞳に替えます。
- 軍服は、部位ごとの寸法から立体を作り、4方向の絵を境目が目立たないように混ぜて貼っています（`uniform.py`）。
- ポーズ、視線、髪と服の揺れは、ブラウザ側で骨を動かしています（`rig.js`）。
- カメラが横へ回ると、首と頭と目をカメラの側へ向け、素直な横顔を見せないようにします（`rig.js` の `cheat` と `glance`）。真横からは、顔が約43°の斜めに見えます。画面の「こちらを見る」を切ると、体の向きのままになります。

## 作り直す手順

Python 3.11 と Node.js 20 以上を使います。

```sh
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
sudo apt-get install -y libomp5-18          # 拡大に使う（Ubuntu 24.04）
python tools/upscale.py                     # 設定画を 4 倍に拡大。省くと、ぼけた絵のまま作る
python src/build.py --release               # work/model と model/Suiren.blend を作る
cd web && npm ci && node build.mjs          # docs/ を組み立てる
```

確認には次を使います。Playwright と Chromium が必要です。

```sh
node tools/check.mjs work/check             # スマホ幅と PC 幅で、操作とエラーを確かめる
node tools/shot.mjs work/a.png '[{"az":-45,"target":[0,1.64,0],"scale":0.28}]'
node tools/shot.mjs work/sil.png "$(cat tools/silhouette.json)" && python tools/silhouette.py
```

## 設定画と違うところ

- 真横・斜め後ろ・真後ろの髪は描き直しなので、束の並びが設定画と同じではありません。
- 髪の絵が入れ替わる角度（15°、57°、112°、160°の前後）で、毛先の形が少し変わります。真上や真下に近い角度は粗く見えます。
- 横顔の鼻先は、設定画より後ろにあります。
- あご先は素体図より丸く、頬もふっくらさせています。口まわりも、素体図より中央をなだらかにしています。設定画は目安にして、不自然に尖る所は実際の顔の丸みを優先しました。
- 後ろの裾が、設定画より少し長くなっています。
- 正面の輪郭のずれは平均 4.7 mm、最大 41.6 mm です。
- GLB と `.blend` では、角度による髪の入れ替え、頬のマップ、顔と髪の陰影（`volume.js`）は働きません。なぞった毛束がそのまま見えます。
